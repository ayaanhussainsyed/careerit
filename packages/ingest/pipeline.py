"""The orchestrator — one source, four stages, one durable run.

This is where the funnel stops being a design and starts being a thing that
happened. Every stage writes a row saying what it saw, what it dropped, and what
it spent, so the claim "context management is good here" is a query rather than
an assertion.

    stage 1  enumerate   connector -> artifact_index      metadata only, no model
    stage 2  filter      deterministic rules              free, drops the bulk
    stage 3  relevance   grammar, escalating to a model   is this even yours?
    stage 4  triage      rules, escalating to a model     is it worth reading?
    stage 5  extract     one request per artifact         bounded by construction

Three properties the code enforces rather than intends:

  consent first     A source with no granted consent event does not run. The
                    check is here, at the only place that reads from a source,
                    rather than in the route that happens to call it.

  budget pre-flight A stage projects its cost and refuses to start if it will
                    not fit. Discovering an overrun halfway through is the same
                    as not having a budget at all.

  partial is fine   An artifact that fails extraction is marked failed with its
                    reason and the run continues. One unparseable file must not
                    cost a user the other forty.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from packages.agents import client as agents
from packages.graph.writer import DeltaRejected, commit_delta
from packages.ingest import store
from packages.ingest.artifact import Artifact
from packages.ingest.connectors import get as get_connector
from packages.ingest.connectors.base import ConnectorError
from packages.ingest.extract import extract_one
from packages.ingest.funnel import (
    BudgetExceeded,
    FunnelReport,
    Stage,
    TokenBudget,
    plan_extraction,
    run_filter,
)
from packages.ingest.profiles import AgeBand, evidence_kinds
from packages.ingest.relevance import check as check_relevance
from packages.ingest.registry import get as get_source
from packages.ingest.triage import run_triage

logger = logging.getLogger(__name__)

DEFAULT_TOKEN_BUDGET = 400_000

# Extraction is one request per artifact and each is the expensive one. The cap
# bounds a single run's cost; what it drops is reported, never silently trimmed.
MAX_EXTRACTIONS_PER_RUN = 40


class ConsentMissing(RuntimeError):
    """No granted consent for this source. Nothing was read."""


@dataclass
class RunOutcome:
    run_id: str
    source_kind: str
    state: str
    reports: list[FunnelReport] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    evidence_committed: int = 0
    artifacts_extracted: int = 0
    skills_touched: set[str] = field(default_factory=set)
    tokens_spent: int = 0
    mode: str = "deterministic"
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.state == "done"

    def summary(self) -> str:
        if self.error:
            return f"{self.source_kind}: {self.state} — {self.error}"
        return (
            f"{self.source_kind}: {self.artifacts_extracted} artifact(s) extracted, "
            f"{self.evidence_committed} evidence node(s), "
            f"{len(self.skills_touched)} skill(s), {self.tokens_spent:,} tokens"
        )


def open_run(
    tenant_id: str,
    source_kind: str,
    *,
    use_model: bool | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
) -> str:
    """Create the run row and return its id, without running anything.

    The web layer needs an id to redirect to before the work starts, so a user
    lands on a progress page rather than watching a spinner for twenty seconds.
    Splitting creation from execution is what makes that possible without the
    route having to know anything about how the pipeline works.
    """
    if use_model is None:
        use_model = agents.is_available()
    return store.start_run(
        tenant_id, source_kind, token_budget=token_budget,
        mode="model" if use_model else "deterministic",
    )


def run_ingest(
    tenant_id: str,
    source_kind: str,
    config: dict,
    *,
    use_model: bool | None = None,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    require_consent: bool = True,
    run_id: str | None = None,
    reconsider: bool = False,
) -> RunOutcome:
    """Run one source end to end. Always returns; never raises for a bad source.

    `reconsider` gives everything we previously dropped from this source another
    pass. It exists because the funnel changes: a rule that was wrong on the day
    somebody connected should not go on being wrong for them forever, and
    enumeration's unchanged-content check means it otherwise would.
    """
    if require_consent and not store.has_consent(tenant_id, source_kind):
        raise ConsentMissing(
            f"No consent on record for {source_kind}. Nothing was read. "
            "Grant it on the sources page first."
        )

    source = get_source(source_kind)
    connector = get_connector(source_kind)
    if use_model is None:
        use_model = agents.is_available()

    profile = store.get_profile(tenant_id) or {}
    band = profile.get("age_band") or AgeBand.PROFESSIONAL.value
    allowed_kinds = evidence_kinds(band)

    mode = "model" if use_model else "deterministic"
    if run_id is None:
        run_id = store.start_run(
            tenant_id, source_kind, token_budget=token_budget, mode=mode
        )
    outcome = RunOutcome(run_id=run_id, source_kind=source_kind, state="queued", mode=mode)
    budget = TokenBudget(total=token_budget)

    try:
        if reconsider:
            reopened = store.reopen_dropped(tenant_id, source_kind)
            if reopened:
                outcome.notes.append(
                    f"Looked again at {reopened} thing(s) left out last time — "
                    "how we read them has changed since."
                )
        _stage_enumerate(tenant_id, run_id, connector, config, outcome, reconsider)
        survivors = _stage_filter(tenant_id, run_id, connector, outcome)
        mine = _stage_relevance(tenant_id, run_id, connector, survivors, use_model, outcome)
        selected = _stage_triage(tenant_id, run_id, mine, budget, use_model, outcome)
        _stage_extract(
            tenant_id, run_id, connector, config, selected, budget,
            use_model, allowed_kinds, outcome,
        )
        outcome.state = "done"
        store.mark_synced(tenant_id, source_kind)
    except (ConnectorError, DeltaRejected) as exc:
        outcome.state, outcome.error = "failed", str(exc)
        logger.warning("ingest %s failed: %s", run_id, exc)
    except BudgetExceeded as exc:
        outcome.state, outcome.error = "budget_exceeded", str(exc)
    except Exception as exc:                       # noqa: BLE001 — a run must always land
        outcome.state, outcome.error = "failed", f"{type(exc).__name__}: {exc}"
        logger.exception("ingest %s crashed", run_id)

    outcome.tokens_spent = budget.spent

    # Stats BEFORE the terminal state, and the order is not cosmetic. The
    # progress page stops polling the moment it sees a terminal state, so
    # flipping the state first leaves a window where the page reads a finished
    # run with empty stats and reports "0 evidence" for a run that produced
    # plenty. Writing the results first makes `done` mean the results are there.
    store.finish_run(
        run_id,
        tokens_spent=budget.spent,
        stats={
            "notes": outcome.notes[:40],
            "evidence": outcome.evidence_committed,
            "artifacts": outcome.artifacts_extracted,
            "skills": sorted(outcome.skills_touched),
            "source_label": source.label,
        },
    )
    store.set_run_state(run_id, outcome.state, error=outcome.error)
    return outcome


# --- stage 1 ------------------------------------------------------------------


def _stage_enumerate(
    tenant_id: str, run_id: str, connector, config: dict, outcome: RunOutcome,
    reconsidering: bool = False,
) -> None:
    """List what exists. Metadata only — none of this enters a context window."""
    store.set_run_state(run_id, "enumerating")
    started = time.monotonic()

    found = connector.enumerate(config)
    outcome.notes.extend(found.notes)

    result = store.upsert_artifacts(tenant_id, found.artifacts, run_id=run_id)

    # Bodies are captured now for sources with no origin to re-read. Doing it
    # here rather than at extraction is the difference between an upload working
    # and an upload being a filename.
    if connector.stores_body:
        by_key = {
            (a.source_kind, a.source_id): body for a, body in found.items if body
        }
        for artifact_id, artifact in store.artifacts_at_stage(
            tenant_id, "enumerated", source_kind=connector.kind
        ):
            body = by_key.get((artifact.source_kind, artifact.source_id))
            if body and store.store_body(tenant_id, artifact_id, body):
                outcome.notes.append(f"{artifact.title}: stored truncated (very large).")

    if found.account_label:
        store.set_connection(
            tenant_id, connector.kind, status="connected",
            account_label=found.account_label,
        )

    report = FunnelReport(
        stage=Stage.ENUMERATE,
        items_in=result.seen,
        items_out=result.inserted + result.updated,
        drops={"unchanged": result.unchanged} if result.unchanged else {},
    )
    outcome.reports.append(report)
    store.log_stage(run_id, report, duration_ms=int((time.monotonic() - started) * 1000))

    # Not said during a reconsider: the items are unchanged but they are being
    # read again anyway, so "no tokens were spent" would be plainly untrue.
    if result.unchanged and result.is_noop and not reconsidering:
        outcome.notes.append(
            f"Nothing has changed since the last run — {result.unchanged} item(s) "
            "were already up to date, so no tokens were spent."
        )


# --- stage 2 ------------------------------------------------------------------


def _stage_filter(
    tenant_id: str, run_id: str, connector, outcome: RunOutcome
) -> list[tuple[str, Artifact]]:
    """Deterministic rules. Free, and where most volume disappears."""
    store.set_run_state(run_id, "filtering")
    started = time.monotonic()

    pending = store.artifacts_at_stage(
        tenant_id, "enumerated", source_kind=connector.kind
    )
    if not pending:
        report = FunnelReport(stage=Stage.FILTER, items_in=0, items_out=0)
        outcome.reports.append(report)
        store.log_stage(run_id, report)
        return []

    # Keyed on the source's own identity rather than object identity: the two
    # happen to coincide today because `run_filter` returns the same instances,
    # but that is an implementation detail of a module this one should not be
    # coupled to.
    policy = connector.filter_policy()
    by_source_id = {(a.source_kind, a.source_id): aid for aid, a in pending}
    kept_artifacts, report = run_filter([a for _, a in pending], policy=policy)
    kept_ids = {by_source_id[(a.source_kind, a.source_id)] for a in kept_artifacts}

    if len(kept_ids) < len(pending):
        # One reason for the whole batch would be useless in the UI, so each
        # dropped artifact is re-checked to record the specific rule that hit it.
        from packages.ingest.funnel import filter_reason

        for artifact_id, artifact in pending:
            if artifact_id in kept_ids:
                continue
            reason = filter_reason(artifact, policy)
            store.set_stage(
                [artifact_id], "filtered_out",
                reason=_DROP_TEXT.get(reason.value if reason else "", "did not meet the filter"),
                run_id=run_id,
            )

    kept = [(aid, a) for aid, a in pending if aid in kept_ids]
    store.apply_tiers(kept)

    outcome.reports.append(report)
    store.log_stage(run_id, report, duration_ms=int((time.monotonic() - started) * 1000))
    return kept


_DROP_TEXT = {
    "not_authored": "you never edited this — only viewed it",
    "trivial_edit": "created once and never returned to",
    "empty": "too small to contain anything",
    "too_old": "older than the window for this run",
    "wrong_type": "not a file type evidence can be read from",
    "duplicate": "a copy of something else here",
}


# --- stage 3: whose is it? ----------------------------------------------------


def _stage_relevance(
    tenant_id: str,
    run_id: str,
    connector,
    survivors: list[tuple[str, Artifact]],
    use_model: bool,
    outcome: RunOutcome,
) -> list[tuple[str, Artifact]]:
    """Reject what belongs to somebody else, or to nobody.

    Runs before triage on purpose. Triage scores how promising something looks,
    which is the wrong question to ask about a beautifully written account of
    another person's career.
    """
    store.set_run_state(run_id, "triaging")
    started = time.monotonic()

    if not survivors:
        report = FunnelReport(stage=Stage.RELEVANCE, items_in=0, items_out=0)
        outcome.reports.append(report)
        store.log_stage(run_id, report)
        return []

    bodies = {aid: store.load_body(aid) for aid, _ in survivors}
    result = check_relevance(
        [(aid, art.title, bodies.get(aid)) for aid, art in survivors],
        use_model=use_model,
        source_kind=connector.kind,
        # A connector that re-reads its source has nothing stored yet: its
        # bodies arrive at extraction. Judging "is there enough here" now would
        # be judging the schedule, not the artifact.
        body_pending=not connector.stores_body,
    )

    drops: dict[str, int] = {}
    for verdict in result.rejected:
        store.set_stage(
            [verdict.artifact_id], "filtered_out",
            reason=verdict.reason or "not about your own work", run_id=run_id,
        )
        drops[verdict.whose] = drops.get(verdict.whose, 0) + 1

    kept_ids = set(result.kept)
    kept = [(aid, art) for aid, art in survivors if aid in kept_ids]

    if result.rejected:
        outcome.notes.append(
            f"{len(result.rejected)} item(s) left out as not yours: "
            + "; ".join(v.reason for v in result.rejected[:3] if v.reason)
        )

    trace = result.trace
    report = FunnelReport(
        stage=Stage.RELEVANCE,
        items_in=len(survivors),
        items_out=len(kept),
        model=trace.model if trace else None,
        input_tokens=trace.usage.input_tokens if trace else 0,
        output_tokens=trace.usage.output_tokens if trace else 0,
        max_context_tokens=trace.max_context_tokens if trace else 0,
        drops=drops,
    )
    outcome.reports.append(report)
    store.log_stage(run_id, report, duration_ms=int((time.monotonic() - started) * 1000))
    return kept


# --- stage 4 ------------------------------------------------------------------


def _stage_triage(
    tenant_id: str,
    run_id: str,
    survivors: list[tuple[str, Artifact]],
    budget: TokenBudget,
    use_model: bool,
    outcome: RunOutcome,
) -> list[tuple[str, Artifact]]:
    store.set_run_state(run_id, "triaging")
    started = time.monotonic()

    bodies = {aid: store.load_body(aid) for aid, _ in survivors} if survivors else {}
    result = run_triage(survivors, budget=budget, bodies=bodies, use_model=use_model)

    for verdict in result.dropped:
        store.set_stage(
            [verdict.artifact_id], "triaged_out",
            reason=verdict.reason, score=verdict.score, run_id=run_id,
        )
    for artifact_id, _ in result.kept:
        verdict = result.verdicts[artifact_id]
        store.set_stage(
            [artifact_id], "selected",
            reason=verdict.reason, score=verdict.score, run_id=run_id,
        )

    if result.escalated:
        outcome.notes.append(
            f"{result.escalated} item(s) were too close to call by rules alone "
            "and went to the classifier."
        )

    assert result.report is not None
    outcome.reports.append(result.report)
    store.log_stage(
        run_id, result.report, duration_ms=int((time.monotonic() - started) * 1000)
    )
    return result.kept


# --- stage 5 ------------------------------------------------------------------


def _stage_extract(
    tenant_id: str,
    run_id: str,
    connector,
    config: dict,
    selected: list[tuple[str, Artifact]],
    budget: TokenBudget,
    use_model: bool,
    allowed_kinds: tuple[str, ...],
    outcome: RunOutcome,
) -> None:
    store.set_run_state(run_id, "extracting")
    started = time.monotonic()

    if len(selected) > MAX_EXTRACTIONS_PER_RUN:
        outcome.notes.append(
            f"{len(selected)} items were selected; this run extracted the "
            f"strongest {MAX_EXTRACTIONS_PER_RUN}. Run it again to continue."
        )
        selected = selected[:MAX_EXTRACTIONS_PER_RUN]

    trace = agents.Trace(stage=agents.Stage.EXTRACT)
    if selected and use_model and agents.is_available():
        # Refuses up front rather than discovering the overrun mid-run.
        plan_extraction(selected, budget)

    extracted = 0
    for artifact_id, artifact in selected:
        body = store.load_body(artifact_id)
        if body is None and not connector.stores_body:
            try:
                body = connector.fetch_body(artifact, config)
            except ConnectorError as exc:
                store.set_stage([artifact_id], "failed", reason=str(exc)[:200], run_id=run_id)
                outcome.notes.append(f"{artifact.title}: {exc}")
                continue

        result = extract_one(
            artifact, body, allowed_kinds=allowed_kinds,
            use_model=use_model, trace=trace,
        )
        if result is None:
            store.set_stage(
                [artifact_id], "failed",
                reason="nothing citable could be identified in it",
                run_id=run_id,
            )
            continue
        if result.note:
            outcome.notes.append(f"{artifact.title}: {result.note}")

        try:
            commit = commit_delta(
                tenant_id, result.delta, signals_by_artifact=result.signals
            )
        except DeltaRejected as exc:
            # The attribution gate did its job. Recorded, not swallowed: a
            # rejection here is a defect upstream and has to stay visible.
            store.set_stage(
                [artifact_id], "failed", reason=f"rejected at the write gate: {exc}"[:200],
                run_id=run_id,
            )
            outcome.notes.append(f"{artifact.title}: rejected — {exc}")
            logger.warning("delta rejected for %s: %s", artifact.source_id, exc)
            continue

        store.link_node(artifact_id, result.artifact_key, result.evidence_count)
        outcome.evidence_committed += result.evidence_count
        outcome.skills_touched.update(result.skills)
        extracted += 1
        logger.info(
            "extracted %s via %s: %s", artifact.source_id, result.by, commit.summary()
        )

    outcome.artifacts_extracted = extracted
    budget.record(Stage.EXTRACT, trace.usage.input_tokens + trace.usage.output_tokens)

    report = FunnelReport(
        stage=Stage.EXTRACT,
        items_in=len(selected),
        items_out=extracted,
        model=trace.model,
        input_tokens=trace.usage.input_tokens,
        output_tokens=trace.usage.output_tokens,
        cache_read_tokens=trace.usage.cache_read_tokens,
        max_context_tokens=trace.max_context_tokens,
    )
    outcome.reports.append(report)
    store.set_run_state(run_id, "committing")
    store.log_stage(run_id, report, duration_ms=int((time.monotonic() - started) * 1000))
