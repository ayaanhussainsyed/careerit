"""Stage 3 — deciding what is worth reading in full.

Stage 2 dropped everything droppable for free. What survives is plausible, and
now each item costs a real extraction request, so something has to choose. Two
implementations answer the same question:

  deterministic   Scores provenance and volume. No model, no key, no cost. Runs
                  always, and runs FIRST even when a model is available.
  model           A batched Haiku pass over title + a 200-character head.

The ordering matters and is not an optimisation. The deterministic scorer is not
a fallback for the model — it is a pre-filter for it. Items it is confident about
in either direction never reach the model at all, so the model is asked only
about the genuinely ambiguous middle. On a realistic corpus that is a minority of
what arrives here, and the token bill scales with the ambiguity rather than the
volume.

The heuristic is deliberately about *provenance and shape*, never content. Judging
whether a document is any good is what stage 4 is for; judging whether it looks
like real work is something metadata answers better than prose does.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from packages.agents import client as agents
from packages.ingest.artifact import Artifact
from packages.ingest.funnel import (
    CACHED_PREFIX_TOKENS,
    FunnelReport,
    Stage,
    TokenBudget,
    TRIAGE_HEAD_CHARS,
    triage_item_tokens,
)

# Score at or above this is kept. Below `CONFIDENT_DROP` is dropped outright.
# Between them is the band a model is actually useful for.
KEEP_THRESHOLD = 0.45
CONFIDENT_KEEP = 0.70
CONFIDENT_DROP = 0.20

# Anything reaching stage 3 already survived the free filter, so it starts from
# a real floor rather than from zero. Without this the scorer measures
# provenance twice — once as the tier, once as everything the tier implies —
# and self-authored work can never clear the bar no matter how substantial.
BASE_SCORE = 0.25

# A file the user hand-picked and submitted is already curated by a human.
# Triage exists to sift ten thousand files nobody chose; second-guessing an
# explicit submission is out of its remit.
#
# This used to be a score of 0.55, which landed exactly inside the escalation
# band — so every hand-typed note went to the model, and the model threw it out
# with things like "personal claims without artifacts". Somebody described the
# startup they are building and the app silently binned it. A floor that the
# next stage can overrule is not a floor.
#
# It is now a hard keep: direct submissions skip the model entirely.
DIRECT_SUBMISSION_SCORE = 0.95

# How many artifacts share one model request. Bounded so a single request stays
# small enough to reason about, and so one bad batch is cheap to lose.
BATCH_SIZE = 25

# Titles that carry no information. Matched whole, so "Copy of Q3 plan" is
# penalised but "Untitled Rebellion" is not.
_GENERIC_TITLE = re.compile(
    r"^(untitled|document|new document|notes?|doc\d*|copy of .*|draft|"
    r"final|final final|test|temp|tmp|scratch|readme)\b",
    re.IGNORECASE,
)

# Tier contributes, but only modestly. Triage answers "is a full read worth it",
# which is a different question from "can this be cited" — a Tier D note about
# real work is worth reading precisely so the profile can say the work is
# unproven and name what would prove it.
TIER_SCORE = {"a": 0.22, "b": 0.20, "c": 0.15, "d": 0.08}

_BATCH_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["decisions"],
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "keep", "score", "reason"],
                "properties": {
                    "id": {"type": "string"},
                    "keep": {"type": "boolean"},
                    "score": {"type": "number", "minimum": 0, "maximum": 1},
                    "reason": {"type": "string", "maxLength": 120},
                },
            },
        }
    },
}


@dataclass
class Verdict:
    artifact_id: str
    keep: bool
    score: float
    reason: str
    by: str = "rules"          # 'rules' | 'model'


@dataclass
class TriageResult:
    kept: list[tuple[str, Artifact]] = field(default_factory=list)
    dropped: list[Verdict] = field(default_factory=list)
    verdicts: dict[str, Verdict] = field(default_factory=dict)
    report: FunnelReport | None = None
    escalated: int = 0         # how many the model was actually asked about


# --- the deterministic scorer -------------------------------------------------


def score(artifact: Artifact) -> tuple[float, str]:
    """A 0–1 estimate that a full read finds real evidence, plus the reasoning.

    The reason string is shown to the user verbatim, so it names the actual
    numbers rather than the score. "3 revisions, 40 words" explains a decision;
    "0.31" does not.
    """
    points = BASE_SCORE
    because: list[str] = []

    points += TIER_SCORE.get(artifact.tier or "d", 0.05)

    if artifact.third_party_assigned or artifact.third_party_reviewed:
        points += 0.15
        because.append("involves someone else's record")

    collaborators = artifact.collaborator_count or 0
    if collaborators >= 2:
        points += 0.10
        because.append(f"{collaborators} contributors")

    revisions = artifact.revision_count or 0
    if revisions >= 20:
        points += 0.15
        because.append(f"{revisions} revisions")
    elif revisions >= 5:
        points += 0.10
        because.append(f"{revisions} revisions")

    span = artifact.span_hours()
    if span is not None and span >= 24 * 7:
        points += 0.10
        because.append(f"worked on over {span / 24:.0f} days")
    elif span is not None and span >= 24:
        points += 0.05

    words = int(artifact.signals.get("word_count") or 0)
    if words >= 1_500:
        points += 0.15
        because.append(f"{words:,} words")
    elif words >= 400:
        points += 0.10
        because.append(f"{words:,} words")
    elif words and words < 120:
        points -= 0.10
        because.append(f"only {words} words")

    # Headings, bullets, numbered steps. Weak evidence that someone organised a
    # thought rather than typed a sentence about themselves — but it is the only
    # shape signal a plain-text artifact has.
    blocks = int(artifact.signals.get("structured_blocks") or 0)
    if blocks >= 3:
        points += 0.07
        because.append(f"{blocks} structured sections")

    # Repository-shaped signals. A repo has no word count, so without these it
    # would score on provenance alone and every repo would look identical.
    stars = int(artifact.signals.get("stars") or 0)
    if stars >= 25:
        points += 0.10
        because.append(f"{stars} stars")
    share = artifact.signals.get("authored_share")
    if isinstance(share, (int, float)) and share >= 0.5 and revisions >= 10:
        points += 0.05

    title = (artifact.title or "").strip()
    if not title or _GENERIC_TITLE.match(title):
        points -= 0.12
        because.append("uninformative title")
    elif len(title) >= 14:
        points += 0.05

    if artifact.signals.get("self_reported"):
        # Not a penalty on the person — a statement about what the artifact can
        # prove. It still gets read; it just cannot be cited on its own.
        because.append("self-reported")

    points = max(0.0, min(1.0, points))
    if is_direct(artifact):
        points = DIRECT_SUBMISSION_SCORE
        because = ["you gave us this directly"]

    reason = ", ".join(because[:4]) if because else "no strong signal either way"
    return round(points, 3), reason


def is_direct(artifact: Artifact) -> bool:
    """Did a person choose this specific thing and hand it over?

    Typed into the box, picked in a file dialog, or the address of their own
    site. As opposed to something we found by listing a drive or an account.
    """
    return bool(artifact.signals.get("user_submitted"))


def triage_rules(pairs: list[tuple[str, Artifact]]) -> dict[str, Verdict]:
    out: dict[str, Verdict] = {}
    for artifact_id, artifact in pairs:
        value, reason = score(artifact)
        out[artifact_id] = Verdict(
            artifact_id=artifact_id,
            keep=value >= KEEP_THRESHOLD,
            score=value,
            reason=reason,
        )
    return out


# --- the model pass -----------------------------------------------------------


def _head(artifact: Artifact, body: str | None) -> str:
    if body:
        return " ".join(body.split())[:TRIAGE_HEAD_CHARS]
    ref = artifact.raw_ref or {}
    return (ref.get("description") or "")[:TRIAGE_HEAD_CHARS]


def _describe(artifact_id: str, artifact: Artifact, body: str | None) -> dict:
    """One artifact as the model sees it. Bounded by construction."""
    facts = {
        k: v
        for k, v in artifact.signals.items()
        if k in (
            "word_count", "revision_count", "author_count", "edit_minutes",
            "commits_by_user", "contributor_count", "stars", "primary_language",
            "page_count", "self_reported",
        )
    }
    return {
        "id": artifact_id,
        "title": artifact.title[:160],
        "source": artifact.source_kind,
        "tier": artifact.tier,
        "signals": facts,
        "head": _head(artifact, body),
    }


def triage_model(
    pairs: list[tuple[str, Artifact]],
    bodies: dict[str, str | None],
    trace: agents.Trace,
) -> dict[str, Verdict]:
    """Batched relevance classification.

    A batch that fails does not fail the run: those artifacts keep the
    deterministic verdict they already have. Losing the model's opinion on
    twenty-five items is a degradation; losing the run is an outage.
    """
    out: dict[str, Verdict] = {}
    for start in range(0, len(pairs), BATCH_SIZE):
        batch = pairs[start : start + BATCH_SIZE]
        payload = [
            _describe(aid, art, bodies.get(aid)) for aid, art in batch
        ]
        user = (
            "Judge these artifacts.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=1)
        )
        try:
            completion = agents.complete_json(
                agents.Stage.TRIAGE, "triage", user, _BATCH_SCHEMA
            )
        except agents.ModelRefused:
            trace.refusals += 1
            continue
        except (agents.ModelError, agents.ModelUnavailable):
            trace.errors += 1
            continue

        trace.record(completion)
        known = {aid for aid, _ in batch}
        for d in completion.data.get("decisions", []):
            if d["id"] not in known:
                continue                      # ignore ids the model invented
            out[d["id"]] = Verdict(
                artifact_id=d["id"],
                keep=bool(d["keep"]),
                score=float(d["score"]),
                reason=(d.get("reason") or "").strip()[:120],
                by="model",
            )
    return out


# --- stage 3 ------------------------------------------------------------------


def run_triage(
    pairs: list[tuple[str, Artifact]],
    *,
    budget: TokenBudget,
    bodies: dict[str, str | None] | None = None,
    use_model: bool = False,
) -> TriageResult:
    """Stage 3, whole.

    The escalation band is the design: rules decide the obvious cases for free
    and the model only sees what they could not settle. When no key is present
    the rules simply decide everything, which is a narrower product rather than
    a broken one.
    """
    result = TriageResult()
    bodies = bodies or {}
    if not pairs:
        result.report = FunnelReport(stage=Stage.TRIAGE, items_in=0, items_out=0)
        return result

    verdicts = triage_rules(pairs)
    trace = agents.Trace(stage=agents.Stage.TRIAGE)

    if use_model and agents.is_available():
        ambiguous = [
            (aid, art) for aid, art in pairs
            if not is_direct(art)
            and CONFIDENT_DROP <= verdicts[aid].score < CONFIDENT_KEEP
        ]
        if ambiguous:
            avg = max(triage_item_tokens(a) for _, a in ambiguous)
            try:
                budget.reserve(Stage.TRIAGE, len(ambiguous), avg)
            except Exception:
                # Out of budget: the rules already produced a complete answer,
                # so the run continues with slightly blunter judgement.
                ambiguous = []
            if ambiguous:
                result.escalated = len(ambiguous)
                verdicts.update(triage_model(ambiguous, bodies, trace))

    by_id = dict(pairs)
    drops: dict[str, int] = {}
    for artifact_id, verdict in verdicts.items():
        if verdict.keep:
            result.kept.append((artifact_id, by_id[artifact_id]))
        else:
            result.dropped.append(verdict)
            drops[verdict.by] = drops.get(verdict.by, 0) + 1
    result.verdicts = verdicts

    budget.record(Stage.TRIAGE, trace.usage.input_tokens + trace.usage.output_tokens)
    result.report = FunnelReport(
        stage=Stage.TRIAGE,
        items_in=len(pairs),
        items_out=len(result.kept),
        model=trace.model,
        input_tokens=trace.usage.input_tokens,
        output_tokens=trace.usage.output_tokens,
        cache_read_tokens=trace.usage.cache_read_tokens,
        max_context_tokens=trace.max_context_tokens,
        drops=drops,
    )
    return result


def projected_cost(pairs: list[tuple[str, Artifact]]) -> int:
    """Worst-case token cost if every item escalated. Used for the budget page."""
    if not pairs:
        return 0
    avg = max(triage_item_tokens(a) for _, a in pairs)
    return CACHED_PREFIX_TOKENS + len(pairs) * avg
