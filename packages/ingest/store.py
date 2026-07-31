"""Persistence for the ingestion layer.

Everything the funnel needs to remember between stages, and everything the UI
needs to read back. Plain SQL for the same reason the graph layer uses it: these
are upserts with conflict semantics that matter, and an ORM obscures exactly the
part that has to be right.

Two invariants worth stating up front, because both are load-bearing:

  Enumeration is idempotent on `content_hash`. Re-enumerating an unchanged Drive
  or repo touches no rows and resets no stages, so the second run of a source
  costs nothing and — more importantly — does not undo triage decisions already
  paid for. An artifact whose content genuinely changed is reset to
  `enumerated`, which is what makes incremental re-ingestion correct rather than
  merely cheap.

  Bodies live in exactly one table. `artifact_index` is metadata; `artifact_body`
  is content, and only for sources with no re-readable origin (an upload, a
  pasted note). GitHub bodies are never stored because GitHub can be asked again.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from packages.graph.db import connect
from packages.ingest.artifact import Artifact
from packages.ingest.funnel import FunnelReport

# An upload big enough to exceed this is stored truncated, with the fact
# recorded. Well above any document a person writes; the cap exists to stop one
# pathological file from becoming a database problem.
MAX_BODY_CHARS = 400_000


# --- profile ------------------------------------------------------------------


def get_profile(tenant_id: str) -> dict | None:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute("select * from profile where tenant_id = %s", (tenant_id,))
        return cur.fetchone()


def upsert_profile(
    tenant_id: str,
    *,
    age_band: str,
    goal: str,
    birth_year: int | None,
    is_minor: bool,
    jurisdiction: str | None,
    domain_hint: str | None = None,
    display_name: str | None = None,
    onboarded: bool = True,
) -> dict:
    """Create or update the profile row. Everything downstream references it."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into profile
              (tenant_id, age_band, goal, birth_year, is_minor, jurisdiction,
               domain_hint, display_name, onboarded_at)
            values (%s, %s, %s, %s, %s, %s, %s, %s,
                    case when %s then now() else null end)
            on conflict (tenant_id) do update set
              age_band     = excluded.age_band,
              goal         = excluded.goal,
              birth_year   = excluded.birth_year,
              is_minor     = excluded.is_minor,
              jurisdiction = excluded.jurisdiction,
              domain_hint  = coalesce(excluded.domain_hint, profile.domain_hint),
              display_name = coalesce(excluded.display_name, profile.display_name),
              -- Never re-stamp: onboarding happened once, and when matters.
              onboarded_at = coalesce(profile.onboarded_at, excluded.onboarded_at),
              updated_at   = now()
            returning *
            """,
            (
                tenant_id, age_band, goal, birth_year, is_minor, jurisdiction,
                domain_hint, display_name, onboarded,
            ),
        )
        row = cur.fetchone()
        conn.commit()
    return row


def ensure_profile_exists(tenant_id: str) -> None:
    """Minimal row so foreign keys resolve, without claiming to know the user.

    `onboarded_at` stays null, which is how the app knows to still ask.
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "insert into profile (tenant_id, age_band, goal) "
            "values (%s, 'professional', 'discover') on conflict do nothing",
            (tenant_id,),
        )
        conn.commit()


# --- connections + consent ----------------------------------------------------


def list_connections(tenant_id: str) -> dict[str, dict]:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select * from source_connection where tenant_id = %s", (tenant_id,)
        )
        return {r["source_kind"]: r for r in cur.fetchall()}


def set_connection(
    tenant_id: str,
    source_kind: str,
    *,
    status: str,
    account_label: str | None = None,
    scopes: Iterable[str] = (),
    credential_id: str | None = None,
    error: str | None = None,
) -> dict:
    """Record a connection's state.

    No credential material passes through here. `credential_id` is a pointer to
    a vault entry; the secret is substituted at egress and never stored.
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into source_connection
              (tenant_id, source_kind, status, account_label, scopes,
               credential_id, connected_at, last_error)
            values (%s, %s, %s, %s, %s, %s,
                    case when %s = 'connected' then now() else null end, %s)
            on conflict (tenant_id, source_kind) do update set
              status        = excluded.status,
              account_label = coalesce(excluded.account_label, source_connection.account_label),
              scopes        = excluded.scopes,
              credential_id = coalesce(excluded.credential_id, source_connection.credential_id),
              connected_at  = coalesce(source_connection.connected_at, excluded.connected_at),
              last_error    = excluded.last_error
            returning *
            """,
            (
                tenant_id, source_kind, status, account_label, list(scopes),
                credential_id, status, error,
            ),
        )
        row = cur.fetchone()
        conn.commit()
    return row


def mark_synced(tenant_id: str, source_kind: str) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update source_connection set last_synced_at = now() "
            "where tenant_id = %s and source_kind = %s",
            (tenant_id, source_kind),
        )
        conn.commit()


def record_consent(
    tenant_id: str,
    source_kind: str,
    *,
    action: str,
    purpose: str,
    scopes: Iterable[str] = (),
    actor: str = "user",
    guardian_email: str | None = None,
    guardian_method: str | None = None,
    guardian_verified: bool = False,
    notes: dict | None = None,
) -> int:
    """Append a consent event. Never an update — a revocation is a new row.

    The point of a consent record is that the history survives: "was this
    permitted at the time the data was read" has to remain answerable after the
    permission is withdrawn.
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into consent_event
              (tenant_id, source_kind, action, purpose, scopes, guardian_email,
               guardian_verified_at, guardian_method, actor, notes)
            values (%s, %s, %s, %s, %s, %s,
                    case when %s then now() else null end, %s, %s, %s)
            returning id
            """,
            (
                tenant_id, source_kind, action, purpose, list(scopes),
                guardian_email, guardian_verified, guardian_method, actor,
                json.dumps(notes or {}, sort_keys=True),
            ),
        )
        row_id = cur.fetchone()["id"]
        conn.commit()
    return int(row_id)


def latest_consent(tenant_id: str, source_kind: str) -> dict | None:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select * from consent_event where tenant_id = %s and source_kind = %s "
            "order by at desc limit 1",
            (tenant_id, source_kind),
        )
        return cur.fetchone()


def has_consent(tenant_id: str, source_kind: str) -> bool:
    event = latest_consent(tenant_id, source_kind)
    return bool(event and event["action"] == "granted")


def consent_log(tenant_id: str, limit: int = 100) -> list[dict]:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select * from consent_event where tenant_id = %s "
            "order by at desc limit %s",
            (tenant_id, limit),
        )
        return cur.fetchall()


# --- artifacts ----------------------------------------------------------------


@dataclass
class EnumerationResult:
    """What stage 1 did. `unchanged` is the number that matters on a re-run."""

    seen: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    ids: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.ids is None:
            self.ids = []

    @property
    def is_noop(self) -> bool:
        return not (self.inserted or self.updated)


def upsert_artifacts(
    tenant_id: str,
    artifacts: list[Artifact],
    *,
    run_id: str | None = None,
) -> EnumerationResult:
    """Stage 1's write. Metadata only, and idempotent on content hash.

    Three outcomes per artifact, and the distinction between them is the whole
    point of re-running a source:

      new         insert, stage 'enumerated'
      changed     update, stage reset to 'enumerated' so it is reconsidered
      unchanged   nothing at all — no write, and crucially no stage reset, so a
                  triage decision already paid for is not thrown away
    """
    result = EnumerationResult(seen=len(artifacts))
    if not artifacts:
        return result

    with connect() as conn, conn.cursor() as cur:
        for art in artifacts:
            row = art.to_row(tenant_id)
            cur.execute(
                "select id, content_hash from artifact_index "
                "where tenant_id = %s and source_kind = %s and source_id = %s",
                (tenant_id, art.source_kind, art.source_id),
            )
            prior = cur.fetchone()

            if prior and prior["content_hash"] and bytes(prior["content_hash"]) == row["content_hash"]:
                result.unchanged += 1
                result.ids.append(str(prior["id"]))
                continue

            cur.execute(
                """
                insert into artifact_index
                  (tenant_id, source_kind, source_id, external_url, title,
                   mime_type, authored_by_user, collaborator_count,
                   revision_count, first_touched_at, last_touched_at, size_bytes,
                   tier, tier_rationale, declared_tier, declared_reason,
                   signals, raw_ref, content_hash,
                   stage, last_run_id, updated_at)
                values (%(tenant_id)s, %(source_kind)s, %(source_id)s,
                        %(external_url)s, %(title)s, %(mime_type)s,
                        %(authored_by_user)s, %(collaborator_count)s,
                        %(revision_count)s, %(first_touched_at)s,
                        %(last_touched_at)s, %(size_bytes)s, %(tier)s,
                        %(tier_rationale)s, %(declared_tier)s, %(declared_reason)s,
                        %(signals)s, %(raw_ref)s,
                        %(content_hash)s, 'enumerated', %(run_id)s, now())
                on conflict (tenant_id, source_kind, source_id) do update set
                  external_url       = excluded.external_url,
                  title              = excluded.title,
                  mime_type          = excluded.mime_type,
                  authored_by_user   = excluded.authored_by_user,
                  collaborator_count = excluded.collaborator_count,
                  revision_count     = excluded.revision_count,
                  first_touched_at   = excluded.first_touched_at,
                  last_touched_at    = excluded.last_touched_at,
                  size_bytes         = excluded.size_bytes,
                  tier               = excluded.tier,
                  tier_rationale     = excluded.tier_rationale,
                  declared_tier      = excluded.declared_tier,
                  declared_reason    = excluded.declared_reason,
                  signals            = excluded.signals,
                  raw_ref            = excluded.raw_ref,
                  content_hash       = excluded.content_hash,
                  stage              = 'enumerated',
                  stage_reason       = null,
                  last_run_id        = excluded.last_run_id,
                  updated_at         = now()
                returning id
                """,
                {**row, "run_id": run_id},
            )
            result.ids.append(str(cur.fetchone()["id"]))
            if prior:
                result.updated += 1
            else:
                result.inserted += 1
        conn.commit()
    return result


def _to_artifact(row: dict) -> Artifact:
    """Rehydrate an Artifact from its index row.

    Every field the funnel and the tier classifier read is stored, so a later
    stage never has to go back to the source system just to make a decision.
    """
    return Artifact(
        source_kind=row["source_kind"],
        source_id=row["source_id"],
        title=row["title"] or "",
        external_url=row["external_url"],
        mime_type=row["mime_type"],
        authored_by_user=row["authored_by_user"],
        collaborator_count=row["collaborator_count"],
        revision_count=row["revision_count"],
        first_touched_at=row["first_touched_at"],
        last_touched_at=row["last_touched_at"],
        size_bytes=row["size_bytes"],
        third_party_assigned=bool((row["signals"] or {}).get("third_party_assigned")),
        third_party_reviewed=bool((row["signals"] or {}).get("third_party_reviewed")),
        signals=row["signals"] or {},
        raw_ref=row["raw_ref"] or {},
        # Restored, not recomputed. Stage 2 tiers artifacts read back from this
        # table, so a declaration that does not survive the round trip silently
        # becomes the source's ceiling for everything.
        declared_tier=row.get("declared_tier"),
        declared_reason=row.get("declared_reason") or "",
        tier=row["tier"],
        tier_rationale=row["tier_rationale"] or "",
    )


def artifacts_at_stage(
    tenant_id: str,
    stage: str,
    *,
    source_kind: str | None = None,
    limit: int = 5_000,
) -> list[tuple[str, Artifact]]:
    """(artifact_id, Artifact) pairs at a given funnel stage."""
    sql = (
        "select * from artifact_index where tenant_id = %s and stage = %s"
        + (" and source_kind = %s" if source_kind else "")
        + " order by last_touched_at desc nulls last, enumerated_at desc limit %s"
    )
    params: tuple = (
        (tenant_id, stage, source_kind, limit) if source_kind
        else (tenant_id, stage, limit)
    )
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return [(str(r["id"]), _to_artifact(r)) for r in cur.fetchall()]


# Terminal-looking stages that are really only "we decided no, last time".
# Nothing was written to the graph from any of them, so re-opening one costs a
# second opinion and risks nothing.
RECONSIDERABLE = ("filtered_out", "triaged_out", "failed")


def reopen_dropped(tenant_id: str, source_kind: str | None = None) -> int:
    """Put previously dropped artifacts back at the start of the funnel.

    Enumeration hashes content and skips anything unchanged, which is what makes
    a refresh cheap — but it also means a drop is permanent even after the code
    that made it has been fixed. When GitHub repositories were being rejected
    for having names shorter than twelve words, correcting that reached nobody
    who had already connected: their repositories sat at `filtered_out`, and
    every later run saw them as unchanged and never looked again.

    So a decision to drop is treated as provisional. The evidence a person gave
    us does not expire because of what we believed on the day they gave it.
    """
    sql = (
        "update artifact_index set stage = 'enumerated', stage_reason = null, "
        "updated_at = now() where tenant_id = %s and stage = any(%s)"
        + (" and source_kind = %s" if source_kind else "")
    )
    params: tuple = (
        (tenant_id, list(RECONSIDERABLE), source_kind) if source_kind
        else (tenant_id, list(RECONSIDERABLE))
    )
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        n = cur.rowcount
        conn.commit()
    return n


def set_stage(
    artifact_ids: Iterable[str],
    stage: str,
    *,
    reason: str | None = None,
    score: float | None = None,
    run_id: str | None = None,
) -> int:
    """Advance or drop artifacts. `reason` is shown to the user verbatim."""
    ids = list(artifact_ids)
    if not ids:
        return 0
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update artifact_index set stage = %s, stage_reason = %s, "
            "triage_score = coalesce(%s, triage_score), "
            "last_run_id = coalesce(%s, last_run_id), updated_at = now() "
            "where id = any(%s)",
            (stage, reason, score, run_id, ids),
        )
        n = cur.rowcount
        conn.commit()
    return n


def apply_tiers(pairs: Iterable[tuple[str, Artifact]]) -> int:
    """Write back tiers computed by the deterministic classifier in stage 2."""
    rows = [(a.tier, a.tier_rationale, aid) for aid, a in pairs if a.tier]
    if not rows:
        return 0
    with connect() as conn, conn.cursor() as cur:
        cur.executemany(
            "update artifact_index set tier = %s, tier_rationale = %s, "
            "updated_at = now() where id = %s",
            rows,
        )
        n = cur.rowcount
        conn.commit()
    return n


def link_node(artifact_id: str, node_key: str, evidence_count: int) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update artifact_index set node_key = %s, evidence_count = %s, "
            "stage = 'extracted', updated_at = now() where id = %s",
            (node_key, evidence_count, artifact_id),
        )
        conn.commit()


# --- bodies -------------------------------------------------------------------


def store_body(tenant_id: str, artifact_id: str, body: str) -> bool:
    """Persist content for a source with no re-readable origin.

    Returns whether it had to be truncated. Callers record that on the run so a
    cut document is visible rather than silently partial.
    """
    text = body or ""
    truncated = len(text) > MAX_BODY_CHARS
    kept = text[:MAX_BODY_CHARS] if truncated else text
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into artifact_body (artifact_id, tenant_id, body, byte_len, truncated)
            values (%s, %s, %s, %s, %s)
            on conflict (artifact_id) do update set
              body = excluded.body, byte_len = excluded.byte_len,
              truncated = excluded.truncated, stored_at = now()
            """,
            (artifact_id, tenant_id, kept, len(kept.encode()), truncated),
        )
        conn.commit()
    return truncated


def load_body(artifact_id: str) -> str | None:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute("select body from artifact_body where artifact_id = %s", (artifact_id,))
        row = cur.fetchone()
        return row["body"] if row else None


# --- runs ---------------------------------------------------------------------


def start_run(
    tenant_id: str,
    source_kind: str,
    *,
    token_budget: int,
    mode: str,
    input_hash: bytes | None = None,
) -> str:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into ingest_run
              (tenant_id, source_kind, state, token_budget, mode, input_hash)
            values (%s, %s, 'queued', %s, %s, %s)
            returning id
            """,
            (tenant_id, source_kind, token_budget, mode, input_hash),
        )
        run_id = str(cur.fetchone()["id"])
        conn.commit()
    return run_id


def set_run_state(run_id: str, state: str, *, error: str | None = None) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update ingest_run set state = %s, error = %s, "
            "finished_at = case when %s in ('done','failed','cancelled','budget_exceeded') "
            "then now() else finished_at end where id = %s",
            (state, error, state, run_id),
        )
        conn.commit()


def finish_run(run_id: str, *, tokens_spent: int, stats: dict) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update ingest_run set tokens_spent = %s, stats = %s where id = %s",
            (tokens_spent, json.dumps(stats, sort_keys=True, default=str), run_id),
        )
        conn.commit()


def log_stage(run_id: str, report: FunnelReport, *, duration_ms: int = 0) -> None:
    row = report.to_row(run_id)
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into ingest_stage_log
              (run_id, stage, items_in, items_out, model, input_tokens,
               output_tokens, cache_read_tokens, max_context_tokens, drops,
               duration_ms)
            values (%(run_id)s, %(stage)s, %(items_in)s, %(items_out)s, %(model)s,
                    %(input_tokens)s, %(output_tokens)s, %(cache_read_tokens)s,
                    %(max_context_tokens)s, %(drops)s, %(duration_ms)s)
            """,
            {
                **row,
                "drops": json.dumps(report.drops, sort_keys=True),
                "duration_ms": duration_ms,
            },
        )
        conn.commit()


def get_run(run_id: str) -> dict | None:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute("select * from ingest_run where id = %s", (run_id,))
        return cur.fetchone()


def run_stages(run_id: str) -> list[dict]:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select * from ingest_stage_log where run_id = %s order by id", (run_id,)
        )
        return cur.fetchall()


def recent_runs(tenant_id: str, limit: int = 10) -> list[dict]:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            select r.*, sc.label as source_label
            from ingest_run r
            left join source_catalog sc on sc.kind = r.source_kind
            where r.tenant_id = %s
            order by r.started_at desc limit %s
            """,
            (tenant_id, limit),
        )
        return cur.fetchall()


def active_run(tenant_id: str) -> dict | None:
    """A run still in flight, if any. Used to keep the UI from starting two."""
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select * from ingest_run where tenant_id = %s and state not in "
            "('done','failed','cancelled','budget_exceeded') "
            "order by started_at desc limit 1",
            (tenant_id,),
        )
        return cur.fetchone()


# --- read models for the UI ---------------------------------------------------


def profile_bundle(tenant_id: str, *, run_limit: int = 5) -> dict:
    """Everything a signed-in page needs about a tenant, in ONE round trip.

    Five lookups that every page wants together — and `active_run` is wanted by
    literally every page, because the navigation shows a live-run pill. Against a
    database on another continent each round trip costs ~390ms, so issuing these
    separately made the dashboard a second and a half slower than the work it was
    doing. Round trips are the entire cost model here and their number is the only
    part of it we control, so collapsing them is the optimisation, not a micro one.

    Timestamps come back as ISO strings rather than datetimes because they arrive
    through `row_to_json`. `_revive` puts them back, so callers see the same
    shapes the individual queries returned and nothing downstream has to care
    which path fetched a row.
    """
    sql = """
    select
      (select row_to_json(p) from profile p where p.tenant_id = %(t)s) as profile,
      (select coalesce(json_object_agg(stage, n), '{}'::json) from (
          select stage::text as stage, count(*) as n
          from artifact_index where tenant_id = %(t)s group by stage
       ) s) as stage_counts,
      (select coalesce(json_agg(row_to_json(c)), '[]'::json)
       from source_connection c where c.tenant_id = %(t)s) as connections,
      (select coalesce(json_agg(row_to_json(r) order by r.started_at desc), '[]'::json)
       from (
          select run.*, sc.label as source_label
          from ingest_run run
          left join source_catalog sc on sc.kind = run.source_kind
          where run.tenant_id = %(t)s
          order by run.started_at desc limit %(n)s
       ) r) as runs,
      (select row_to_json(a) from (
          select * from ingest_run
          where tenant_id = %(t)s
            and state not in ('done','failed','cancelled','budget_exceeded')
          order by started_at desc limit 1
       ) a) as active_run
    """
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(sql, {"t": tenant_id, "n": run_limit})
        row = cur.fetchone() or {}

    runs = [_revive(r) for r in (row.get("runs") or [])]
    return {
        "profile": _revive(row.get("profile")),
        "stage_counts": {k: int(v) for k, v in (row.get("stage_counts") or {}).items()},
        "connections": {
            c["source_kind"]: _revive(c) for c in (row.get("connections") or [])
        },
        "runs": runs,
        "active_run": _revive(row.get("active_run")),
    }


_TS_FIELDS = (
    "started_at", "finished_at", "connected_at", "last_synced_at", "created_at",
    "updated_at", "onboarded_at", "at", "enumerated_at", "guardian_verified_at",
)


def _revive(row: dict | None) -> dict | None:
    """Turn `row_to_json`'s ISO strings back into datetimes.

    Without this a template that calls `.strftime` on a run's timestamp raises,
    and it would only do so on the pages that happen to use the bundled query —
    exactly the sort of inconsistency that makes a refactor look risky.
    """
    if not row:
        return row
    for field in _TS_FIELDS:
        value = row.get(field)
        if isinstance(value, str):
            try:
                row[field] = datetime.fromisoformat(value)
            except ValueError:
                pass
    return row


def stage_counts(tenant_id: str) -> dict[str, int]:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select stage, count(*) n from artifact_index where tenant_id = %s "
            "group by stage",
            (tenant_id,),
        )
        return {r["stage"]: int(r["n"]) for r in cur.fetchall()}


def tier_counts(tenant_id: str) -> dict[str, int]:
    """Artifacts by tier, over everything that survived the free filter.

    This is the hero metric's denominator: what proportion of a person's
    evidence is actually citable, rather than how much of it there is.
    """
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select coalesce(tier::text, 'untiered') t, count(*) n "
            "from artifact_index where tenant_id = %s "
            "and stage in ('selected','extracted','triaged_out') group by 1",
            (tenant_id,),
        )
        return {r["t"]: int(r["n"]) for r in cur.fetchall()}


def dropped_artifacts(tenant_id: str, limit: int = 50) -> list[dict]:
    """What was skipped and why — so a missing file is explained, not mysterious."""
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            select title, source_kind, stage, stage_reason, external_url
            from artifact_index
            where tenant_id = %s and stage in ('filtered_out','triaged_out','failed')
            order by updated_at desc limit %s
            """,
            (tenant_id, limit),
        )
        return cur.fetchall()


def extracted_artifacts(tenant_id: str, limit: int = 200) -> list[dict]:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            select a.*, sc.label as source_label
            from artifact_index a
            left join source_catalog sc on sc.kind = a.source_kind
            where a.tenant_id = %s and a.stage = 'extracted'
            order by a.evidence_count desc, a.updated_at desc limit %s
            """,
            (tenant_id, limit),
        )
        return cur.fetchall()


def evidence_rows(tenant_id: str, limit: int | None = 200) -> list[dict]:
    """Live evidence nodes with the artifact behind each one.

    Reads the graph rather than `artifact_index` because the graph is the record
    of what was actually committed — an artifact can be marked extracted while
    its evidence was rejected by the attribution gate, and this shows the truth.

    `limit=None` returns everything, and the assessment uses it that way on
    purpose: proof coverage is a ratio over ALL evidence, and computing it from
    a page's worth would quietly report a number for a sample while presenting
    it as a fact about the profile.
    """
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            select
              ev.key                    as evidence_key,
              ev.props->>'claim'        as claim,
              ev.props->>'kind'         as kind,
              ev.tier                   as tier,
              ev.confidence             as confidence,
              ev.props->'skills'        as skills,
              ev.valid_from             as at,
              art.key                   as artifact_key,
              art.props->>'title'       as artifact_title,
              art.props->>'source_kind' as source_kind,
              art.props->>'external_url' as external_url
            from node ev
            left join edge fe on fe.src = ev.id and fe.rel = 'extracted_from'
                             and fe.valid_to is null
            left join node art on art.id = fe.dst and art.valid_to is null
            where ev.tenant_id = %s and ev.kind = 'evidence' and ev.valid_to is null
            order by ev.tier nulls last, ev.valid_from desc
            limit %s
            """,
            (tenant_id, limit),          # psycopg renders None as SQL NULL: no limit
        )
        return cur.fetchall()


def evidence_totals(tenant_id: str) -> dict[str, int]:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select coalesce(tier::text,'none') t, count(*) n from node "
            "where tenant_id = %s and kind = 'evidence' and valid_to is null "
            "group by 1",
            (tenant_id,),
        )
        return {r["t"]: int(r["n"]) for r in cur.fetchall()}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)
