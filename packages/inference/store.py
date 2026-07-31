"""Threads and messages for the Skill Inference tab.

Kept server-side rather than in the browser, and the reason is not sync. The
answers cite evidence keys, and a citation is only worth anything while the row
it points at is still resolvable. Storing the exchange beside the graph it was
derived from is what keeps "why did it tell me that in April" answerable in
June — including the trace, which records which channel found each row and what
the quality gate said about the prose.

Every statement filters on `tenant_id` explicitly, even where `thread_id` is
already a primary key. RLS is advisory here — the app connects through the
pooler as a superuser and bypasses it — so the tenant predicate in the SQL is
the actual isolation boundary, not a belt to its braces.
"""
from __future__ import annotations

import json
from typing import Any

from packages.graph.db import connect

# Long enough to tell two threads apart in a rail, short enough not to wrap.
TITLE_LIMIT = 52


def title_from(question: str) -> str:
    """A thread title from its opening question."""
    text = " ".join((question or "").split()) or "New thread"
    if len(text) <= TITLE_LIMIT:
        return text
    return text[: TITLE_LIMIT - 1].rstrip() + "…"


def create_thread(
    tenant_id: str, *, title: str = "New thread", mode: str = "auto"
) -> dict:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "insert into inference_thread (tenant_id, title, mode) values (%s, %s, %s) "
            "returning id::text, title, mode, created_at, updated_at",
            (tenant_id, title[:TITLE_LIMIT], mode),
        )
        row = cur.fetchone()
    return _thread(row)


def list_threads(tenant_id: str, *, limit: int = 30) -> list[dict]:
    """Threads newest-first, each with its message count and last exchange.

    `mode` is the thread's setting, and `last_mode` is what the most recent
    answer actually ran as. Both, because under `auto` the first is always
    'auto' and tells the rail nothing — the badge a person needs to see is which
    machine last spoke.
    """
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            select t.id::text, t.title, t.mode, t.created_at, t.updated_at,
                   count(m.id)                                     as messages,
                   max(m.at) filter (where m.role = 'assistant')   as last_answer,
                   (select m2.mode
                      from inference_message m2
                     where m2.thread_id = t.id and m2.mode is not null
                     order by m2.at desc
                     limit 1)                                      as last_mode
            from inference_thread t
            left join inference_message m on m.thread_id = t.id
            where t.tenant_id = %s
            group by t.id
            order by t.updated_at desc
            limit %s
            """,
            (tenant_id, limit),
        )
        return [_thread(r) for r in cur.fetchall()]


def get_thread(tenant_id: str, thread_id: str) -> dict | None:
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select id::text, title, mode, created_at, updated_at from inference_thread "
            "where id = %s and tenant_id = %s",
            (thread_id, tenant_id),
        )
        row = cur.fetchone()
    return _thread(row) if row else None


def set_mode(tenant_id: str, thread_id: str, mode: str) -> None:
    """Change a thread's mode. Does not touch `updated_at`.

    Deliberately: `updated_at` orders the rail and means "something was said
    here". Flipping a picker is not something said, and letting it reorder the
    rail would move a thread above conversations that actually progressed.
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update inference_thread set mode = %s where id = %s and tenant_id = %s",
            (mode, thread_id, tenant_id),
        )


def messages(tenant_id: str, thread_id: str, *, limit: int = 100) -> list[dict]:
    """The exchange, oldest first — the order it is read and replayed in."""
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            select id::text, role, body, trace, tree, verdict, mode, at
            from inference_message
            where thread_id = %s and tenant_id = %s
            order by at asc
            limit %s
            """,
            (thread_id, tenant_id, limit),
        )
        return [_message(r) for r in cur.fetchall()]


def history_for(tenant_id: str, thread_id: str, *, turns: int = 8) -> list[dict]:
    """The last few turns, shaped for the rewriter. Bodies only, no traces."""
    rows = messages(tenant_id, thread_id, limit=200)
    return [{"role": r["role"], "body": r["body"]} for r in rows[-turns:]]


def context_for(tenant_id: str, thread_id: str, *, turns: int = 8) -> dict:
    """Everything the ask path needs about a thread's past, in one round trip.

    `history_for` and a separate "what mode did the last answer run as" query
    are two questions with one answer set, and against a database where the
    round trip costs more than the query, asking twice is the whole cost. Same
    argument as the read models in `packages.ingest.store`.

    `last_mode` is the mode of the most recent *assistant* message. The user's
    own rows carry no mode — they were not produced by a pipeline — so reading
    the last row of any role would return None on the turn currently being
    written and lose continuity on exactly the request that needs it.
    """
    rows = messages(tenant_id, thread_id, limit=200)
    last_mode = next(
        (r["mode"] for r in reversed(rows) if r["role"] == "assistant" and r.get("mode")),
        None,
    )
    return {
        "history": [{"role": r["role"], "body": r["body"]} for r in rows[-turns:]],
        "last_mode": last_mode,
    }


def add_message(
    tenant_id: str,
    thread_id: str,
    *,
    role: str,
    body: str,
    trace: dict | None = None,
    tree: dict | None = None,
    verdict: str | None = None,
    mode: str | None = None,
) -> dict:
    """Append one message and touch the thread. One transaction, two statements.

    Together, because a message whose thread did not move to the top of the rail
    is a message the person cannot find.

    `mode` is the pipeline that actually ran, not the thread's setting. Under
    `auto` those differ on every row, and the resolved one is the only record of
    which machine wrote this.
    """
    if role not in ("user", "assistant"):
        raise ValueError(f"role must be user or assistant, got {role!r}")

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into inference_message
                (thread_id, tenant_id, role, body, trace, tree, verdict, mode)
            select %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s
            -- The subquery is the authorisation check. Without it a guessed
            -- thread id would write into somebody else's conversation, and the
            -- insert has no other predicate that could stop it.
            where exists (
                select 1 from inference_thread
                where id = %s and tenant_id = %s
            )
            returning id::text, role, body, trace, tree, verdict, mode, at
            """,
            (
                thread_id, tenant_id, role, body,
                json.dumps(trace or {}),
                json.dumps(tree) if tree is not None else None,
                verdict,
                mode,
                thread_id, tenant_id,
            ),
        )
        row = cur.fetchone()
        if row is None:
            raise PermissionError("No such thread for this tenant.")
        cur.execute(
            "update inference_thread set updated_at = now() "
            "where id = %s and tenant_id = %s",
            (thread_id, tenant_id),
        )
    return _message(row)


def rename_thread(tenant_id: str, thread_id: str, title: str) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update inference_thread set title = %s, updated_at = now() "
            "where id = %s and tenant_id = %s",
            (title[:TITLE_LIMIT], thread_id, tenant_id),
        )


def delete_thread(tenant_id: str, thread_id: str) -> bool:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "delete from inference_thread where id = %s and tenant_id = %s",
            (thread_id, tenant_id),
        )
        return cur.rowcount > 0


def latest_tree(tenant_id: str, thread_id: str) -> dict | None:
    """The most recent tree in a thread — what the panel shows on reload."""
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            "select tree from inference_message "
            "where thread_id = %s and tenant_id = %s and tree is not null "
            "order by at desc limit 1",
            (thread_id, tenant_id),
        )
        row = cur.fetchone()
    return (row or {}).get("tree")


# --- shaping ------------------------------------------------------------------


def _thread(row: dict[str, Any] | None) -> dict:
    if not row:
        return {}
    return {
        "id": row["id"],
        "title": row["title"],
        "mode": row.get("mode") or "auto",
        # What the last answer actually ran as. Absent on a thread nobody has
        # answered in yet, which the rail renders as no badge rather than as
        # a guess.
        "last_mode": row.get("last_mode"),
        "created_at": _iso(row.get("created_at")),
        "updated_at": _iso(row.get("updated_at")),
        "messages": int(row.get("messages") or 0),
        "last_answer": _iso(row.get("last_answer")),
    }


def _message(row: dict[str, Any]) -> dict:
    return {
        "id": row["id"],
        "role": row["role"],
        "body": row["body"],
        "trace": row.get("trace") or {},
        "tree": row.get("tree"),
        "verdict": row.get("verdict"),
        "mode": row.get("mode"),
        "at": _iso(row.get("at")),
    }


def _iso(value) -> str | None:
    return value.isoformat() if value is not None and hasattr(value, "isoformat") else None
