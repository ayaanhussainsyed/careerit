"""Postgres access for the graph layer.

Deliberately psycopg + hand-written SQL rather than an ORM or the Supabase REST
client: traversal is recursive CTEs and writes are `insert ... on conflict`, and
both fight an ORM. The REST client cannot express either.

**Pooled, and that is not premature optimisation.** Opening a connection to the
Supabase session pooler measured at ~2.1 seconds from here — TLS handshake plus
pooler auth, against a project in another continent. A single query costs ~0.3s
once the connection exists. So the cost of a page was dominated almost entirely
by how many times it said `connect()`, and the profile page said it five times:
ten seconds to render something the database answers in under two.

Pooling makes acquisition free and leaves only the round trips, which are
physics. What remains worth minimising is the NUMBER of queries per request, not
the number of connections — see `packages.ingest.store` for the read models that
exist so a page is a handful of round trips rather than a handful of modules
each doing their own.
"""
from __future__ import annotations

import atexit
import os
import threading
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

# Fixed, well-known tenant holding globally shared rows — the skill ontology and
# its clusters. Not a real user. Defined here rather than in `ontology` so both
# the writer and the ontology loader can import it without a cycle.
SYSTEM_TENANT = "00000000-0000-0000-0000-000000000001"

# Small on purpose. The Supabase session pooler allocates a real backend per
# connection, and a web app plus three ingestion workers does not need more.
POOL_MIN = 1
POOL_MAX = 8
CONNECT_TIMEOUT = 20
# How long a request waits for a free connection before failing loudly. A hung
# request is worse than an error that says the pool is saturated.
POOL_TIMEOUT = 30

_pool: ConnectionPool | None = None
_pool_lock = threading.Lock()
_pool_dsn: str | None = None


class DatabaseNotConfigured(RuntimeError):
    """DATABASE_URL is absent."""


def dsn() -> str:
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise DatabaseNotConfigured(
            "DATABASE_URL is not set. Add the Supabase session-pooler string to "
            ".env (Project → Connect → Session pooler)."
        )
    return url


def _get_pool() -> ConnectionPool:
    """The process-wide pool, created on first use.

    Rebuilt if DATABASE_URL changes underneath us, which only happens in tests —
    but a pool silently bound to a stale DSN is the kind of thing that wastes an
    afternoon, so it is cheap to rule out.
    """
    global _pool, _pool_dsn
    current = dsn()
    with _pool_lock:
        if _pool is not None and _pool_dsn == current:
            return _pool
        if _pool is not None:
            _pool.close()
        _pool = ConnectionPool(
            conninfo=current,
            min_size=POOL_MIN,
            max_size=POOL_MAX,
            timeout=POOL_TIMEOUT,
            kwargs={"connect_timeout": CONNECT_TIMEOUT, "row_factory": dict_row},
            # Do not block import on a database that may not be reachable yet;
            # the first caller pays for the first connection.
            open=True,
            check=ConnectionPool.check_connection,
        )
        _pool_dsn = current
        return _pool


def close_pool() -> None:
    global _pool, _pool_dsn
    with _pool_lock:
        if _pool is not None:
            _pool.close()
        _pool, _pool_dsn = None, None


atexit.register(close_pool)


@contextmanager
def connect(
    *, autocommit: bool = False, read_only: bool = False
) -> Iterator[psycopg.Connection]:
    """A pooled connection with dict rows. Commits on clean exit, rolls back on error.

    `read_only=True` halves the cost of a query. In the default mode every
    `execute` opens a transaction and the context manager closes it with a
    COMMIT — a second network round trip, which against a distant database costs
    as much as the query did. A SELECT has nothing to commit, so read paths take
    the connection in autocommit mode and pay for one trip instead of two.

    The flag is restored before the connection goes back, because leaking
    autocommit to the next borrower would quietly destroy `commit_delta`'s
    atomicity — its whole contract is that a delta failing partway leaves
    nothing behind, and that requires a real transaction.

    `autocommit=True` bypasses the pool entirely. It is for statements that
    cannot run inside a transaction block at all, which is rare enough that
    paying full connection cost is the right trade for keeping the pool clean.
    """
    if autocommit:
        with psycopg.connect(
            dsn(), connect_timeout=CONNECT_TIMEOUT, row_factory=dict_row
        ) as conn:
            conn.autocommit = True
            yield conn
        return

    if not read_only:
        with _get_pool().connection() as conn:
            yield conn
        return

    pool = _get_pool()
    conn = pool.getconn()
    previous = conn.autocommit
    try:
        conn.autocommit = True
        yield conn
    finally:
        try:
            conn.autocommit = previous
        finally:
            pool.putconn(conn)


def fetch_all(sql: str, params: tuple = ()) -> list[dict[str, Any]]:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def fetch_one(sql: str, params: tuple = ()) -> dict[str, Any] | None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone()


def execute(sql: str, params: tuple = ()) -> int:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return cur.rowcount
