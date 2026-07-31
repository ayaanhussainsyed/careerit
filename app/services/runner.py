"""Running an ingestion without blocking the request.

A note ingests in under a second; a GitHub account is twenty-five HTTP calls and
takes fifteen. Holding a request open for the second case gives the user a blank
tab and no way to tell a slow run from a hung one, so the work goes to a thread
and the browser is redirected to a progress page immediately.

**This is a thread pool, not a queue, and the difference matters.** A server
restart mid-run leaves the run row stuck in whatever state it reached. That is
acceptable now because run state lives in Postgres rather than in memory — the
progress page is a read over `ingest_run` and `ingest_stage_log`, so a reload
never loses progress and two tabs agree. Making a crashed run resume rather than
merely be visible is F5's job (`pgmq` plus a durable state machine), and this
module is the seam it will replace.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from packages.ingest import pipeline, store
from packages.ingest.connectors import ConnectorError
from packages.ingest.connectors import get as get_connector

logger = logging.getLogger(__name__)

# Small on purpose. Each worker holds a database connection and may hold a
# GitHub rate-limit budget; more of them would contend for both.
_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="ingest")


def launch(
    tenant_id: str, source_kind: str, config: dict, *, reconsider: bool = False
) -> str:
    """Start a run in the background. Returns the run id immediately."""
    run_id = pipeline.open_run(tenant_id, source_kind)
    _POOL.submit(_execute, tenant_id, source_kind, config, run_id, reconsider)
    return run_id


def refreshable(tenant_id: str) -> list[tuple[str, dict]]:
    """Connected sources that can be read again without asking for anything.

    An upload is absent by design, not by omission: a LinkedIn archive is a file
    the person exported once and there is no address to go back to. Saying so is
    better than a button that appears to work and quietly does nothing.
    """
    out: list[tuple[str, dict]] = []
    for kind, connection in store.list_connections(tenant_id).items():
        if connection.get("status") != "connected":
            continue
        try:
            connector = get_connector(kind)
        except ConnectorError:
            continue                      # in the registry, nothing reads it yet
        config = connector.refresh_config(connection)
        if config:
            out.append((kind, config))
    return out


def refresh(tenant_id: str, kinds: Iterable[str] | None = None) -> list[str]:
    """Re-read live sources. Returns the run ids started.

    Cheap to call often, and that is a property of the pipeline rather than a
    hope: enumeration hashes each artifact's content, so a repository with no
    new commits is recognised as unchanged, skips every later stage, and spends
    no tokens. Only what actually moved since last time costs anything.
    """
    wanted = set(kinds) if kinds else None
    # Always reconsidering is the point. A refresh is what a person presses when
    # their profile looks wrong, and the most common reason it looks wrong is
    # something we decided to leave out.
    return [
        launch(tenant_id, kind, config, reconsider=True)
        for kind, config in refreshable(tenant_id)
        if wanted is None or kind in wanted
    ]


def _execute(
    tenant_id: str, source_kind: str, config: dict, run_id: str,
    reconsider: bool = False,
) -> None:
    # The environment does not follow a thread the way an app context does, and
    # the pipeline reads DATABASE_URL and the API keys straight from os.environ.
    # Touching it here is a cheap assertion that they are actually present.
    if not os.environ.get("DATABASE_URL"):
        store.set_run_state(run_id, "failed", error="DATABASE_URL is not configured.")
        return
    try:
        outcome = pipeline.run_ingest(
            tenant_id, source_kind, config, run_id=run_id, reconsider=reconsider
        )
        logger.info("run %s: %s", run_id, outcome.summary())
    except pipeline.ConsentMissing as exc:
        store.set_run_state(run_id, "failed", error=str(exc))
    except Exception as exc:                       # noqa: BLE001
        # `run_ingest` already lands its own failures. This catches anything
        # that escapes it, so a run never sits in 'queued' forever with no
        # explanation on the page.
        logger.exception("run %s crashed outside the pipeline", run_id)
        store.set_run_state(run_id, "failed", error=f"{type(exc).__name__}: {exc}")
