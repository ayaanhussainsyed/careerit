"""The retrieval pipeline, end to end.

    question
       │
       ├─ rewrite ──────► canonical form, 2-4 index queries, skill keys, as-of
       │
       ├─ hybrid search ─► vector ∥ full-text ∥ trigram, per query
       │
       ├─ fuse ──────────► RRF within a query, then across queries
       │
       └─ rerank ────────► candidates read against the question, blended

What comes out is a ranked list and a trace of how each row got there. The trace
is load-bearing: `packages.inference.quality` refuses to let the answer cite
anything that is not in it, so "the model saw this row" and "the answer may use
this row" are the same statement rather than two hopeful ones.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime

from packages.agents import client as agents
from packages.retrieval import rerank as rerank_mod
from packages.retrieval import rewrite as rewrite_mod
from packages.retrieval.search import DEFAULT_KINDS, Hit, hybrid_search

# What reaches the answer stage. Enough that a "rank my strongest evidence"
# question has something to rank; few enough that the synthesis prompt stays
# small and every row in it can be checked.
DEFAULT_LIMIT = 12

# Fusion is read wider than it is returned — see `search.CHANNEL_POOL` for why
# a narrow pool disables the point of fusing.
FUSE_LIMIT = 30


@dataclass
class Retrieval:
    """Everything one question pulled out of the graph, and how."""

    question: str
    rewrite: rewrite_mod.RewrittenQuery
    hits: list[Hit] = field(default_factory=list)
    trace: dict = field(default_factory=dict)
    usage: agents.Usage = field(default_factory=agents.Usage)

    @property
    def as_of(self) -> datetime | None:
        return self.rewrite.as_of.at if self.rewrite.as_of else None

    def of_kind(self, *kinds: str) -> list[Hit]:
        return [h for h in self.hits if h.kind in kinds]

    @property
    def evidence(self) -> list[Hit]:
        return self.of_kind("evidence")

    @property
    def citable(self) -> list[Hit]:
        """Evidence a stranger could check. The only rows that may prove anything."""
        return [h for h in self.evidence if h.is_citable]

    def keys(self) -> set[str]:
        """Every key the answer is permitted to cite."""
        return {h.key for h in self.hits}

    def by_key(self, key: str) -> Hit | None:
        return next((h for h in self.hits if h.key == key), None)


def retrieve(
    tenant_id: str,
    question: str,
    *,
    history: list[dict] | None = None,
    limit: int = DEFAULT_LIMIT,
    kinds: tuple[str, ...] = DEFAULT_KINDS,
    now: datetime | None = None,
    on_stage=None,
) -> Retrieval:
    """Rewrite, search, fuse, rerank. One call, one trace.

    `on_stage(name, detail)` is invoked between stages so the UI can show the
    pipeline working rather than a spinner. It is optional and never affects the
    result — a callback that raises would be a UI bug taking down an answer, so
    it is called defensively.
    """
    started = time.monotonic()

    def stage(name: str, detail: dict | None = None) -> None:
        if on_stage is None:
            return
        try:
            on_stage(name, detail or {})
        except Exception:  # noqa: BLE001 - a progress callback cannot fail an answer
            pass

    stage("rewrite", {"question": question})
    rewritten = rewrite_mod.rewrite(question, history=history, now=now)
    stage("rewritten", rewritten.to_trace())

    as_of = rewritten.as_of.at if rewritten.as_of else None
    hits, search_trace = hybrid_search(
        tenant_id, rewritten.queries, kinds=kinds, as_of=as_of, limit=FUSE_LIMIT
    )
    stage("searched", search_trace)

    ranked, report = rerank_mod.rerank(
        rewritten.canonical, hits, limit=limit,
        # The reranker is told whether its ordering is the answer or is
        # scaffolding. `ranks_hits`, not `reads_hits`: plenty of intents read
        # these rows and almost none are decided by their order, because the
        # evidence a person is shown comes from `evidence.strongest_for` rather
        # than from search. See `Intent.ranks_hits` for the measurement.
        reads_hits=rewritten.intent.ranks_hits,
    )
    stage("reranked", {**report.to_trace(), "top": [h.key for h in ranked[:5]]})

    trace = {
        "rewrite": rewritten.to_trace(),
        "search": search_trace,
        "rerank": report.to_trace(),
        "hits": [h.to_trace() for h in ranked],
        "ms": int((time.monotonic() - started) * 1000),
    }
    return Retrieval(
        question=question,
        rewrite=rewritten,
        hits=ranked,
        trace=trace,
        usage=rewritten.usage + report.usage,
    )
