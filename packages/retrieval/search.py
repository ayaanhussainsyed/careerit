"""Hybrid search over the graph: vector, full-text, trigram — fused by rank.

Three channels, because each fails in a way the other two do not:

  vector    Finds paraphrase. Loses exact identifiers: at 1024 dimensions
            "Raft" and "draft" are neighbours, and so are "Redis" and "Redux".
            A person asking about a named thing is asking about *that* thing.
  full-text Finds exact terms and survives inflection ("replicating" matches
            "replication"). Loses everything the person did not literally say.
  trigram   Finds what the other two drop on a typo or an unstemmed variant
            ("kuberentes", "postgre"). Noisy, and weighted accordingly.

Fusion is **Reciprocal Rank Fusion over ranks, not scores**. Cosine similarity
lives in [0, 1] and clusters around 0.3–0.6; `ts_rank_cd` is unbounded and
depends on document length; `similarity` is a different [0, 1] again. Min-max
normalising those into a shared scale invents a correspondence between them that
does not exist — a 0.9 cosine and a 0.9 trigram score are not the same claim.
Rank is the only thing the three channels genuinely agree on the meaning of.

    RRF(d) = Σ_channels  w_c / (k + rank_c(d))

`k = 60` is the constant from the original Cormack et al. result and is left
alone deliberately; it damps the top of each list so a single channel's
confident first place cannot carry a document the other two never saw.

Scale note: this runs across a *person's own* subgraph plus the shared ontology
— hundreds of rows, not millions. The HNSW index cannot be used under the
tenant predicate and does not need to be; the trigram channel scans and does not
need not to. Everything here is written for correctness and explainability at
profile scale, and the comment is here so that a future reader knows the choice
was made rather than missed.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime

from packages.graph.db import SYSTEM_TENANT, connect
from packages.graph.embeddings import embed_one, to_pgvector

logger = logging.getLogger(__name__)

# The RRF damping constant. See the module docstring.
RRF_K = 60

# Per-channel weight. Vector and full-text are peers. Trigram is a safety net
# for the cases those two miss, and it fires on partial word overlap often
# enough that giving it equal say would let near-miss substrings outvote real
# semantic matches.
CHANNEL_WEIGHT = {"vector": 1.0, "fts": 1.0, "trgm": 0.55}

# How far down each channel is read before fusion. Wider than the final result
# because a document ranked 30th in two channels and unseen in the third should
# still be able to beat one ranked 3rd in a single channel — that is the entire
# point of fusing, and a shallow pool quietly disables it.
CHANNEL_POOL = 40

# Below this a trigram "match" is two words sharing a suffix.
TRGM_FLOOR = 0.16

# Every kind worth retrieving. `skill_cluster` is in the set because "what kind
# of engineer am I" is answered from clusters, and leaving it out made that
# question retrieve its own answer's building blocks and not the answer.
DEFAULT_KINDS = ("evidence", "artifact", "skill", "skill_cluster")


@dataclass
class Hit:
    """One retrieved node, with a record of how it was found."""

    node_id: str
    kind: str
    key: str
    props: dict
    tier: str | None
    confidence: float
    valid_from: datetime | None
    tenant_id: str = ""

    # rank per channel, 1-based; None means that channel did not return it
    ranks: dict[str, int] = field(default_factory=dict)
    scores: dict[str, float] = field(default_factory=dict)
    # which rewritten queries surfaced it — a hit found by three different
    # phrasings of the question is a different kind of hit from one found by one
    queries: list[str] = field(default_factory=list)

    fused: float = 0.0
    rerank: float | None = None
    rerank_reason: str = ""
    score: float = 0.0

    @property
    def text(self) -> str:
        p = self.props or {}
        return (
            p.get("claim")
            or p.get("label")
            or p.get("title")
            or p.get("text")
            or self.key
        )

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(sorted(self.ranks))

    @property
    def is_citable(self) -> bool:
        """Tier D is somebody typing. It may be retrieved; it may not be proof."""
        return self.kind == "evidence" and self.tier in ("a", "b", "c")

    def to_trace(self) -> dict:
        return {
            "key": self.key,
            "kind": self.kind,
            "tier": self.tier,
            "text": self.text[:160],
            "channels": list(self.channels),
            "ranks": dict(self.ranks),
            "fused": round(self.fused, 5),
            "rerank": None if self.rerank is None else round(self.rerank, 3),
            "score": round(self.score, 5),
            "queries": list(self.queries),
        }


# --- SQL ----------------------------------------------------------------------

# The live/as-of switch is one predicate rather than two queries. `valid_to is
# null` alone is the hot path and has a partial index; the as-of arm reads the
# history and has its own (0007). Keeping them in one statement is what stops
# the two definitions of "current" from drifting apart.
_BASE = """
base as (
    select n.id, n.tenant_id, n.kind, n.key, n.props, n.tier, n.confidence,
           n.valid_from, n.embedding
    from node n
    where n.tenant_id = any(%(tenants)s)
      and n.kind::text = any(%(kinds)s)
      and (
            (%(as_of)s::timestamptz is null and n.valid_to is null)
         or (%(as_of)s::timestamptz is not null
             and n.valid_from <= %(as_of)s::timestamptz
             and (n.valid_to is null or n.valid_to > %(as_of)s::timestamptz))
      )
)
"""

_VEC = """
vec as (
    select b.id,
           (1 - (b.embedding <=> %(qvec)s::halfvec))::float8 as sc,
           row_number() over (order by b.embedding <=> %(qvec)s::halfvec) as rnk
    from base b
    where b.embedding is not null
    order by b.embedding <=> %(qvec)s::halfvec
    limit %(pool)s
)
"""

# `websearch_to_tsquery` rather than `plainto_tsquery`: it understands quoted
# phrases and `-exclusion`, which is how people actually type into a box that
# looks like a search box, and it never raises on malformed input.
_FTS = """
fts as (
    select b.id, s.sc, row_number() over (order by s.sc desc) as rnk
    from base b,
         websearch_to_tsquery('english', %(q)s) as q(tsq),
         lateral (
            select ts_rank_cd(
                to_tsvector('english', node_searchable(b.props)), q.tsq
            )::float8 as sc
         ) s
    where to_tsvector('english', node_searchable(b.props)) @@ q.tsq
    order by s.sc desc
    limit %(pool)s
)
"""

# `word_similarity(query, text)` as well as plain `similarity`, and the greater
# of the two. Plain similarity compares whole strings, so a five-word question
# against a two-word skill label scores near zero however exact the overlap;
# word_similarity finds the best-matching extent inside the longer side, which
# is the actual question being asked of this channel.
_TRGM = """
trg as (
    select b.id, s.sc, row_number() over (order by s.sc desc) as rnk
    from base b,
         lateral (
            select greatest(
                similarity(node_searchable(b.props), %(q)s),
                word_similarity(%(q)s, node_searchable(b.props))
            )::float8 as sc
         ) s
    where s.sc > %(floor)s
    order by s.sc desc
    limit %(pool)s
)
"""

_TAIL = """
select b.id::text        as node_id,
       b.tenant_id::text as tenant_id,
       b.kind::text      as kind,
       b.key             as key,
       b.props           as props,
       b.tier::text      as tier,
       b.confidence::float8 as confidence,
       b.valid_from      as valid_from,
       {vec_cols}
       f.rnk as fts_rank, f.sc as fts_score,
       g.rnk as trgm_rank, g.sc as trgm_score
from ids i
join base b on b.id = i.id
{vec_join}
left join fts f on f.id = i.id
left join trg g on g.id = i.id
"""


def _build_sql(*, with_vector: bool) -> str:
    arms = [_BASE, _FTS, _TRGM]
    unions = ["select id from fts", "select id from trg"]
    if with_vector:
        arms.insert(1, _VEC)
        unions.insert(0, "select id from vec")

    ids = "ids as (\n    " + "\n    union\n    ".join(unions) + "\n)"
    tail = _TAIL.format(
        vec_cols="v.rnk as vec_rank, v.sc as vec_score," if with_vector else "",
        vec_join="left join vec v on v.id = i.id" if with_vector else "",
    )
    return "with " + ",".join([*arms, ids]) + tail


def search_one(
    tenant_id: str,
    query: str,
    *,
    kinds: tuple[str, ...] = DEFAULT_KINDS,
    as_of: datetime | None = None,
    qvec: list[float] | None = None,
    pool: int = CHANNEL_POOL,
) -> list[Hit]:
    """Run all three channels for one query string. Unfused; ranks only."""
    query = (query or "").strip()
    if not query:
        return []

    params = {
        "tenants": [tenant_id, SYSTEM_TENANT],
        "kinds": list(kinds),
        "as_of": as_of,
        "q": query,
        "pool": pool,
        "floor": TRGM_FLOOR,
        "qvec": to_pgvector(qvec) if qvec else None,
    }
    sql = _build_sql(with_vector=bool(qvec))

    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    hits: list[Hit] = []
    for r in rows:
        hit = Hit(
            node_id=r["node_id"],
            tenant_id=r["tenant_id"],
            kind=r["kind"],
            key=r["key"],
            props=r["props"] or {},
            tier=r["tier"],
            confidence=float(r["confidence"] or 1.0),
            valid_from=r["valid_from"],
            queries=[query],
        )
        for channel, rank_col, score_col in (
            ("vector", "vec_rank", "vec_score"),
            ("fts", "fts_rank", "fts_score"),
            ("trgm", "trgm_rank", "trgm_score"),
        ):
            rank = r.get(rank_col)
            if rank is not None:
                hit.ranks[channel] = int(rank)
                hit.scores[channel] = float(r.get(score_col) or 0.0)
        hits.append(hit)
    return hits


# --- fusion -------------------------------------------------------------------


def rrf(hits: list[Hit], *, weight: float = 1.0) -> dict[str, float]:
    """Reciprocal-rank contribution of one result list, keyed by node id."""
    out: dict[str, float] = {}
    for hit in hits:
        total = 0.0
        for channel, rank in hit.ranks.items():
            total += CHANNEL_WEIGHT.get(channel, 1.0) / (RRF_K + rank)
        out[hit.node_id] = total * weight
    return out


# Each successive rewritten query is a wider paraphrase of the one before, so
# its vote counts for slightly less. Without this, four expansions of the same
# question outvote the question itself.
QUERY_DECAY = 0.85


def fuse(per_query: list[tuple[str, list[Hit]]], *, limit: int = 24) -> list[Hit]:
    """Fuse the channel results of several queries into one ranked list.

    Two levels of RRF: within a query across its three channels, then across
    queries. A node found by two phrasings in two different channels each is the
    strongest signal this stage can produce, and it is the one that ends up on
    top — which is the behaviour the whole rewrite step exists to create.
    """
    merged: dict[str, Hit] = {}
    totals: dict[str, float] = {}

    for index, (query, hits) in enumerate(per_query):
        weight = QUERY_DECAY**index
        contribution = rrf(hits, weight=weight)
        for hit in hits:
            existing = merged.get(hit.node_id)
            if existing is None:
                merged[hit.node_id] = hit
            else:
                # Keep the best rank seen in each channel, and remember every
                # query that found it.
                for channel, rank in hit.ranks.items():
                    if rank < existing.ranks.get(channel, 10**6):
                        existing.ranks[channel] = rank
                        existing.scores[channel] = hit.scores.get(channel, 0.0)
                for q in hit.queries:
                    if q not in existing.queries:
                        existing.queries.append(q)
            totals[hit.node_id] = totals.get(hit.node_id, 0.0) + contribution[hit.node_id]

    for node_id, total in totals.items():
        merged[node_id].fused = total
        merged[node_id].score = total

    ranked = sorted(
        merged.values(),
        # Ties broken by breadth of agreement, then by tier: when two rows fuse
        # to the same number, the one more channels found is the better bet, and
        # after that the one a stranger could check.
        key=lambda h: (-h.fused, -len(h.ranks), _tier_rank(h.tier), h.key),
    )
    return ranked[:limit]


_TIER_ORDER = {"a": 0, "b": 1, "c": 2, "d": 3, None: 4}


def _tier_rank(tier: str | None) -> int:
    return _TIER_ORDER.get(tier, 4)


# --- the entry point ----------------------------------------------------------


def hybrid_search(
    tenant_id: str,
    queries: list[str],
    *,
    kinds: tuple[str, ...] = DEFAULT_KINDS,
    as_of: datetime | None = None,
    limit: int = 24,
) -> tuple[list[Hit], dict]:
    """Every query, every channel, fused. Returns `(hits, trace)`.

    The trace is not debug output. An answer that cites evidence has to be able
    to say *how it found it*, and "the vector channel ranked it 3rd for the
    rewritten query 'consensus algorithm implementation'" is the difference
    between a citation and an assertion.
    """
    started = time.monotonic()
    queries = [q for q in queries if (q or "").strip()][:6]
    if not queries:
        return [], {"queries": [], "embedded": False, "channels": {}, "ms": 0}

    # One embedding call for all the queries — batching is free here and the
    # per-request latency of N sequential calls is not.
    vectors: list[list[float] | None] = [None] * len(queries)
    embedded = False
    try:
        from packages.graph.embeddings import (
            INTERACTIVE_RETRIES, INTERACTIVE_TIMEOUT, embed,
        )

        # Short budget on purpose. This is the one model call standing between
        # a person pressing enter and seeing anything, and the failure path is
        # good: retrieval keeps its two lexical channels and the answer is
        # ranked slightly worse. Waiting minutes for a better ranking is the
        # wrong trade in a chat.
        result = embed(
            queries, timeout=INTERACTIVE_TIMEOUT, max_retries=INTERACTIVE_RETRIES
        )
        vectors = list(result.vectors)
        embedded = True
    except Exception as exc:  # noqa: BLE001 - see below
        # Deliberately broad. An embedding outage must degrade retrieval to its
        # lexical channels, not take down the page; every other model-touching
        # stage in this codebase holds the same contract. The failure is logged
        # and surfaces in the trace, so it is visible rather than silent.
        logger.warning("vector channel unavailable, lexical only: %s", exc)

    per_query: list[tuple[str, list[Hit]]] = []
    channel_counts: dict[str, int] = {"vector": 0, "fts": 0, "trgm": 0}
    for query, vec in zip(queries, vectors):
        hits = search_one(
            tenant_id, query, kinds=kinds, as_of=as_of, qvec=vec,
        )
        for hit in hits:
            for channel in hit.ranks:
                channel_counts[channel] = channel_counts.get(channel, 0) + 1
        per_query.append((query, hits))

    fused = fuse(per_query, limit=limit)
    trace = {
        "queries": queries,
        "embedded": embedded,
        "as_of": as_of.isoformat() if as_of else None,
        "kinds": list(kinds),
        "candidates": sum(len(h) for _, h in per_query),
        "unique": len({h.node_id for _, hs in per_query for h in hs}),
        "channels": channel_counts,
        "returned": len(fused),
        "ms": int((time.monotonic() - started) * 1000),
    }
    return fused, trace


def embed_query(query: str) -> list[float] | None:
    """One query vector, or None when embeddings are unavailable."""
    try:
        return embed_one(query)
    except Exception as exc:  # noqa: BLE001 - same contract as above
        logger.warning("query embedding failed: %s", exc)
        return None
