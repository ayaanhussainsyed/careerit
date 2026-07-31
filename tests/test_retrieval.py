"""Retrieval: rewriting, fusion, reranking — all of it without a database.

The SQL is exercised by the integration suite. What is tested here is the part
that decides *what the answer is allowed to be about*: which queries reach the
index, which of the returned rows win, and in what order. Those are pure
functions and they are where the behaviour lives.
"""
from datetime import datetime, timezone

import pytest

from packages.retrieval import rerank as rerank_mod
from packages.retrieval import rewrite as rewrite_mod
from packages.retrieval import search
from packages.retrieval.search import Hit

NOW = datetime(2026, 7, 31, 12, 0, tzinfo=timezone.utc)


def hit(node_id, key, *, ranks, kind="evidence", tier="a", text="", confidence=1.0):
    h = Hit(
        node_id=node_id, kind=kind, key=key,
        props={"claim": text or key}, tier=tier,
        confidence=confidence, valid_from=None, queries=["q"],
    )
    h.ranks = dict(ranks)
    h.scores = {c: 1.0 for c in ranks}
    return h


# --- rewriting ----------------------------------------------------------------


def test_aliases_reach_their_canonical_skill():
    """The reason the ontology carries aliases at all."""
    r = rewrite_mod.deterministic("do I have evidence for k8s?", now=NOW)
    assert "skill:kubernetes" in r.skill_hints
    assert any("Kubernetes" in q for q in r.queries)


def test_scaffolding_is_stripped_into_its_own_query():
    """"do I have any evidence for X" is four words of grammar and one of signal."""
    r = rewrite_mod.deterministic("do I have any evidence for kubernetes?", now=NOW)
    stripped = [q for q in r.queries if "kubernetes" in q.lower() and "do i" not in q.lower()]
    assert stripped, r.queries
    # The original survives too — stripping can only ever lose information.
    assert r.queries[0] == "do I have any evidence for kubernetes?"


def test_the_original_question_is_never_dropped():
    r = rewrite_mod.deterministic("what am I good at", now=NOW)
    assert r.queries[0] == "what am I good at"


def test_queries_are_deduplicated_case_and_punctuation_insensitively():
    r = rewrite_mod.RewrittenQuery(original="x", canonical="x", intent=rewrite_mod.Intent.GENERAL)
    assert rewrite_mod._dedupe(["Kubernetes", "kubernetes!", "  KUBERNETES  ", "raft"]) == [
        "Kubernetes", "raft",
    ]


def test_query_count_is_capped():
    r = rewrite_mod.deterministic(
        "do I have evidence for kubernetes, python, sql and docker?", now=NOW
    )
    assert len(r.queries) <= rewrite_mod.MAX_QUERIES


def test_longest_alias_wins():
    """"machine learning" must not be claimed by a shorter alias inside it."""
    matched = dict(rewrite_mod.match_skills("I did a lot of machine learning work"))
    assert any("machine-learning" in k or "ml" in k for k in matched), matched


def test_unknown_skill_keys_are_never_returned():
    known = rewrite_mod.known_skill_keys()
    r = rewrite_mod.deterministic("do I have evidence for kubernetes?", now=NOW)
    assert all(k in known for k in r.skill_hints)


# --- fusion -------------------------------------------------------------------


def test_agreement_across_channels_beats_a_single_confident_channel():
    """The entire argument for fusing rather than picking a channel."""
    agreed = hit("a", "evidence:a", ranks={"vector": 4, "fts": 4, "trgm": 4})
    confident = hit("b", "evidence:b", ranks={"vector": 1})
    ranked = search.fuse([("q", [agreed, confident])])
    assert ranked[0].key == "evidence:a"


def test_a_first_place_in_one_channel_still_beats_a_distant_pair():
    """Fusion must not become "count the channels"."""
    top = hit("a", "evidence:a", ranks={"vector": 1})
    far = hit("b", "evidence:b", ranks={"fts": 38, "trgm": 40})
    ranked = search.fuse([("q", [top, far])])
    assert ranked[0].key == "evidence:a"


def test_trigram_is_weighted_below_the_other_two():
    assert search.CHANNEL_WEIGHT["trgm"] < search.CHANNEL_WEIGHT["vector"]
    assert search.CHANNEL_WEIGHT["trgm"] < search.CHANNEL_WEIGHT["fts"]


def test_later_queries_count_for_less():
    """Four expansions of a question must not outvote the question."""
    first = hit("a", "evidence:a", ranks={"vector": 3})
    second = hit("b", "evidence:b", ranks={"vector": 3})
    ranked = search.fuse([("original", [first]), ("expansion", [second])])
    assert ranked[0].key == "evidence:a"
    assert ranked[0].fused > ranked[1].fused


def test_a_hit_found_by_two_queries_keeps_both_and_the_better_rank():
    a1 = hit("a", "evidence:a", ranks={"vector": 9})
    a1.queries = ["first"]
    a2 = hit("a", "evidence:a", ranks={"vector": 2, "fts": 5})
    a2.queries = ["second"]
    ranked = search.fuse([("first", [a1]), ("second", [a2])])
    assert len(ranked) == 1
    assert ranked[0].ranks["vector"] == 2
    assert set(ranked[0].queries) == {"first", "second"}


def test_ties_break_toward_breadth_then_provenance():
    wide = hit("a", "evidence:a", ranks={"vector": 5, "fts": 5}, tier="d")
    narrow = hit("b", "evidence:b", ranks={"vector": 5}, tier="a")
    ranked = search.fuse([("q", [wide, narrow])])
    assert ranked[0].key == "evidence:a"


# --- the SQL shape ------------------------------------------------------------


def test_lexical_channels_use_the_indexed_expression():
    """If this drifts from the migration, the GIN indexes stop being used."""
    sql = search._build_sql(with_vector=True)
    assert sql.count("node_searchable(b.props)") >= 3
    assert "websearch_to_tsquery" in sql
    assert "word_similarity" in sql


def test_the_vector_arm_disappears_without_a_query_vector():
    without = search._build_sql(with_vector=False)
    assert "vec as" not in without
    assert "halfvec" not in without
    # The lexical channels still run — that is the degraded mode, not a failure.
    assert "fts as" in without and "trg as" in without


def test_as_of_and_live_are_one_predicate():
    sql = search._build_sql(with_vector=True)
    assert "valid_to is null" in sql
    assert "%(as_of)s::timestamptz is null" in sql


# --- reranking ----------------------------------------------------------------


def test_overlap_dominates_the_deterministic_score():
    q = "do I have evidence for kubernetes cluster autoscaling"
    on_topic = hit("a", "evidence:a", ranks={"vector": 1}, tier="c",
                   text="Configured kubernetes cluster autoscaling for the staging estate")
    off_topic = hit("b", "evidence:b", ranks={"vector": 1}, tier="a",
                    text="Wrote the onboarding handbook for new starters")
    assert rerank_mod.deterministic_score(q, on_topic)[0] > \
           rerank_mod.deterministic_score(q, off_topic)[0]


def test_provenance_breaks_a_tie_between_equal_matches():
    q = "kubernetes"
    checkable = hit("a", "evidence:a", ranks={"vector": 1}, tier="a", text="kubernetes")
    self_said = hit("b", "evidence:b", ranks={"vector": 1}, tier="d", text="kubernetes")
    assert rerank_mod.deterministic_score(q, checkable)[0] > \
           rerank_mod.deterministic_score(q, self_said)[0]


def test_rerank_reorders_and_blends(monkeypatch):
    monkeypatch.setattr(rerank_mod.agents, "is_available", lambda: False)
    q = "kubernetes autoscaling"
    weak = hit("a", "evidence:a", ranks={"vector": 1}, text="wrote a blog post")
    strong = hit("b", "evidence:b", ranks={"vector": 8},
                 text="kubernetes autoscaling rollout")
    weak.fused, strong.fused = 0.9, 0.2

    ranked, report = rerank_mod.rerank(q, [weak, strong])
    assert ranked[0].key == "evidence:b", "relevance must beat findability"
    assert report.model_used is False
    # …but findability is not discarded outright.
    assert 0 < ranked[1].score < ranked[0].score


def test_a_hallucinated_candidate_index_is_ignored(monkeypatch):
    """A reranker naming candidate 97 of 4 must not raise or wrap around."""
    class FakeCompletion:
        data = {"ranked": [{"id": 97, "relevance": 1.0, "reason": "nope"},
                           {"id": 0, "relevance": 0.9, "reason": "yes"}]}
        usage = rerank_mod.agents.Usage()

    monkeypatch.setattr(rerank_mod.agents, "is_available", lambda: True)
    monkeypatch.setattr(rerank_mod.agents, "complete_json",
                        lambda *a, **k: FakeCompletion())
    # At least `RERANK_FLOOR` candidates, or the model never runs and there is
    # no hallucinated index to ignore.
    hits = [
        hit(chr(ord("a") + i), f"evidence:{chr(ord('a') + i)}",
            ranks={"vector": i + 1}, text="raft")
        for i in range(rerank_mod.RERANK_FLOOR)
    ]
    ranked, report = rerank_mod.rerank("raft", hits)
    assert report.model_used is True
    assert next(h for h in ranked if h.key == "evidence:a").rerank == pytest.approx(0.9)


def test_a_handful_of_candidates_does_not_pay_for_a_model(monkeypatch):
    """Reranking separates a crowd. With two rows there is no crowd — they are
    both going to be shown, and the model is being paid to sort a list it cannot
    shorten. Measured at 30s and 3,887 tokens before this floor existed."""
    def boom(*a, **k):
        raise AssertionError("the reranker called a model it did not need")

    monkeypatch.setattr(rerank_mod.agents, "is_available", lambda: True)
    monkeypatch.setattr(rerank_mod.agents, "complete_json", boom)

    hits = [hit("a", "evidence:a", ranks={"vector": 1}, text="raft election"),
            hit("b", "evidence:b", ranks={"vector": 2}, text="raft review")]
    ranked, report = rerank_mod.rerank("raft", hits)

    assert report.model_used is False
    assert "2 candidates" in report.skipped
    # Still ordered, and still scored — the deterministic path is the floor,
    # not a no-op.
    assert all(h.rerank is not None for h in ranked)
    assert all(h.score > 0 for h in ranked)


def test_a_reranker_outage_falls_back_rather_than_failing(monkeypatch):
    monkeypatch.setattr(rerank_mod.agents, "is_available", lambda: True)

    def boom(*a, **k):
        raise rerank_mod.agents.ModelError("upstream is down")

    monkeypatch.setattr(rerank_mod.agents, "complete_json", boom)
    ranked, report = rerank_mod.rerank("raft", [hit("a", "evidence:a", ranks={"vector": 1})])
    assert report.model_used is False
    assert ranked[0].rerank is not None


def test_candidates_past_the_window_cannot_outrank_scored_ones(monkeypatch):
    # Deterministic scorer on purpose: this is about the window boundary, not
    # about what a model thinks of the candidates.
    monkeypatch.setattr(rerank_mod.agents, "is_available", lambda: False)
    hits = [hit(str(i), f"evidence:{i}", ranks={"vector": i + 1}) for i in range(30)]
    for h in hits:
        h.fused = 1.0                       # every one maximally findable
    ranked, _ = rerank_mod.rerank("something", hits, limit=30, window=5)
    scored = ranked[:5]
    unscored = ranked[5:]
    assert min(h.score for h in scored) >= max(h.score for h in unscored)


# --- interactive budgets ------------------------------------------------------


def test_the_vector_channel_uses_a_short_embedding_budget(monkeypatch):
    """Embedding is the one model call between pressing enter and seeing
    anything. Ingestion's 90s × 4 budget on that path is minutes of nothing."""
    from packages.graph import embeddings

    seen = {}

    def fake_embed(texts, *, timeout=None, max_retries=None):
        seen.update(timeout=timeout, max_retries=max_retries)
        raise embeddings.EmbeddingError("no network")

    monkeypatch.setattr(embeddings, "embed", fake_embed)
    monkeypatch.setattr(search, "search_one", lambda *a, **k: [])

    hits, trace = search.hybrid_search("t1", ["raft"])
    assert seen["timeout"] == embeddings.INTERACTIVE_TIMEOUT
    assert seen["max_retries"] == embeddings.INTERACTIVE_RETRIES
    assert embeddings.INTERACTIVE_TIMEOUT < embeddings.TIMEOUT_SECONDS
    assert embeddings.INTERACTIVE_RETRIES < embeddings.MAX_RETRIES


def test_an_embedding_outage_degrades_to_the_lexical_channels(monkeypatch):
    """Losing the vector channel must narrow the ranking, not fail the answer."""
    from packages.graph import embeddings

    def boom(texts, **kw):
        raise embeddings.EmbeddingError("no network")

    monkeypatch.setattr(embeddings, "embed", boom)
    called = {}

    def fake_search_one(tenant, query, *, qvec=None, **kw):
        called["qvec"] = qvec
        return [hit("a", "evidence:a", ranks={"fts": 1})]

    monkeypatch.setattr(search, "search_one", fake_search_one)

    hits, trace = search.hybrid_search("t1", ["raft"])
    assert trace["embedded"] is False
    assert called["qvec"] is None
    assert [h.key for h in hits] == ["evidence:a"]
