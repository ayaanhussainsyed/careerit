"""The guards that keep a slow provider from becoming a five-minute answer.

Every one of these was written after a measurement, and each names it. The
deployment behind this app runs Kimi-K2.6 at between 11 and 91 completion tokens
a second — an eight-fold swing on identical work — so the pipeline cannot be
tuned by making calls cheaper. It has to make fewer of them, and it has to stop
waiting when waiting stops paying.

What is NOT here on purpose: nothing asserts a wall-clock duration. A timing
assertion on a shared endpoint is a test that fails on somebody else's bad
afternoon. These assert the decisions instead — which calls are made, and when
they are abandoned.
"""
import pytest

from packages.agents import client as agents
from packages.inference import quality
from packages.inference.intent import RANKS_HITS, WHOLE_PROFILE, Intent
from packages.retrieval import rerank as rerank_mod
from packages.retrieval import rewrite as rewrite_mod


def no_model_calls(monkeypatch):
    """Make any model call a loud failure rather than a slow success."""
    def boom(*a, **k):
        raise AssertionError("a model was called on a path that must not call one")

    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(agents, "complete_json", boom)


# --- which stages run at all --------------------------------------------------


@pytest.mark.parametrize("intent", sorted(WHOLE_PROFILE, key=lambda i: i.value))
def test_a_whole_profile_answer_does_not_pay_for_a_rewrite(monkeypatch, intent):
    """These answers are assembled by `hops.adjudicate`, `identity.shape_of` and
    `asof.compare`. The queries the rewriter improves reach the reader only as
    `ALSO RETRIEVED` context — 45 seconds for the ordering of a footnote."""
    assert intent.reads_hits is False


@pytest.mark.parametrize("question", [
    "what skills am I credited with",
    "what kind of engineer am I",
    "what did my profile look like in March",
])
def test_those_questions_skip_the_rewrite_model(monkeypatch, question):
    no_model_calls(monkeypatch)
    out = rewrite_mod.rewrite(question)
    assert out.model_used is False
    # …and still produce usable queries. The deterministic path is the floor,
    # not an empty result.
    assert out.queries


@pytest.mark.parametrize("question", [
    "do I have evidence for Kubernetes",
    "what is my strongest evidence for Python, ranked",
])
def test_a_question_that_reads_its_hits_still_gets_a_rewrite(monkeypatch, question):
    """The saving must not come out of the questions retrieval actually decides."""
    called = []
    monkeypatch.setattr(agents, "is_available", lambda: True)

    def record(*a, **k):
        called.append(True)
        raise agents.ModelError("stop here — we only needed to know it was tried")

    monkeypatch.setattr(agents, "complete_json", record)
    rewrite_mod.rewrite(question)
    assert called, "retrieval-led questions must still be rewritten"


def test_only_ranking_questions_pay_for_a_reranker():
    """Wider than the rewrite skip, and deliberately. Every intent reads these
    rows; almost none is decided by their order, because the evidence shown to a
    person comes from `evidence.strongest_for` and never from search."""
    assert RANKS_HITS == {Intent.RANK_EVIDENCE, Intent.EVIDENCE_FOR}
    for intent in Intent:
        if intent not in RANKS_HITS:
            assert intent.ranks_hits is False


def test_the_reranker_still_scores_everything_when_the_model_is_skipped(monkeypatch):
    """Skipping the model must not mean skipping the ranking."""
    no_model_calls(monkeypatch)
    hits = []
    for i in range(6):
        h = rerank_mod.Hit(
            node_id=str(i), kind="evidence", key=f"evidence:{i}",
            props={"claim": "raft leader election"}, tier="a",
            confidence=1.0, valid_from=None, queries=["q"],
        )
        h.ranks = {"vector": i + 1}
        h.scores = {"vector": 1.0}
        h.fused = 1.0 / (i + 1)
        hits.append(h)

    ranked, report = rerank_mod.rerank("raft", hits, reads_hits=False)
    assert report.model_used is False
    assert report.skipped
    assert all(h.rerank is not None and h.score > 0 for h in ranked)


# --- when the pipeline stops waiting ------------------------------------------


def test_the_critic_can_be_dropped_without_dropping_the_hard_gates():
    """The budget trades the second opinion, never the blocking checks.

    `unknown_citation` is the signature of a fabricated reference and the single
    most important check in the file. It is deterministic, it costs
    microseconds, and it must still fire with the critic switched off.
    """
    report = quality.review(
        "what am I credited with?",
        "You are credited with [[skill:invented-from-nowhere]].",
        "FACTS: nothing",
        allowed_keys={"skill:real"},
        refused_keys=set(),
        claimed_skills=[],
        citable_keys=set(),
        had_grounding=True,
        use_critic=False,
    )
    assert report.critic_skipped is True
    assert not report.ok
    assert [i.code for i in report.blocking] == ["unknown_citation"]


def test_a_dropped_critic_is_recorded_rather_than_hidden(monkeypatch):
    """An answer nobody second-guessed has to be distinguishable from one that
    passed. `model_used` cannot carry that — it is also False for "no API key"
    and "the critic errored"."""
    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(agents, "complete_json",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("critic must not run")))

    report = quality.review(
        "q", "You built [[skill:real]] things.", "FACTS",
        allowed_keys={"skill:real"}, refused_keys=set(), claimed_skills=[],
        citable_keys={"skill:real"}, had_grounding=True, use_critic=False,
    )
    assert report.ok
    assert report.critic_skipped is True
    assert report.to_dict()["critic_skipped"] is True


def test_the_budget_is_configurable(monkeypatch):
    """The right number depends on the deployment, and this one is unusually
    slow. Re-imported rather than monkeypatched so the env read is the thing
    under test."""
    import importlib

    monkeypatch.setenv("INFERENCE_BUDGET_S", "12")
    from packages.inference import answer as answer_mod

    importlib.reload(answer_mod)
    try:
        assert answer_mod.BUDGET_SECONDS == 12.0
    finally:
        monkeypatch.delenv("INFERENCE_BUDGET_S", raising=False)
        importlib.reload(answer_mod)


# --- the effort control -------------------------------------------------------


def test_every_interactive_stage_declares_a_thinking_budget():
    """The stage that writes about a person is allowed to think. The ones that
    map onto a menu or score against a rubric are not — that was 5,053 tokens
    and 55 seconds on a four-word question."""
    for stage in (agents.Stage.ROUTE, agents.Stage.REWRITE, agents.Stage.RERANK):
        assert agents.POLICY[stage].effort == "low", stage
    assert agents.POLICY[agents.Stage.INFER].effort == "medium"


def test_an_effort_override_is_honoured(monkeypatch):
    monkeypatch.setenv("EFFORT_REWRITE", "high")
    assert agents.effort_for(agents.Stage.REWRITE) == "high"


def test_a_nonsense_effort_override_disables_it_rather_than_being_sent(monkeypatch):
    """The escape hatch for "this stage got worse when I turned it down",
    without editing the table — and a typo must not reach the provider."""
    monkeypatch.setenv("EFFORT_REWRITE", "")
    assert agents.effort_for(agents.Stage.REWRITE) is None
    monkeypatch.setenv("EFFORT_REWRITE", "banana")
    assert agents.effort_for(agents.Stage.REWRITE) is None
