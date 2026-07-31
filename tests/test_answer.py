"""The answer pipeline: composition, citation discipline, and what happens when
the model is wrong.

The single most important property in this file is that **every citation a
composer emits resolves**. `quality.check_structure` enforces that for the
model's prose; nothing enforces it for the deterministic path except this test,
and the deterministic path is what runs whenever the model is unavailable or
rejected — which is to say, exactly when nobody is watching.
"""
from datetime import datetime, timezone

import pytest

from packages.agents import client as agents
from packages.graph.closure import Mastery
from packages.inference import answer as answer_mod
from packages.inference import asof, hops, identity, quality
from packages.inference.answer import Grounding
from packages.inference.evidence import Proof, score_proof
from packages.inference.intent import Intent
from packages.retrieval.engine import Retrieval
from packages.retrieval.rewrite import RewrittenQuery

NOW = datetime(2026, 7, 31, 12, 0, tzinfo=timezone.utc)


def a_proof(key="evidence:gh:a:0", *, tier="a", hops_=0, claim="Implemented Raft leader election"):
    p = Proof(
        evidence_key=key, claim=claim, kind="project", tier=tier, confidence=0.9,
        via_hops=hops_, strength=0.9, depth_w=0.9, at=None,
        artifact_key="artifact:gh:a", artifact_title="raft-kv",
        source_kind="github", external_url="https://example.com/raft-kv",
    )
    p.score = score_proof(p)
    return p


def a_credit(key="skill:raft", label="Raft", *, cluster="distributed", m=0.9, hop=0, proven=True):
    return hops.Credit(skill_key=key, label=label, domain="software",
                       cluster=cluster, mastery=m, hops=hop, proven=proven)


def a_grounding(intent, **kw):
    rewritten = RewrittenQuery(
        original=kw.get("question", "q"),
        canonical=kw.get("question", "q"),
        intent=intent,
        skill_hints=[kw["subject_key"]] if kw.get("subject_key") else [],
    )
    rewritten.as_of = kw.get("as_of")
    retrieval = Retrieval(question=kw.get("question", "q"), rewrite=rewritten)

    g = Grounding(
        tenant_id="t1",
        question=kw.get("question", "q"),
        intent=intent,
        retrieval=retrieval,
        adjudication=kw.get("adjudication", hops.Adjudication()),
        subject_key=kw.get("subject_key", ""),
        subject_label=kw.get("subject_label", ""),
        proofs=kw.get("proofs", []),
        proofs_by_skill=kw.get("proofs_by_skill", {}),
        shape=kw.get("shape"),
        diff=kw.get("diff"),
        evidence_rows=kw.get("evidence_rows", []),
    )
    return g


def full_grounding(intent, **kw):
    """A grounding with something of everything, for the citation sweep."""
    adjudication = hops.Adjudication(
        credited=[a_credit(), a_credit("skill:consensus", "Consensus", m=0.63, hop=1),
                  a_credit("skill:said", "Self reported", m=0.5, proven=False)],
        refused=[hops.Refusal("skill:far", "Byzantine FT", 0.4, 3, "hops",
                              "Byzantine FT sits 3 inferential steps away.")],
    )
    proofs = [a_proof(), a_proof("evidence:gh:a:1", tier="d", claim="I know Raft well")]
    shape = identity.shape_of(adjudication, evidence_rows=[])
    then = asof.Snapshot(at=datetime(2026, 3, 31, tzinfo=timezone.utc), label="March 2026",
                         skills=[Mastery("skill:raft", "Raft", "software", "distributed", 0.8, 0)],
                         evidence_total=3, tier_counts={"a": 2, "d": 1}, artifact_total=2)
    now_snap = asof.Snapshot(at=NOW, label="now",
                             skills=[Mastery("skill:raft", "Raft", "software", "distributed", 0.9, 0),
                                     Mastery("skill:consensus", "Consensus", "software", "distributed", 0.63, 1)],
                             evidence_total=6, tier_counts={"a": 4, "d": 2}, artifact_total=4)
    diff = asof.Diff(then=then, now=now_snap,
                     gained=[now_snap.skills[1]], lost=[], strengthened=[])

    return a_grounding(
        intent,
        subject_key=kw.get("subject_key", "skill:raft"),
        subject_label="Raft",
        adjudication=adjudication,
        proofs=proofs,
        # `ground()` populates this for every credited skill, inferred ones
        # included — the fixture has to as well or the "because" clause that
        # names what an inference came from is never exercised.
        proofs_by_skill={
            "skill:raft": proofs,
            "skill:consensus": [a_proof(hops_=1)],
            "skill:said": [a_proof("evidence:gh:a:1", tier="d")],
        },
        shape=shape,
        diff=diff,
        evidence_rows=[{"evidence_key": "evidence:gh:a:0", "tier": "a"}],
    )


# --- the property that matters ------------------------------------------------


@pytest.mark.parametrize("intent", list(Intent))
def test_every_composer_cites_only_keys_that_resolve(intent):
    """The deterministic path has no gate in front of it. This is the gate."""
    g = full_grounding(intent)
    text = answer_mod.compose(g)
    allowed = g.allowed_keys()
    cited = quality.citations_in(text)
    assert cited, f"{intent.value} composed an answer citing nothing"
    assert not set(cited) - allowed, (
        f"{intent.value} cited keys nothing retrieved: {set(cited) - allowed}"
    )


@pytest.mark.parametrize("intent", list(Intent))
def test_every_composer_survives_an_empty_profile(intent):
    g = a_grounding(intent)
    text = answer_mod.compose(g)
    assert text.strip()
    assert not set(quality.citations_in(text)) - g.allowed_keys()


@pytest.mark.parametrize("intent", list(Intent))
def test_every_composer_passes_its_own_quality_gate(intent):
    g = full_grounding(intent)
    text = answer_mod.compose(g)
    issues = quality.check_structure(
        text,
        allowed_keys=g.allowed_keys(),
        refused_keys=g.refused_keys(),
        claimed_skills=[c.skill_key for c in g.adjudication.credited],
        citable_keys=g.citable_keys(),
    )
    assert issues == [], [i.to_dict() for i in issues]


# --- what the composers actually say ------------------------------------------


def test_no_evidence_is_a_no_and_says_it_is_not_a_judgement():
    g = a_grounding(Intent.EVIDENCE_FOR, subject_key="skill:k8s", subject_label="Kubernetes")
    text = answer_mod.compose_evidence_for(g)
    assert text.startswith("**No.**")
    assert "nothing you've connected" in text


def test_only_self_reported_evidence_is_not_a_yes():
    g = a_grounding(
        Intent.EVIDENCE_FOR, subject_key="skill:raft", subject_label="Raft",
        proofs=[a_proof(tier="d")],
    )
    text = answer_mod.compose_evidence_for(g)
    assert "**Yes**" not in text
    assert "your own word" in text


def test_checkable_evidence_is_a_yes():
    g = a_grounding(
        Intent.EVIDENCE_FOR, subject_key="skill:raft", subject_label="Raft",
        proofs=[a_proof(tier="a")],
    )
    assert answer_mod.compose_evidence_for(g).startswith("**Yes**")


def test_a_refusal_is_stated_rather_than_omitted():
    g = full_grounding(Intent.INFER_SKILLS)
    text = answer_mod.compose_infer_skills(g)
    assert "Not credited" in text
    assert "Byzantine FT" in text


def test_the_inferred_half_names_what_it_was_inferred_from():
    g = full_grounding(Intent.INFER_SKILLS)
    text = answer_mod.compose_infer_skills(g)
    assert "Worked out rather than stated" in text
    assert "because" in text


def test_ranking_is_strongest_first_and_says_why():
    strong, weak = a_proof(tier="a"), a_proof("evidence:gh:a:1", tier="d")
    g = a_grounding(
        Intent.RANK_EVIDENCE, subject_key="skill:raft", subject_label="Raft",
        proofs=sorted([weak, strong], key=lambda p: -p.score),
    )
    text = answer_mod.compose_rank_evidence(g)
    assert text.index("evidence:gh:a:0") < text.index("evidence:gh:a:1")
    assert "weakest" in text


def test_a_date_before_anything_existed_says_so_plainly():
    empty = asof.Snapshot(at=datetime(2020, 1, 1, tzinfo=timezone.utc), label="January 2020")
    now_snap = asof.Snapshot(at=NOW, label="now", evidence_total=4,
                             skills=[Mastery("skill:raft", "Raft", "", "", 0.8, 0)])
    g = a_grounding(Intent.TIME_TRAVEL,
                    diff=asof.Diff(then=empty, now=now_snap, gained=now_snap.skills))
    text = answer_mod.compose_time_travel(g)
    assert "nothing here yet" in text


# --- the tree chosen per intent -----------------------------------------------


def test_identity_draws_clusters():
    g = full_grounding(Intent.IDENTITY)
    payload = answer_mod.build_tree(g)
    assert payload["tree"]["left"]["kind"] == "cluster"


def test_a_subject_question_draws_that_skill_at_the_root():
    g = full_grounding(Intent.EVIDENCE_FOR)
    payload = answer_mod.build_tree(g)
    assert payload["tree"]["key"] == "skill:raft"
    assert payload["tree"]["left"]["kind"] == "evidence"


def test_time_travel_draws_then_and_since():
    g = full_grounding(Intent.TIME_TRAVEL)
    payload = answer_mod.build_tree(g)
    labels = []

    def walk(n):
        if not n:
            return
        labels.append(n["label"])
        walk(n["left"]); walk(n["right"])

    walk(payload["tree"])
    assert "what you had then" in labels
    assert "added since" in labels


def test_a_tree_is_produced_even_with_nothing_to_draw():
    payload = answer_mod.build_tree(a_grounding(Intent.GENERAL))
    assert payload["tree"]["id"] == "empty"


# --- the fact block -----------------------------------------------------------


def test_refused_skills_reach_the_model_marked_as_refused():
    block = full_grounding(Intent.INFER_SKILLS).as_prompt()
    assert "REFUSED" in block
    assert "Never state one as held" in block
    assert "skill:far" in block


def test_the_refusal_instruction_is_not_phrased_as_something_to_repeat():
    """It used to say "you must NOT credit these", and that came back verbatim
    in the answer as "Do not credit the following", addressed to the user."""
    from packages.inference.quality import _LEAKED_PHRASE

    block = full_grounding(Intent.INFER_SKILLS).as_prompt()
    assert _LEAKED_PHRASE.search(block) is None, _LEAKED_PHRASE.search(block).group(0)


def test_tier_d_evidence_is_labelled_in_the_fact_block():
    block = full_grounding(Intent.EVIDENCE_FOR).as_prompt()
    assert "tier D" in block
    assert "tier A" in block


def test_an_empty_profile_is_stated_rather_than_left_to_inference():
    block = a_grounding(Intent.INFER_SKILLS).as_prompt()
    assert "NOTHING IN THE PROFILE" in block


def test_a_dated_question_puts_the_past_first_and_demotes_the_present():
    """Observed live: today's sixteen skills reported as the March profile.

    Every line in the block was true. The order made them misreadable as one
    list, so the order is what this asserts.
    """
    block = full_grounding(Intent.TIME_TRAVEL).as_prompt()
    assert "THE ANSWER IS ABOUT MARCH 2026, NOT TODAY." in block
    assert "CREDITED TODAY — contrast only" in block
    assert block.index("AS OF March 2026") < block.index("CREDITED TODAY")


def test_an_undated_question_has_no_contrast_framing():
    block = full_grounding(Intent.INFER_SKILLS).as_prompt()
    assert "CREDITED — you may say they have these" in block
    assert "CREDITED TODAY" not in block
    assert "NOT TODAY" not in block


def test_a_date_before_the_profile_existed_says_nothing_at_all():
    empty = asof.Snapshot(at=datetime(2020, 1, 1, tzinfo=timezone.utc), label="January 2020")
    now_snap = asof.Snapshot(at=NOW, label="now", evidence_total=4)
    g = full_grounding(Intent.TIME_TRAVEL)
    g.diff = asof.Diff(then=empty, now=now_snap)
    block = g.as_prompt()
    assert "nothing at all" in block
    assert "No evidence, no credited skills" in block


def test_the_then_snapshots_skills_are_citable():
    """They are named in the block, so the citation gate has to admit them."""
    g = full_grounding(Intent.TIME_TRAVEL)
    assert "skill:raft" in g.allowed_keys()
    for m in g.diff.then.skills:
        assert m.skill_key in g.allowed_keys()


# --- the pipeline ---------------------------------------------------------------


def stub_pipeline(monkeypatch, grounding):
    monkeypatch.setattr(answer_mod, "retrieve", lambda *a, **k: grounding.retrieval)
    monkeypatch.setattr(answer_mod, "ground", lambda *a, **k: grounding)


def test_with_no_api_key_the_answer_is_composed_from_the_graph(monkeypatch):
    g = full_grounding(Intent.INFER_SKILLS)
    stub_pipeline(monkeypatch, g)
    monkeypatch.setattr(agents, "is_available", lambda: False)

    result = answer_mod.ask("t1", "what am I credited with?")
    assert result.model_used is False
    assert result.text == answer_mod.compose(g)
    assert result.tree["tree"]


def test_a_model_answer_that_fabricates_a_citation_is_thrown_away(monkeypatch):
    """Two attempts, both bad, and the prose does not reach the user."""
    g = full_grounding(Intent.INFER_SKILLS)
    stub_pipeline(monkeypatch, g)
    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(
        answer_mod, "_write",
        lambda grounding, corrections="": (
            "You built it [[evidence:invented:0:0]].", [], agents.Usage()
        ),
    )

    result = answer_mod.ask("t1", "what am I credited with?")
    assert "evidence:invented" not in result.text
    assert result.text == answer_mod.compose(g)
    assert result.model_used is False
    assert len(result.trace["attempts"]) == 2


def test_a_repaired_answer_is_kept(monkeypatch):
    g = full_grounding(Intent.INFER_SKILLS)
    stub_pipeline(monkeypatch, g)
    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(quality, "critique", lambda *a, **k: ([], agents.Usage(), False))

    calls = {"n": 0}

    def write(grounding, corrections=""):
        calls["n"] += 1
        if calls["n"] == 1:
            return "Nonsense [[evidence:invented:0:0]].", [], agents.Usage()
        return "You implemented Raft [[evidence:gh:a:0]].", ["skill:raft"], agents.Usage()

    monkeypatch.setattr(answer_mod, "_write", write)

    result = answer_mod.ask("t1", "what am I credited with?")
    assert result.model_used is True
    assert "Raft" in result.text
    assert result.quality.ok is True
    assert calls["n"] == 2


def test_a_model_outage_mid_pipeline_still_answers(monkeypatch):
    g = full_grounding(Intent.EVIDENCE_FOR)
    stub_pipeline(monkeypatch, g)
    monkeypatch.setattr(agents, "is_available", lambda: True)

    def boom(*a, **k):
        raise agents.ModelError("upstream is down")

    monkeypatch.setattr(answer_mod, "_write", boom)
    result = answer_mod.ask("t1", "do I have evidence for raft?")
    assert result.text.strip()
    assert result.model_used is False


def test_a_refused_subject_is_reported_as_a_refusal(monkeypatch):
    adjudication = hops.Adjudication(
        refused=[hops.Refusal("skill:far", "Byzantine FT", 0.4, 3, "hops", "too far")]
    )
    g = a_grounding(Intent.EVIDENCE_FOR, subject_key="skill:far",
                    subject_label="Byzantine FT", adjudication=adjudication,
                    evidence_rows=[{"evidence_key": "evidence:gh:a:0", "tier": "a"}])
    stub_pipeline(monkeypatch, g)
    monkeypatch.setattr(agents, "is_available", lambda: False)

    assert answer_mod.ask("t1", "do I have evidence for byzantine ft?").verdict == "refused"


def test_stage_callbacks_cannot_break_an_answer(monkeypatch):
    g = full_grounding(Intent.INFER_SKILLS)
    stub_pipeline(monkeypatch, g)
    monkeypatch.setattr(agents, "is_available", lambda: False)

    def hostile(name, detail):
        raise RuntimeError("the UI blew up")

    assert answer_mod.ask("t1", "q", on_stage=hostile).text.strip()
