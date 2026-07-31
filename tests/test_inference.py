"""Skill inference: what may be credited, what must be refused, and what is drawn.

The parts that decide whether an answer is honest are all pure functions, and
they are all tested here. What is deliberately NOT mocked away is the refusal
policy: `hops` is the module that keeps the closure from turning a guess about
a guess into a line on somebody's profile, and every one of its thresholds has
a test that fails if it moves.
"""
from datetime import datetime, timedelta, timezone

import pytest

from packages.graph.closure import Mastery
from packages.inference import answer as answer_mod
from packages.inference import hops, identity, quality, tree
from packages.inference import when as when_mod
from packages.inference.evidence import Proof, score_proof
from packages.inference.intent import Intent, classify, reconcile

NOW = datetime(2026, 7, 31, 12, 0, tzinfo=timezone.utc)


def mastery(key, label="L", *, m=0.8, hop=0, cluster="c", domain="software"):
    return Mastery(skill_key=key, label=label, domain=domain, cluster=cluster,
                   mastery=m, nearest_hop=hop)


def proof(key="evidence:gh:a:0", *, tier="a", hops_=0, depth=0.9, strength=0.9,
          conf=0.9, url="https://example.com", claim="Implemented Raft leader election"):
    p = Proof(
        evidence_key=key, claim=claim, kind="project", tier=tier, confidence=conf,
        via_hops=hops_, strength=strength, depth_w=depth, at=None,
        artifact_key="artifact:gh:a", artifact_title="raft-kv",
        source_kind="github", external_url=url,
    )
    p.score = score_proof(p)
    return p


# --- intent -------------------------------------------------------------------


@pytest.mark.parametrize("question,expected", [
    ("What skills am I credited with?", Intent.INFER_SKILLS),
    ("which skills did you work out rather than read?", Intent.INFER_SKILLS),
    ("do I have evidence for kubernetes?", Intent.EVIDENCE_FOR),
    ("am I any good at distributed systems?", Intent.EVIDENCE_FOR),
    ("what is my strongest evidence for python, ranked?", Intent.RANK_EVIDENCE),
    ("rank my best proof for sql", Intent.RANK_EVIDENCE),
    ("what kind of engineer am I?", Intent.IDENTITY),
    ("show me the graph for k8s", Intent.GRAPH),
    ("what did my profile look like in March?", Intent.TIME_TRAVEL),
    ("what did I look like six months ago", Intent.TIME_TRAVEL),
])
def test_the_seven_questions_route_to_the_seven_traversals(question, expected):
    assert classify(question) is expected


def test_whole_profile_phrasing_outranks_the_evidence_lookup_it_contains():
    """"what skills am I credited with" contains "am I credited"; the list wins."""
    assert classify("What skills am I credited with?") is Intent.INFER_SKILLS
    assert classify("am I credited with kubernetes?") is Intent.EVIDENCE_FOR


def test_a_confident_rule_is_not_overridden_by_the_model():
    assert reconcile(Intent.RANK_EVIDENCE, "identity") is Intent.RANK_EVIDENCE


def test_the_model_is_trusted_where_the_rules_abstained():
    assert reconcile(Intent.GENERAL, "identity") is Intent.IDENTITY
    assert reconcile(Intent.GENERAL, "nonsense") is Intent.GENERAL


# --- temporal -----------------------------------------------------------------


def test_a_bare_month_looks_backward():
    """In July, "March" is four months ago, not eight months ahead."""
    w = when_mod.parse("what did I look like in March", now=NOW)
    assert w.at.year == 2026 and w.at.month == 3
    assert w.at < NOW


def test_a_month_that_has_not_happened_resolves_to_last_year():
    w = when_mod.parse("back in November", now=NOW)
    assert (w.at.year, w.at.month) == (2025, 11)


def test_a_named_period_resolves_to_its_end():
    """Asking what a month looked like and being shown the 1st is a lost month."""
    w = when_mod.parse("in March 2026", now=NOW)
    assert w.at.day == 31 and w.at.hour == 23


def test_relative_offsets_parse_in_words_and_digits():
    a = when_mod.parse("six months ago", now=NOW)
    b = when_mod.parse("6 months ago", now=NOW)
    assert abs((a.at - b.at).total_seconds()) < 1


def test_a_future_date_is_refused_rather_than_answered():
    future = when_mod.When(NOW + timedelta(days=30), "next month", "next month")
    assert when_mod.clamp(future, now=NOW) is None


def test_an_impossible_date_is_not_guessed_at():
    assert when_mod.parse("2026-02-31", now=NOW) is None


def test_prose_with_no_date_produces_none():
    assert when_mod.parse("what am I good at", now=NOW) is None


# --- the refusal policy -------------------------------------------------------


def adjudicate_with(monkeypatch, *, all_skills, proven_keys):
    def fake(tenant, *, include_uncited=False, **kw):
        return all_skills if include_uncited else [
            m for m in all_skills if m.skill_key in proven_keys
        ]

    monkeypatch.setattr(hops, "skill_mastery", fake)
    return hops.adjudicate("tenant-1")


def test_one_inferential_hop_is_credited(monkeypatch):
    """The feature: implement Raft, get credited with consensus."""
    skills = [mastery("skill:raft", "Raft", m=0.9, hop=0),
              mastery("skill:consensus", "Consensus", m=0.63, hop=1)]
    a = adjudicate_with(monkeypatch, all_skills=skills,
                        proven_keys={"skill:raft", "skill:consensus"})
    assert {c.skill_key for c in a.credited} == {"skill:raft", "skill:consensus"}
    assert a.find("skill:consensus").is_inferred


def test_three_hops_is_refused_as_a_guess_about_a_guess(monkeypatch):
    skills = [mastery("skill:raft", "Raft", m=0.9, hop=0),
              mastery("skill:far", "Byzantine FT", m=0.4, hop=3)]
    a = adjudicate_with(monkeypatch, all_skills=skills,
                        proven_keys={"skill:raft", "skill:far"})
    refusal = a.refusal_for("skill:far")
    assert refusal is not None and refusal.ground == "hops"
    assert "inferential steps" in refusal.reason
    assert a.find("skill:far") is None


def test_a_chain_that_decays_too_far_is_refused_even_within_the_hop_limit(monkeypatch):
    skills = [mastery("skill:thin", "Thin", m=0.18, hop=2)]
    a = adjudicate_with(monkeypatch, all_skills=skills, proven_keys={"skill:thin"})
    assert a.refusal_for("skill:thin").ground == "weak"


def test_a_weakly_exercised_skill_that_was_named_outright_is_still_credited(monkeypatch):
    """There is no chain at hop 0, so "the chain is thin" cannot be the reason.

    A low score here means exposure rather than practice — a real, small fact
    about a person, and refusing to record it drops evidence that names them.
    """
    skills = [mastery("skill:dabbled", "Dabbled", m=0.14, hop=0)]
    a = adjudicate_with(monkeypatch, all_skills=skills, proven_keys={"skill:dabbled"})
    assert a.refusal_for("skill:dabbled") is None
    assert a.find("skill:dabbled") is not None


def test_the_ordinary_one_hop_inference_survives_the_floor(monkeypatch):
    """The headline feature. A floor that refuses this has eaten the product.

    0.21 is the measured shape of a one-hop inference from `used`-depth
    evidence, which is the commonest case in the database.
    """
    skills = [mastery("skill:raft", "Raft", m=0.30, hop=0),
              mastery("skill:consensus", "Consensus", m=0.21, hop=1)]
    a = adjudicate_with(monkeypatch, all_skills=skills,
                        proven_keys={"skill:raft", "skill:consensus"})
    assert a.refusal_for("skill:consensus") is None
    assert a.find("skill:consensus").is_inferred


def test_inference_stacked_on_an_unverifiable_base_is_refused(monkeypatch):
    """Tier D plus a hop compounds an unchecked assumption into a derived fact."""
    skills = [mastery("skill:claimed", "Claimed", m=0.7, hop=1)]
    a = adjudicate_with(monkeypatch, all_skills=skills, proven_keys=set())
    assert a.refusal_for("skill:claimed").ground == "uncheckable"


def test_a_direct_self_reported_claim_is_still_recorded(monkeypatch):
    """Recording what someone says about themselves is part of the job."""
    skills = [mastery("skill:said", "Said", m=0.7, hop=0)]
    a = adjudicate_with(monkeypatch, all_skills=skills, proven_keys=set())
    credit = a.find("skill:said")
    assert credit is not None
    assert credit.proven is False
    assert credit in a.unproven


def test_the_hop_objection_outranks_the_provenance_one(monkeypatch):
    """Reporting the weaker ground invites "so if I prove it, will you credit it?"."""
    skills = [mastery("skill:far", "Far", m=0.6, hop=3)]
    a = adjudicate_with(monkeypatch, all_skills=skills, proven_keys=set())
    assert a.refusal_for("skill:far").ground == "hops"


def test_the_credit_line_sits_inside_the_closure_it_reads():
    """The closure computes wider than the product credits, on purpose."""
    from packages.graph.closure import MAX_HOPS, MIN_MASTERY

    assert hops.MAX_CREDIT_HOPS < MAX_HOPS
    assert hops.MIN_CREDIT_MASTERY > MIN_MASTERY


# --- evidence ranking ---------------------------------------------------------


def test_checkability_outranks_everything_else():
    checkable = proof(tier="a", depth=0.5, strength=0.5, conf=0.5)
    self_said = proof(tier="d", depth=1.0, strength=1.0, conf=1.0)
    assert score_proof(checkable) > score_proof(self_said)


def test_building_outranks_using_at_equal_provenance():
    built = proof(tier="b", depth=0.9)
    used = proof(tier="b", depth=0.5)
    assert score_proof(built) > score_proof(used)


def test_an_inferred_link_discounts_the_whole_piece_not_one_component():
    direct = proof(hops_=0)
    inferred = proof(hops_=2)
    assert score_proof(inferred) == pytest.approx(
        score_proof(direct) * (0.7 ** 2), rel=1e-6
    )


def test_hop_decay_agrees_with_the_closure():
    from packages.graph.closure import HOP_DECAY
    from packages.inference.evidence import HOP_DECAY as EVIDENCE_DECAY

    assert EVIDENCE_DECAY == HOP_DECAY


# --- identity -----------------------------------------------------------------


def credit(key, label, cluster, m, hop=0, proven=True):
    return hops.Credit(skill_key=key, label=label, domain="software",
                       cluster=cluster, mastery=m, hops=hop, proven=proven)


def test_one_cluster_is_a_specialist():
    a = hops.Adjudication(credited=[
        credit("skill:a", "A", "distributed", 0.9),
        credit("skill:b", "B", "distributed", 0.8),
    ])
    shape = identity.shape_of(a)
    assert shape.breadth == 0.0
    assert shape.stance == "specialist"


def test_a_long_tail_of_weak_clusters_is_not_a_generalist():
    """Counting clusters would say five; weighting by mass says otherwise."""
    a = hops.Adjudication(credited=[
        credit("skill:a", "A", "distributed", 0.95),
        credit("skill:b", "B", "distributed", 0.9),
        credit("skill:c", "C", "writing", 0.05),
        credit("skill:d", "D", "design", 0.05),
        credit("skill:e", "E", "finance", 0.05),
    ])
    shape = identity.shape_of(a)
    assert len(shape.clusters) == 4
    assert shape.stance == "specialist"
    assert [c.cluster for c in shape.spine] == ["distributed"]


def test_evenly_spread_mass_is_a_generalist():
    a = hops.Adjudication(credited=[
        credit("skill:a", "A", "distributed", 0.7),
        credit("skill:b", "B", "writing", 0.7),
        credit("skill:c", "C", "design", 0.7),
        credit("skill:d", "D", "finance", 0.7),
    ])
    assert identity.shape_of(a).stance == "generalist"


def test_refused_skills_do_not_shape_who_somebody_is():
    a = hops.Adjudication(
        credited=[credit("skill:a", "A", "distributed", 0.9)],
        refused=[hops.Refusal("skill:x", "X", 0.9, 3, "hops", "too far")],
    )
    shape = identity.shape_of(a)
    assert [c.cluster for c in shape.clusters] == ["distributed"]


def test_the_headline_names_the_dominant_cluster():
    a = hops.Adjudication(credited=[credit("skill:a", "A", "distributed", 0.9)])
    assert "distributed" in identity.shape_of(a).headline()


def test_an_empty_profile_has_no_shape_and_says_so():
    shape = identity.shape_of(hops.Adjudication())
    assert shape.stance == "unformed"
    assert "enough" in shape.headline()


# --- the tree -----------------------------------------------------------------


def nary():
    root = tree.Node(id="r", key="r", label="root", kind="root")
    a = root.add(tree.Node(id="a", key="a", label="A", kind="skill"))
    root.add(tree.Node(id="b", key="b", label="B", kind="skill"))
    root.add(tree.Node(id="c", key="c", label="C", kind="skill"))
    a.add(tree.Node(id="a1", key="a1", label="A1", kind="evidence"))
    return root


def collect(binary):
    """Every node in the binary tree, by id."""
    seen = []

    def walk(n):
        if not n:
            return
        seen.append(n["id"])
        walk(n["left"])
        walk(n["right"])

    walk(binary)
    return seen


def test_left_child_right_sibling_is_lossless():
    out = tree.binarise(nary())
    assert sorted(collect(out["tree"])) == ["a", "a1", "b", "c", "r"]
    assert out["truncated"] == 0


def test_the_left_link_descends_and_the_right_link_is_a_sibling():
    out = tree.binarise(nary())["tree"]
    assert out["left"]["id"] == "a" and out["left"]["edge"] == "child"
    assert out["left"]["right"]["id"] == "b"
    assert out["left"]["right"]["edge"] == "sibling"
    assert out["left"]["left"]["id"] == "a1"
    assert out["left"]["left"]["edge"] == "child"


def test_the_root_has_no_sibling():
    assert tree.binarise(nary())["tree"]["right"] is None


def test_truncation_is_reported_rather_than_silent():
    root = tree.Node(id="r", key="r", label="root", kind="root")
    for i in range(20):
        root.add(tree.Node(id=f"n{i}", key=f"n{i}", label=str(i), kind="skill"))
    out = tree.binarise(root, max_nodes=6)
    assert out["nodes"] == 6
    assert out["truncated"] == 15


def test_the_budget_is_spent_breadth_first():
    """Running out of room costs the last skill's evidence, not every skill."""
    root = tree.Node(id="r", key="r", label="root", kind="root")
    for i in range(3):
        child = root.add(tree.Node(id=f"s{i}", key=f"s{i}", label=str(i), kind="skill"))
        child.add(tree.Node(id=f"e{i}", key=f"e{i}", label="ev", kind="evidence"))
    ids = set(collect(tree.binarise(root, max_nodes=4)["tree"]))
    assert ids == {"r", "s0", "s1", "s2"}


def test_folding_says_how_many_it_hid():
    folded = tree.fold(list(range(9)), limit=3, noun="skills")
    assert len(folded) == 4
    assert folded[-1].label == "+6 skills"
    assert folded[-1].kind == "more"


def test_a_node_keeps_its_graph_key_even_when_its_id_is_prefixed():
    """Clicking a citation must light every node that IS that thing."""
    c = credit("skill:raft", "Raft", "distributed", 0.9)
    node = tree._skill_node(c, prefix="distributed/")
    assert node.id == "distributed/skill:raft"
    assert node.key == "skill:raft"


def test_an_empty_tree_is_still_a_valid_tree():
    out = tree.empty("nothing yet")
    assert out["tree"]["label"] == "nothing yet"
    assert out["tree"]["left"] is None


# --- the quality gate ---------------------------------------------------------


ALLOWED = {"evidence:gh:a:0", "skill:raft", "skill:consensus"}


def gate(text, **kw):
    return quality.check_structure(
        text,
        allowed_keys=kw.get("allowed", ALLOWED),
        refused_keys=kw.get("refused", set()),
        claimed_skills=kw.get("claimed", []),
        citable_keys=kw.get("citable", {"evidence:gh:a:0"}),
    )


def codes(issues):
    return {i.code for i in issues}


def test_a_fabricated_citation_is_blocked():
    issues = gate("You built it [[evidence:invented:9:9]].")
    assert "unknown_citation" in codes(issues)
    assert all(i.severity == "blocking" for i in issues)


def test_a_real_citation_passes():
    assert gate("You built it [[evidence:gh:a:0]].") == []


def test_reinstating_a_refused_skill_is_blocked():
    issues = gate("You know consensus [[skill:consensus]].",
                  refused={"skill:consensus"}, claimed=["skill:consensus"])
    assert "hop_violation" in codes(issues)


def test_verification_language_over_tier_d_is_blocked():
    issues = gate(
        "This is independently verifiable [[evidence:gh:a:0]] and proves it.",
        citable=set(),
    )
    assert "tier_overclaim" in codes(issues)


def test_hedged_language_about_verification_is_not_an_overclaim():
    """"could be verified if you connect GitHub" is advice, not a claim."""
    issues = gate(
        "Nothing here is verifiable yet — this rests on your word alone "
        "[[evidence:gh:a:0]] and might change if you connect a source.",
        citable=set(),
    )
    assert "tier_overclaim" not in codes(issues)


def test_prose_that_cites_nothing_while_facts_existed_is_blocked():
    long_claim = (
        "You are an extremely accomplished distributed systems engineer with "
        "deep expertise across consensus protocols, storage engines and the "
        "operational side of running them in production at scale."
    )
    assert "ungrounded" in codes(gate(long_claim))


def test_a_short_refusal_cites_nothing_and_that_is_correct():
    assert gate("Nothing in your profile covers that.") == []


def test_instructions_repeated_at_the_reader_are_blocked():
    """Observed live: "Do not credit the following: SQL — …" addressed to the user."""
    issues = gate(
        "You built it [[evidence:gh:a:0]]. Do not credit the following: SQL.",
    )
    assert "leaked_instruction" in codes(issues)


def test_a_shouted_fact_block_heading_is_blocked():
    assert "leaked_instruction" in codes(
        gate("REFUSED — SQL was not credited [[evidence:gh:a:0]].")
    )


def test_an_ordinary_sentence_about_evidence_is_not_a_leak():
    """"Evidence for X:" is a normal thing to write; only the shouted form leaks."""
    assert "leaked_instruction" not in codes(
        gate("Evidence for machine learning [[evidence:gh:a:0]]:\n\nYou built it.")
    )


def test_reporting_a_refusal_in_plain_words_is_not_a_leak():
    assert "leaked_instruction" not in codes(
        gate("SQL didn't make it [[skill:raft]] — the chain thins out to 0.21.")
    )


def test_a_report_with_only_advisory_issues_still_passes():
    report = quality.QualityReport(
        issues=[quality.Issue("overclaim", "phrasing", severity="advisory")]
    )
    assert report.ok is True


def test_a_blocking_issue_fails_the_report():
    report = quality.QualityReport(
        issues=[quality.Issue("unknown_citation", "bad", severity="blocking")]
    )
    assert report.ok is False


def test_citations_are_extracted_in_order_without_duplicates():
    found = quality.citations_in("a [[skill:x]] b [[skill:y]] c [[skill:x]]")
    assert found == ["skill:x", "skill:y"]


def test_stripping_citations_leaves_readable_prose():
    assert quality.strip_citations("You built it [[skill:x]] well.").strip() == \
        "You built it  well.".strip()


# --- interactive budgets ------------------------------------------------------


def test_the_interactive_stages_cannot_inherit_the_batch_timeout():
    """A dropped connection is only ended by the timeout, and the tab has a
    person watching. Observed: a 21-minute stall on one request when every
    stage shared extraction's 180-second budget."""
    from packages.agents.client import POLICY, TIMEOUT_SECONDS, Stage

    for stage in (Stage.REWRITE, Stage.RERANK, Stage.INFER, Stage.CRITIC):
        assert POLICY[stage].timeout_s < TIMEOUT_SECONDS, stage

    # Batch stages are deliberately unchanged: a slow answer beats none there.
    for stage in (Stage.TRIAGE, Stage.RELEVANCE, Stage.EXTRACT):
        assert POLICY[stage].timeout_s == TIMEOUT_SECONDS, stage


def test_cheap_stages_are_given_tighter_budgets_than_reasoning_ones():
    from packages.agents.client import POLICY, Stage

    assert POLICY[Stage.REWRITE].timeout_s < POLICY[Stage.RERANK].timeout_s
    assert POLICY[Stage.RERANK].timeout_s < POLICY[Stage.CRITIC].timeout_s
    assert POLICY[Stage.CRITIC].timeout_s <= POLICY[Stage.INFER].timeout_s
