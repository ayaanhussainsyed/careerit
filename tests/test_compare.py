"""Comparing two professions.

The web is stubbed. What is tested is the part that makes this more than a
search: relatedness is *computed* from set arithmetic over the ontology rather
than asserted by a model, which is what makes "these are unrelated" a finding
somebody can check rather than an opinion.
"""
import pytest

from packages.agents import client as agents
from packages.inference import compare as compare_mod
from packages.inference.compare import Profession, Skill
from packages.inference.hops import Adjudication, Credit, Refusal


def skill(name, key="", cluster=""):
    return Skill(name=name, key=key, label=name, cluster=cluster)


def prof(title, skills):
    return Profession(title=title, skills=skills)


def credit(key, label, mastery=0.7):
    return Credit(skill_key=key, label=label, domain="software", cluster="ai",
                  mastery=mastery, hops=0, proven=True)


# --- anchoring ----------------------------------------------------------------


def test_a_skill_name_resolves_onto_the_ontology():
    p = prof("x", [skill("Machine learning"), skill("Kubernetes")])
    compare_mod._anchor(p)
    assert {s.key for s in p.skills} == {"skill:machine-learning", "skill:kubernetes"}


def test_a_substring_match_across_domains_is_rejected():
    """The bug this filter exists for. A registered nurse's "Patient monitoring"
    anchored onto `skill:observability` because "monitoring" is one of its
    aliases — a nurse acquiring a software skill through a substring, which then
    counted toward how related nursing is to data science."""
    p = prof("registered nurse", [skill("Patient monitoring")])
    compare_mod._anchor(p)
    assert p.skills[0].key == ""          # shown, but it does not vote
    assert p.skills[0].name == "Patient monitoring"


def test_a_strong_partial_match_is_still_kept():
    """The filter must not throw out real matches with it."""
    for name, expected in (
        ("EHR documentation", "skill:technical-writing"),
        ("Python programming", "skill:programming"),
        ("Wound care", "skill:wound-care"),
    ):
        p = prof("x", [skill(name)])
        compare_mod._anchor(p)
        assert p.skills[0].key == expected, name


def test_an_unanchorable_skill_is_kept_and_simply_does_not_count():
    """The ontology does not know every job in the world. Dropping what it
    cannot name would silently narrow every profession to the parts we happen
    to have modelled."""
    p = prof("x", [skill("IV therapy"), skill("Machine learning")])
    compare_mod._anchor(p)
    assert len(p.skills) == 2
    assert p.keys == {"skill:machine-learning"}


# --- relatedness --------------------------------------------------------------


def test_two_professions_sharing_nothing_are_unrelated():
    a = prof("data scientist", [skill("ML", "skill:machine-learning", "ai"),
                                skill("SQL", "skill:sql", "data"),
                                skill("Python", "skill:python", "programming-languages")])
    b = prof("registered nurse", [skill("Wound care", "skill:wound-care", "clinical"),
                                  skill("Triage", "skill:patient-assessment", "clinical"),
                                  skill("Meds", "skill:medication-administration", "clinical")])
    r = compare_mod.relate(a, b)
    assert r.verdict == "unrelated"
    assert r.overlap == 0.0
    assert r.shared == []
    # And says so as a measurement, not as a judgement about either job.
    assert "share nothing" in r.headline


def test_two_professions_sharing_most_of_their_skills_are_close():
    shared = [skill("ML", "skill:machine-learning", "ai"),
              skill("Python", "skill:python", "programming-languages"),
              skill("SQL", "skill:sql", "data")]
    a = prof("data scientist", shared + [skill("Stats", "skill:statistical-inference", "research-method")])
    b = prof("ML engineer", shared + [skill("K8s", "skill:kubernetes", "infrastructure")])
    r = compare_mod.relate(a, b)
    assert r.verdict == "close"
    assert len(r.shared) == 3
    assert {s.key for s in r.only_a} == {"skill:statistical-inference"}
    assert {s.key for s in r.only_b} == {"skill:kubernetes"}


def test_overlap_is_symmetric():
    """Jaccard rather than "how many of A does B cover". The asymmetric form
    makes a profession with three named skills look enormously related to one
    with twenty, purely because the small set is easier to cover."""
    small = prof("a", [skill("ML", "skill:machine-learning", "ai")])
    big = prof("b", [
        skill("ML", "skill:machine-learning", "ai"),
        *(skill(f"s{i}", f"skill:x{i}", "data") for i in range(9)),
    ])
    assert compare_mod.relate(small, big).overlap == pytest.approx(
        compare_mod.relate(big, small).overlap
    )
    # One shared out of ten distinct — adjacent at best, never "close".
    assert compare_mod.relate(small, big).verdict != "close"


def test_nothing_anchored_reports_unknown_rather_than_unrelated():
    """A measurement failure reported as a finding is the one thing this module
    must not do."""
    a = prof("a", [skill("IV therapy"), skill("Bedside manner")])
    b = prof("b", [skill("ML", "skill:machine-learning", "ai")])
    r = compare_mod.relate(a, b)
    assert r.verdict == "unknown"
    assert "Too few" in r.headline


def test_a_thin_anchoring_will_not_state_a_verdict():
    """Two against two is noise wearing a percentage. Measured: data scientist
    against product manager anchored two a side, they happened not to intersect,
    and the page announced "unrelated" — wrong, and stated with total
    confidence."""
    a = prof("data scientist", [skill("ML", "skill:machine-learning", "ai"),
                                skill("Stats", "skill:statistical-inference", "research-method")])
    b = prof("product manager", [skill("Planning", "skill:project-planning", "delivery"),
                                 skill("Stakeholders", "skill:stakeholder-management", "collaboration")])
    r = compare_mod.relate(a, b)
    assert r.verdict == "unknown"
    assert "ontology" in r.headline
    # The little that WAS anchored is still shown, so the reader can see how
    # thin the measurement was rather than being told nothing.
    assert len(r.only_a) == 2 and len(r.only_b) == 2


def test_one_more_anchor_each_side_is_enough_to_speak():
    a = prof("a", [skill("ML", "skill:machine-learning", "ai"),
                   skill("Stats", "skill:statistical-inference", "research-method"),
                   skill("SQL", "skill:sql", "data")])
    b = prof("b", [skill("ML", "skill:machine-learning", "ai"),
                   skill("Stats", "skill:statistical-inference", "research-method"),
                   skill("Planning", "skill:project-planning", "delivery")])
    assert compare_mod.relate(a, b).verdict != "unknown"


def test_the_verdict_thresholds_are_ordered():
    assert compare_mod.CLOSE > compare_mod.ADJACENT > compare_mod.DISTANT > 0


def test_the_same_kind_of_work_counts_even_with_no_shared_skill():
    """Exact-key overlap alone failed on the most obvious pair there is. Data
    scientist against machine learning engineer came back "unrelated" at 0%,
    because one list said "Machine learning"/"Python" and the other said "Deep
    learning"/"Programming" — not one key in common, and plainly the same corner
    of the world. The ontology already models that as a cluster."""
    a = prof("data scientist", [
        skill("Data analysis", "skill:data-analysis", "data"),
        skill("Machine learning", "skill:machine-learning", "ai"),
        skill("Python", "skill:python", "programming-languages"),
    ])
    b = prof("ML engineer", [
        skill("Computer vision", "skill:computer-vision", "ai"),
        skill("Deep learning", "skill:deep-learning", "ai"),
        skill("Containerisation", "skill:containerisation", "infrastructure"),
    ])
    r = compare_mod.relate(a, b)
    assert r.skill_overlap == 0.0          # nothing literally shared
    assert r.cluster_overlap > 0           # …but the same kind of work
    assert r.verdict != "unrelated"
    # And the prose says which signal carried it, because "no exact skill in
    # common but both are AI work" is actionable and "17%" is not.
    assert "no skill outright" in r.headline


def test_a_real_skill_match_is_not_dragged_down_by_narrow_clusters():
    """`max`, not an average. Averaging punishes the strongest evidence there is
    for having narrow cluster coverage."""
    shared = [skill("ML", "skill:machine-learning", "ai"),
              skill("Python", "skill:python", "programming-languages"),
              skill("SQL", "skill:sql", "data")]
    a = prof("a", shared)
    b = prof("b", shared)
    r = compare_mod.relate(a, b)
    assert r.verdict == "close"
    assert r.overlap == pytest.approx(1.0)


def test_unrelated_still_means_unrelated():
    a = prof("data scientist", [skill("ML", "skill:machine-learning", "ai"),
                                skill("SQL", "skill:sql", "data"),
                                skill("Python", "skill:python", "programming-languages")])
    b = prof("nurse", [skill("Wound care", "skill:wound-care", "clinical"),
                       skill("Triage", "skill:patient-assessment", "clinical"),
                       skill("Meds", "skill:medication-administration", "clinical")])
    r = compare_mod.relate(a, b)
    assert r.verdict == "unrelated"
    assert r.skill_overlap == 0.0 and r.cluster_overlap == 0.0


# --- the join against the person's own graph ----------------------------------


def test_a_skill_the_person_holds_is_marked_held():
    p = prof("x", [skill("ML", "skill:machine-learning", "ai")])
    compare_mod._join(p, Adjudication(credited=[credit("skill:machine-learning", "ML")]))
    assert p.skills[0].standing == "held"
    assert p.skills[0].mastery == pytest.approx(0.7)


def test_a_refused_skill_is_near_rather_than_held():
    p = prof("x", [skill("SQL", "skill:sql", "data")])
    compare_mod._join(p, Adjudication(refused=[
        Refusal(skill_key="skill:sql", label="SQL", mastery=0.2, hops=2,
                ground="weak", reason="your word only"),
    ]))
    assert p.skills[0].standing == "refused"


# --- sourcing -----------------------------------------------------------------


def test_an_uncited_pay_figure_is_dropped():
    """Money is the number people act on. An invented one is the most damaging
    thing on the page, so there is no softer handling than dropping it."""
    assert compare_mod._fact({"range": "$200k", "sources": []}, 5, "range") == {}
    kept = compare_mod._fact({"range": "$200k", "sources": [2]}, 5, "range")
    assert kept["range"] == "$200k" and kept["sources"] == [2]


def test_a_source_number_that_does_not_exist_is_dropped():
    assert compare_mod._fact({"range": "$200k", "sources": [9]}, 5, "range") == {}


def test_an_unknown_outlook_survives_without_a_source():
    """`unknown` is a real answer and the common one — it needs no citation
    because it asserts nothing."""
    out = compare_mod._fact({"direction": "unknown", "sources": []}, 5, "direction",
                            allowed=compare_mod.OUTLOOKS)
    assert out["direction"] == "unknown"


# --- the picture --------------------------------------------------------------


def test_the_tree_has_a_branch_for_each_side_and_one_for_the_bridge():
    c = compare_mod.Comparison(
        a=prof("data scientist", [skill("ML", "skill:machine-learning", "ai")]),
        b=prof("ML engineer", [skill("ML", "skill:machine-learning", "ai"),
                               skill("K8s", "skill:kubernetes", "infrastructure")]),
    )
    c.a.is_yours = True
    c.relation = compare_mod.relate(c.a, c.b)
    payload = compare_mod.build_tree(c)
    assert payload["nodes"] > 3

    labels = []
    def walk(n):
        if not n:
            return
        labels.append(n.get("label", ""))
        walk(n.get("left")); walk(n.get("right"))
    walk(payload["tree"])

    assert any("data scientist" in l for l in labels)
    assert any("ML engineer" in l for l in labels)
    assert any(l.startswith("shared") for l in labels)


def test_no_shared_ground_is_drawn_as_such():
    c = compare_mod.Comparison(
        a=prof("a", [skill("ML", "skill:machine-learning", "ai")]),
        b=prof("b", [skill("Wound care", "skill:wound-care", "clinical")]),
    )
    c.relation = compare_mod.relate(c.a, c.b)
    payload = compare_mod.build_tree(c)
    labels = []
    def walk(n):
        if not n:
            return
        labels.append(n.get("label", ""))
        walk(n.get("left")); walk(n.get("right"))
    walk(payload["tree"])
    assert "nothing in common" in labels
