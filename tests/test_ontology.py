"""Ontology file integrity — no database required.

`implies` is transitive, so a single wrong edge silently inflates mastery for
every user who touches the source skill, forever, and produces plausible wrong
answers rather than visible errors. These tests are the cheap half of the review
gate: they cannot judge whether an edge is *true*, but they can insist that it is
justified, acyclic, and points at skills that exist.
"""
import pytest

from packages.graph.ontology import build_delta, detect_cycles, load_files

SKILLS, EDGES = load_files("v1")
SKILL_KEYS = {s["key"] for s in SKILLS}


# --- skills ------------------------------------------------------------------


def test_skills_exist():
    assert len(SKILLS) >= 50, "v0 ontology should span several professions"


def test_skill_keys_are_unique():
    keys = [s["key"] for s in SKILLS]
    assert len(keys) == len(set(keys))


def test_skill_keys_match_the_contract_pattern():
    import re

    pattern = re.compile(r"^skill:[a-z0-9][a-z0-9-]*$")
    for s in SKILLS:
        assert pattern.match(s["key"]), s["key"]


def test_every_skill_has_a_label_domain_and_cluster():
    for s in SKILLS:
        assert s.get("label"), s["key"]
        assert s.get("domain"), s["key"]
        assert s.get("cluster"), s["key"]


def test_ontology_is_not_software_only():
    """The product claims to serve every profession; the ontology must too."""
    domains = {s["domain"] for s in SKILLS}
    for required in ("healthcare", "education", "marketing", "finance", "design"):
        assert required in domains, f"no {required} skills"
    software = sum(1 for s in SKILLS if s["domain"] == "software")
    assert software < len(SKILLS) * 0.5, "over half the ontology is software"


def test_aliases_cover_how_people_actually_write():
    """The lexical retrieval channel depends on these."""
    by_key = {s["key"]: s for s in SKILLS}
    assert "k8s" in by_key["skill:kubernetes"]["aliases"]
    assert any("a/b" in a for a in by_key["skill:experimental-design"]["aliases"])
    assert "charting" in by_key["skill:clinical-documentation"]["aliases"]


# --- edges -------------------------------------------------------------------


def test_every_edge_endpoint_is_a_known_skill():
    for e in EDGES:
        if e["rel"] == "member_of":
            continue                      # clusters are derived, not listed
        assert e["src"] in SKILL_KEYS, e
        assert e["dst"] in SKILL_KEYS, e


def test_every_edge_is_justified():
    """An unreviewed implies edge is the highest-severity defect in the system."""
    for e in EDGES:
        assert e.get("note"), f"{e['src']} -{e['rel']}-> {e['dst']} has no note"
        assert len(e["note"]) > 20, f"{e['src']} -> {e['dst']}: note is too thin"


def test_no_implies_cycles():
    assert detect_cycles("v1") == []


def test_weights_are_in_range():
    for e in EDGES:
        w = e.get("weight", 1.0)
        assert 0 < w <= 1, e


def test_weak_relations_are_weighted_weakly():
    """Edges whose note admits the relation is partial must carry a low weight.

    This keeps the hedging honest: if the justification says "weak", the number
    has to agree, or the closure over-credits.
    """
    for e in EDGES:
        if "weak" in e["note"].lower():
            assert e.get("weight", 1.0) <= 0.6, (
                f"{e['src']} -> {e['dst']} is described as weak but weighted "
                f"{e.get('weight')}"
            )


def test_no_duplicate_edges():
    seen = {(e["src"], e["dst"], e["rel"]) for e in EDGES}
    assert len(seen) == len(EDGES)


def test_no_self_edges():
    for e in EDGES:
        assert e["src"] != e["dst"], e


# --- delta construction ------------------------------------------------------


def test_delta_derives_cluster_nodes_and_membership():
    delta = build_delta("v1")
    kinds = [n["kind"] for n in delta["nodes"]]
    assert kinds.count("skill") == len(SKILLS)
    assert kinds.count("skill_cluster") >= 8

    member_edges = [e for e in delta["edges"] if e["rel"] == "member_of"]
    assert len(member_edges) == len(SKILLS), "every skill joins exactly one cluster"


def test_delta_embeds_label_plus_aliases():
    delta = build_delta("v1")
    k8s = next(n for n in delta["nodes"] if n["key"] == "skill:kubernetes")
    assert "k8s" in k8s["embed_text"]
    assert "Kubernetes" in k8s["embed_text"]


def test_cluster_membership_is_derived_not_listed():
    """Clusters come from each skill's `cluster` field, never from edges.jsonl.

    Deriving them means the two can never disagree, so the file must not carry
    member_of rows at all — they were removed once this test existed to enforce it.
    """
    assert not [e for e in EDGES if e["rel"] == "member_of"], (
        "edges.jsonl must not list member_of; cluster membership is derived"
    )
    derived = [e for e in build_delta("v1")["edges"] if e["rel"] == "member_of"]
    assert len(derived) == len(SKILLS)
    assert all(e["dst"].startswith("cluster:") for e in derived)


def test_delta_is_deterministic():
    assert build_delta("v1") == build_delta("v1")


def test_unknown_version_raises():
    with pytest.raises(FileNotFoundError):
        load_files("v99")
