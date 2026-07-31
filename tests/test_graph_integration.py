"""Writer and closure, against a real database.

Marked `integration` and skipped without DATABASE_URL, so the fast unit suite
stays offline. Each test gets a throwaway tenant UUID and deletes it afterwards,
so these can run against the live project without leaving anything behind.
"""
import os
import uuid

import pytest

pytestmark = pytest.mark.integration

if not os.environ.get("DATABASE_URL"):
    from dotenv import load_dotenv

    load_dotenv(".env")

pytest.importorskip("psycopg")

if not os.environ.get("DATABASE_URL"):
    pytest.skip("DATABASE_URL not configured", allow_module_level=True)

from packages.graph import ontology                     # noqa: E402
from packages.graph.closure import (                    # noqa: E402
    depth_weight,
    explain,
    skill_mastery,
)
from packages.graph.db import connect                   # noqa: E402
from packages.graph.writer import DeltaRejected, commit_delta  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def installed_ontology():
    """The shared ontology must exist for closure to have anything to traverse."""
    ontology.install("v1")


@pytest.fixture
def tenant():
    tid = str(uuid.uuid4())
    yield tid
    with connect() as conn, conn.cursor() as cur:
        cur.execute("delete from node where tenant_id = %s", (tid,))
        cur.execute("delete from graph_audit where tenant_id = %s", (tid,))
        conn.commit()


def evidence_delta(key, artifact, claim, skills, signals, *, tier="a", kind="work_project"):
    nodes = [
        {"kind": "artifact", "key": artifact, "props": {"text": claim[:60]}},
        {"kind": "evidence", "key": key, "tier": tier, "confidence": 0.9,
         "props": {
             "claim": claim, "kind": kind,
             "skills": [{"skill_key": s, "depth": d, "strength": w} for s, d, w in skills],
             "locus": [{"ref": "n/a"}],
             "metric_refs": list(signals), "confidence": 0.9,
         },
         "embed_text": claim},
    ]
    edges = [{"src": key, "dst": artifact, "rel": "extracted_from"}]
    for s, d, w in skills:
        edges.append({"src": key, "dst": s, "rel": "evidences", "weight": w,
                      "props": {"depth_w": depth_weight(d)}})
    return ({"actor": "test", "nodes": nodes, "edges": edges}, {artifact: signals})


# --- writer ------------------------------------------------------------------


def test_first_write_then_noop(tenant):
    delta, sig = evidence_delta(
        "evidence:t:1", "artifact:t:1",
        "Implemented Raft leader election in Go",
        [("skill:raft", "built", 0.95)], {"loc": 412},
    )
    first = commit_delta(tenant, delta, signals_by_artifact=sig)
    assert first.nodes_added == 2 and first.edges_added == 2

    second = commit_delta(tenant, delta, signals_by_artifact=sig)
    assert second.is_noop, "re-applying an unchanged delta must write nothing"
    assert second.embedded == 0, "must not re-embed unchanged content"
    assert second.embed_tokens == 0, "must not spend embedding tokens on a no-op"


def test_evidence_may_reference_a_global_ontology_skill(tenant):
    """A user's evidence points at a shared skill it did not create."""
    delta, sig = evidence_delta(
        "evidence:t:2", "artifact:t:2", "Ran a split test on the signup funnel",
        [("skill:funnel-optimisation", "built", 0.9)], {"variants": 2},
    )
    r = commit_delta(tenant, delta, signals_by_artifact=sig)
    assert r.edges_added == 2


def test_fabricated_figure_is_rejected(tenant):
    delta, sig = evidence_delta(
        "evidence:t:3", "artifact:t:3", "Improved conversion by 40 percent",
        [("skill:funnel-optimisation", "built", 0.9)], {},
    )
    delta["nodes"][1]["props"]["metric_refs"] = []
    with pytest.raises(DeltaRejected, match="no signal supports"):
        commit_delta(tenant, delta, signals_by_artifact=sig)


def test_sourced_figure_is_allowed(tenant):
    """The gate blocks invention, not measurement."""
    delta, sig = evidence_delta(
        "evidence:t:4", "artifact:t:4", "Shipped 412 lines of consensus code",
        [("skill:raft", "built", 0.9)], {"loc": 412},
    )
    assert commit_delta(tenant, delta, signals_by_artifact=sig).nodes_added == 2


def test_ungrounded_evidence_is_rejected(tenant):
    delta, sig = evidence_delta(
        "evidence:t:5", "artifact:t:5", "Did some good work on the thing",
        [("skill:raft", "built", 0.9)], {},
    )
    delta["edges"] = [e for e in delta["edges"] if e["rel"] != "extracted_from"]
    with pytest.raises(DeltaRejected, match="no `extracted_from` edge"):
        commit_delta(tenant, delta, signals_by_artifact=sig)


def test_unknown_metric_ref_is_rejected(tenant):
    delta, sig = evidence_delta(
        "evidence:t:6", "artifact:t:6", "Led the migration end to end",
        [("skill:project-planning", "built", 0.9)], {"weeks": 6},
    )
    delta["nodes"][1]["props"]["metric_refs"] = ["revenue_lift"]
    with pytest.raises(DeltaRejected, match="not among the artifact"):
        commit_delta(tenant, delta, signals_by_artifact=sig)


def test_content_change_retires_the_old_row(tenant):
    delta, sig = evidence_delta(
        "evidence:t:7", "artifact:t:7", "Wrote the care plan",
        [("skill:care-planning", "built", 0.9)], {"caseload": 12},
    )
    commit_delta(tenant, delta, signals_by_artifact=sig)
    delta["nodes"][0]["props"]["text"] = "revised"
    r = commit_delta(tenant, delta, signals_by_artifact=sig)
    assert r.nodes_closed == 1 and r.nodes_added == 1

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "select count(*) n from node where tenant_id=%s and key='artifact:t:7'",
            (tenant,),
        )
        assert cur.fetchone()["n"] == 2, "history must be preserved, not overwritten"
        cur.execute(
            "select count(*) n from node "
            "where tenant_id=%s and key='artifact:t:7' and valid_to is null",
            (tenant,),
        )
        assert cur.fetchone()["n"] == 1, "exactly one live row"


def test_tenants_cannot_see_each_other(tenant):
    delta, sig = evidence_delta(
        "evidence:t:8", "artifact:t:8", "Built the scheme of work",
        [("skill:curriculum-design", "designed", 0.9)], {"weeks": 12},
    )
    commit_delta(tenant, delta, signals_by_artifact=sig)
    other = str(uuid.uuid4())
    assert skill_mastery(tenant), "own tenant sees its mastery"
    assert skill_mastery(other) == [], "a different tenant sees nothing"


# --- closure: the thesis, per profession -------------------------------------


@pytest.mark.parametrize(
    "claim,seed,expect_inferred,domain",
    [
        ("Implemented Raft leader election and log replication",
         "skill:raft", "skill:distributed-consensus", "software"),
        ("Designed and ran a split test on the checkout funnel",
         "skill:funnel-optimisation", "skill:statistical-inference", "analytics"),
        ("Authored individualised care plans for a ward caseload",
         "skill:care-planning", "skill:patient-assessment", "healthcare"),
        ("Built a term-long scheme of work for GCSE physics",
         "skill:curriculum-design", "skill:formative-assessment", "education"),
        ("Ran moderated usability sessions and synthesised the findings",
         "skill:user-research", "skill:research-synthesis", "communication"),
        ("Built a three-statement model from the filings",
         "skill:financial-statements", "skill:spreadsheet-modelling", "finance"),
    ],
)
def test_inferred_skill_appears_nowhere_in_the_input(
    tenant, claim, seed, expect_inferred, domain
):
    """The core claim: a skill named in no text is credited from structure alone."""
    delta, sig = evidence_delta(
        "evidence:c:1", "artifact:c:1", claim, [(seed, "built", 0.95)], {"n": 1},
    )
    commit_delta(tenant, delta, signals_by_artifact=sig)

    by_key = {m.skill_key: m for m in skill_mastery(tenant)}
    assert expect_inferred in by_key, f"{expect_inferred} was not inferred from {seed}"
    got = by_key[expect_inferred]
    assert got.is_inferred, "must be reached by implication, not named directly"
    assert got.mastery > 0
    # And the words genuinely are not in the claim.
    assert expect_inferred.removeprefix("skill:").replace("-", " ") not in claim.lower()


def test_closure_does_not_reach_unrelated_skills(tenant):
    delta, sig = evidence_delta(
        "evidence:c:2", "artifact:c:2", "Implemented Raft leader election",
        [("skill:raft", "built", 0.95)], {"loc": 1},
    )
    commit_delta(tenant, delta, signals_by_artifact=sig)
    keys = {m.skill_key for m in skill_mastery(tenant)}
    for unrelated in ("skill:seo", "skill:hiring", "skill:patient-assessment",
                      "skill:lesson-planning", "skill:visual-design"):
        assert unrelated not in keys, f"closure over-reached to {unrelated}"


def test_mastery_decays_with_distance(tenant):
    delta, sig = evidence_delta(
        "evidence:c:3", "artifact:c:3", "Implemented Raft leader election",
        [("skill:raft", "built", 0.95)], {"loc": 1},
    )
    commit_delta(tenant, delta, signals_by_artifact=sig)
    by_key = {m.skill_key: m for m in skill_mastery(tenant)}
    direct = by_key["skill:raft"].mastery
    one_hop = by_key["skill:distributed-consensus"].mastery
    two_hop = by_key["skill:failure-detection"].mastery
    assert direct > one_hop > two_hop, "distant inferences must be weaker"


def test_depth_changes_mastery(tenant):
    """`used` a library is not `built` the thing."""
    shallow, sig1 = evidence_delta(
        "evidence:d:1", "artifact:d:1", "Used a consensus library",
        [("skill:raft", "used", 0.9)], {"n": 1},
    )
    commit_delta(tenant, shallow, signals_by_artifact=sig1)
    used = {m.skill_key: m.mastery for m in skill_mastery(tenant)}["skill:raft"]

    other = str(uuid.uuid4())
    deep, sig2 = evidence_delta(
        "evidence:d:2", "artifact:d:2", "Implemented consensus from scratch",
        [("skill:raft", "built", 0.9)], {"n": 1},
    )
    try:
        commit_delta(other, deep, signals_by_artifact=sig2)
        built = {m.skill_key: m.mastery for m in skill_mastery(other)}["skill:raft"]
        assert built > used
    finally:
        with connect() as conn, conn.cursor() as cur:
            cur.execute("delete from node where tenant_id = %s", (other,))
            cur.execute("delete from graph_audit where tenant_id = %s", (other,))
            conn.commit()


def test_self_asserted_evidence_does_not_raise_measured_mastery(tenant):
    """Otherwise a user could inflate their own score by typing."""
    delta, sig = evidence_delta(
        "evidence:d:3", "artifact:d:3", "Expert in Kubernetes and cloud architecture",
        [("skill:kubernetes", "designed", 0.9)], {}, tier="d",
    )
    commit_delta(tenant, delta, signals_by_artifact=sig)

    measured = {m.skill_key for m in skill_mastery(tenant)}
    assert "skill:kubernetes" not in measured

    shown = {m.skill_key for m in skill_mastery(tenant, include_uncited=True)}
    assert "skill:kubernetes" in shown, "still visible as an unproven claim"


def test_explain_traces_an_inferred_skill_back_to_evidence(tenant):
    delta, sig = evidence_delta(
        "evidence:d:4", "artifact:d:4", "Designed and ran a split test on checkout",
        [("skill:funnel-optimisation", "built", 0.9)], {"variants": 2},
    )
    commit_delta(tenant, delta, signals_by_artifact=sig)

    rows = explain(tenant, "skill:statistical-inference")
    assert rows, "an inferred skill must be explainable"
    assert any(r["via_hops"] >= 1 for r in rows)
    assert all(r["artifact_key"] for r in rows), "every claim traces to an artifact"
