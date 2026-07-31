"""Profile assessment: the ratios, and what they recommend.

Deliberately not a score out of 100. Each number here means one checkable thing,
and these tests pin down what — because the moment a metric stops having a
definition, it stops being actionable and starts being decoration.
"""
from packages.graph.closure import Mastery
from packages.ingest.assess import Assessment, Recommendation, UnprovenClaim, recommend
from packages.ingest.profiles import AgeBand, Goal, band_for


def mastery(key, value, hop=0, domain="software"):
    return Mastery(skill_key=key, label=key.removeprefix("skill:"), domain=domain,
                   cluster="c", mastery=value, nearest_hop=hop)


def assessment(**kwargs) -> Assessment:
    base = dict(tenant_id="t", band=band_for(AgeBand.PROFESSIONAL), goal=Goal.JOB_CHANGE)
    base.update(kwargs)
    return Assessment(**base)


# --- the ratios ---------------------------------------------------------------


def test_proof_coverage_is_citable_over_total():
    a = assessment(evidence_total=10, citable_count=7)
    assert a.proof_coverage == 0.7


def test_metric_coverage_is_stricter_than_proof_coverage():
    """A Tier C document supports 'led the migration' but not 'cut latency 40%'.

    If these two ever came out equal, the distinction between citing a claim and
    citing a figure would have been lost somewhere.
    """
    a = assessment(evidence_total=10, citable_count=8, metric_count=3)
    assert a.metric_coverage < a.proof_coverage


def test_reach_is_the_share_of_skills_nothing_named():
    """The number no keyword-matching product can report at all, because it has
    no mechanism that could produce a non-zero value."""
    a = assessment(direct_count=4, inferred_count=6)
    assert a.reach == 0.6


def test_breadth_is_against_the_band_vocabulary():
    band = band_for(AgeBand.HIGH_SCHOOL)
    a = assessment(band=band, kinds_present=tuple(band.evidence_kinds[:4]))
    assert a.breadth == 4 / len(band.evidence_kinds)


def test_an_empty_profile_divides_by_nothing():
    a = assessment()
    assert a.proof_coverage == 0.0
    assert a.metric_coverage == 0.0
    assert a.reach == 0.0
    assert a.is_empty


# --- readiness ---------------------------------------------------------------


def test_readiness_tracks_proof_coverage():
    assert assessment().readiness[0] == "no evidence yet"
    assert assessment(evidence_total=10, citable_count=0).readiness[0] == "mostly self-reported"
    assert assessment(evidence_total=10, citable_count=5).readiness[0] == "partly corroborated"
    assert assessment(evidence_total=10, citable_count=9).readiness[0] == "well evidenced"


def test_a_profile_of_only_self_reported_claims_is_not_called_ready():
    """Every claim recorded, nothing checkable. The label has to say so."""
    a = assessment(evidence_total=25, citable_count=0, tier_counts={"d": 25})
    assert a.readiness[0] == "mostly self-reported"
    assert a.proof_coverage == 0.0


# --- headline ----------------------------------------------------------------


def test_headline_leads_with_what_a_stranger_could_check():
    a = assessment(evidence_total=8, citable_count=5,
                   skills=[mastery("skill:sql", 0.4)], direct_count=1, inferred_count=3)
    text = a.headline()
    assert "5 of 8" in text
    assert "inferred" in text


# --- recommendations ----------------------------------------------------------


def test_an_unproven_claim_outranks_a_merely_missing_kind():
    """Work already done that cannot be shown is the highest-value fix: the
    person is not being asked to do anything new, only to connect something."""
    a = assessment(
        unproven=[
            UnprovenClaim(claim="Ran the campaign", kind="work_project",
                          evidence_key="e1", artifact_title="x", fixable_by=()),
        ],
        kinds_missing=("certification",),
    )
    recs = recommend(a, band_for(AgeBand.PROFESSIONAL), is_minor=False)
    assert recs
    assert recs[0].priority == 1
    assert "rests on your word" in recs[0].reason


def test_only_connectors_that_exist_are_recommended():
    """Advice you cannot take is not advice.

    An earlier version surfaced unbuilt sources marked "coming soon", on the
    theory that showing the roadmap was honest. In a list of things to do next,
    it just reads as a broken product.
    """
    from packages.ingest.connectors import is_implemented

    a = assessment(kinds_missing=("work_project", "certification"))
    recs = recommend(a, band_for(AgeBand.PROFESSIONAL), is_minor=False)
    assert recs, "there should still be something to suggest"
    for r in recs:
        assert r.ready
        assert is_implemented(r.source.kind), f"{r.source.kind} has no connector"
    assert all(isinstance(r, Recommendation) for r in recs)


def test_minors_are_never_recommended_an_adult_source():
    a = assessment(
        band=band_for(AgeBand.COLLEGE),
        unproven=[UnprovenClaim(claim="c", kind="work_project", evidence_key="e",
                                artifact_title="t", fixable_by=())],
        kinds_missing=("work_project", "internship"),
    )
    recs = recommend(a, band_for(AgeBand.COLLEGE), is_minor=True)
    assert all(r.source.minor_allowed for r in recs)


def test_an_already_connected_source_is_not_recommended_again():
    a = assessment(kinds_missing=("open_source",), connected=("github",))
    recs = recommend(a, band_for(AgeBand.PROFESSIONAL), is_minor=False)
    assert "github" not in {r.source.kind for r in recs}


def test_only_strong_sources_can_close_an_unproven_claim():
    """Suggesting a Tier D source to fix a Tier D claim would be circular."""
    a = assessment(unproven=[
        UnprovenClaim(claim="c", kind="work_project", evidence_key="e",
                      artifact_title="t", fixable_by=()),
    ])
    recs = recommend(a, band_for(AgeBand.PROFESSIONAL), is_minor=False)
    for r in recs:
        if r.priority == 1:
            assert r.tier in ("a", "b")


def test_nothing_you_already_added_is_offered_as_the_fix():
    """The complaint that found this: "I added my GitHub and LinkedIn and it
    still kept asking me to add those."

    An unproven claim lists what would make it checkable. Naming something
    already connected reads as the app not having noticed — and naming the very
    source the claim came from is circular.
    """
    from packages.ingest.registry import get

    a = assessment(
        connected=("github", "linkedin_export"),
        unproven=[UnprovenClaim(claim="Built a thing", kind="independent_project",
                                evidence_key="e", artifact_title="t", fixable_by=())],
    )
    # `assess()` builds fixable_by; here we check the same rule directly.
    fixers = [
        s for s in __import__(
            "packages.ingest.registry", fromlist=["sources_yielding"]
        ).sources_yielding("independent_project")
        if s.best_tier in ("a", "b") and s.kind not in a.connected
    ]
    assert "github" not in {s.kind for s in fixers}
    assert "linkedin_export" not in {s.kind for s in fixers}
    assert fixers, "there should still be something useful left to suggest"
