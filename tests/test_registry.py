"""The source registry.

The load-bearing property is that minor access is an **allow-list**: a newly
added source is unavailable to under-18s until someone explicitly marks it
`minor_allowed`. A deny-list would mean every future source is exposed to
children by default, which is exactly the mistake that gets products fined.
"""
import pytest

from packages.ingest.profiles import AgeBand
from packages.ingest.registry import (
    Access,
    Category,
    Source,
    all_sources,
    available_for,
    get,
    mcp_servers,
    sources_yielding,
    strongest_tier_for,
    suggested_for,
)


# --- registry integrity ------------------------------------------------------


def test_kinds_are_unique():
    kinds = [s.kind for s in all_sources()]
    assert len(kinds) == len(set(kinds))


def test_every_source_is_well_formed():
    for s in all_sources():
        assert s.kind and s.label
        assert s.best_tier in {"a", "b", "c", "d"}
        assert s.bands
        assert s.yields, f"{s.kind} declares no evidence kinds"
        if s.access is Access.MCP:
            assert s.mcp_server, s.kind


def test_get_raises_helpfully_on_unknown():
    with pytest.raises(KeyError, match="Unknown source"):
        get("myspace")


def test_construction_rejects_a_bad_tier():
    with pytest.raises(ValueError, match="best_tier"):
        Source("x", "X", Category.CODE, Access.PUBLIC, "z", True, (AgeBand.COLLEGE,),
               yields=("coursework",))


def test_construction_rejects_mcp_without_a_server():
    with pytest.raises(ValueError, match="mcp_server"):
        Source("x", "X", Category.CODE, Access.MCP, "a", True, (AgeBand.COLLEGE,),
               yields=("coursework",))


def test_construction_rejects_comms_offered_to_minors():
    """A structural guard, not a convention: comms + minors cannot be expressed."""
    with pytest.raises(ValueError, match="never offered to minors"):
        Source("x", "X", Category.COMMS, Access.MCP, "c", True, (AgeBand.COLLEGE,),
               yields=("work_project",), mcp_server="x")


# --- minor gating ------------------------------------------------------------


def test_minors_get_no_comms_sources():
    for band in (AgeBand.HIGH_SCHOOL, AgeBand.COLLEGE):
        got = available_for(band, is_minor=True)
        assert not [s for s in got if s.category is Category.COMMS]


def test_minors_get_no_business_systems():
    got = available_for(AgeBand.COLLEGE, is_minor=True)
    assert not [s for s in got if s.category is Category.BUSINESS]


@pytest.mark.parametrize("kind", ["slack", "gmail", "salesforce", "hubspot", "stripe", "ga4"])
def test_specific_sensitive_sources_are_adult_only(kind):
    assert not get(kind).minor_allowed


def test_minor_access_is_an_allow_list_not_a_deny_list():
    """Every source a minor can reach must be *explicitly* marked."""
    for band in AgeBand:
        for s in available_for(band, is_minor=True):
            assert s.minor_allowed is True, f"{s.kind} reached a minor without opting in"


def test_adults_see_at_least_as_much_as_minors():
    for band in AgeBand:
        minor = {s.kind for s in available_for(band, is_minor=True)}
        adult = {s.kind for s in available_for(band, is_minor=False)}
        assert minor <= adult, band


# --- what each band actually sees -------------------------------------------


def test_high_schooler_gets_school_and_upload_paths():
    kinds = {s.kind for s in available_for(AgeBand.HIGH_SCHOOL, is_minor=True)}
    # A student whose school runs software we don't integrate with must still
    # have a route in — uploads are that route.
    assert "activity_upload" in kinds
    assert "transcript_upload" in kinds
    assert "google_classroom" in kinds
    assert "science_fair" in kinds
    assert "github" in kinds          # plenty of high schoolers write code


def test_high_schooler_does_not_see_workplace_tools():
    kinds = {s.kind for s in available_for(AgeBand.HIGH_SCHOOL, is_minor=True)}
    for workplace in ("linear", "jira", "confluence", "salesforce", "slack"):
        assert workplace not in kinds


def test_professional_sees_systems_of_record():
    kinds = {s.kind for s in available_for(AgeBand.PROFESSIONAL, is_minor=False)}
    assert {"ga4", "salesforce", "hubspot", "licensure"} <= kinds


def test_every_band_has_a_usable_number_of_sources():
    for band in AgeBand:
        got = available_for(band, is_minor=False)
        assert len(got) >= 8, f"{band} only has {len(got)} sources"


def test_opt_in_sources_are_never_suggested():
    for band in AgeBand:
        for s in suggested_for(band, is_minor=False):
            assert s.default_enabled, f"{s.kind} was suggested but is opt-in"
    # And the opt-in ones do exist, so the filter is meaningful.
    assert {"slack", "gmail"} <= {s.kind for s in all_sources() if not s.default_enabled}


# --- tiers ------------------------------------------------------------------


def test_self_reported_resume_is_tier_d():
    assert get("resume_upload").best_tier == "d"


def test_transcripts_and_attestations_are_third_party():
    assert get("transcript_upload").best_tier == "b"
    assert get("attestation_upload").best_tier == "b"


def test_systems_of_record_are_tier_a():
    """Non-technical metrics are only trustworthy from a system the user can't edit."""
    for kind in ("ga4", "hubspot", "salesforce", "stripe"):
        assert get(kind).best_tier == "a"


def test_self_authored_docs_cap_at_tier_c():
    for kind in ("gdrive", "notion", "figma", "confluence"):
        assert get(kind).best_tier == "c"


def test_commits_are_tier_a():
    assert get("github").best_tier == "a"


def test_strongest_tier_prefers_the_best_available_source():
    # 'coursework' is reachable via transcripts (b) and Classroom (c) -> b wins.
    assert strongest_tier_for("coursework") == "a"   # Coursera/edX certs also yield it
    assert strongest_tier_for("volunteering") == "b"  # attestations only


def test_strongest_tier_respects_minor_gating():
    """A minor's best available tier can be worse, and must be reported honestly.

    Adults reach Tier A here through Salesforce or HubSpot, which are adult-only.
    A minor's ceiling is whatever the allow-list leaves them — currently an
    uploaded document at Tier C. The assertion is on the *gap*, not on a fixed
    value: adding a minor-allowed source should be free to raise their ceiling,
    but it must never reach the adult one through a source they cannot use.
    """
    adult = strongest_tier_for("client_delivery", is_minor=False)
    minor = strongest_tier_for("client_delivery", is_minor=True)
    assert adult == "a"                      # Salesforce / HubSpot
    assert minor is not None, "a minor must still have some route to this claim"
    assert minor > adult, "and it must be a weaker one ('a' < 'c')"


def test_sources_yielding_powers_the_fix_it_prompt():
    """'Your claim is unproven — connect one of these' needs this to be non-empty."""
    for kind in ("competition", "portfolio", "certification", "publication"):
        assert sources_yielding(kind), kind


# --- MCP ---------------------------------------------------------------------


def test_mcp_servers_are_deduplicated():
    servers = mcp_servers()
    assert len(servers) == len(set(servers))
    assert "github" in servers
    assert "google_drive" in servers
    # Atlassian backs both Jira and Confluence — one server, two sources.
    assert servers.count("atlassian") == 1
