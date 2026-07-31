"""The ingestion routes, with the database stubbed out.

Guards only — the happy path is covered end to end against the live database.
What matters here is that the two gates hold: nobody reaches a connect page
without a profile, and nothing is read without a consent event. Both are cheap
to test and expensive to get wrong.
"""
from types import SimpleNamespace

import pytest

from app.services import runner
from packages.ingest import store


def bundle(profile: dict | None) -> dict:
    """The single query every signed-in page starts from."""
    return {
        "profile": profile, "stage_counts": {}, "connections": {},
        "runs": [], "active_run": None,
    }


def profile_row(**overrides) -> dict:
    row = {
        "tenant_id": "t", "age_band": "professional", "goal": "job_change",
        "is_minor": False, "birth_year": 1994, "jurisdiction": "GB",
        "onboarded_at": "2026-07-01T00:00:00Z", "display_name": None,
        "domain_hint": None,
    }
    row.update(overrides)
    return row


@pytest.fixture
def onboarded(monkeypatch, signed_in):
    """A signed-in user with a completed profile."""
    monkeypatch.setattr(
        store, "profile_bundle",
        lambda tenant_id, **kw: bundle(profile_row(tenant_id=tenant_id)),
    )
    return signed_in


@pytest.fixture
def sources_page(monkeypatch, onboarded):
    """The sources page with its two database reads stubbed out.

    The offline suite refuses to open a connection, and this page does more than
    read the profile bundle: it assesses the evidence and lists what was
    skipped. Both are stubbed empty because these tests are about the controls
    on the page, not about what is on it.
    """
    from app.sources import routes as sources_routes

    monkeypatch.setattr(
        sources_routes, "assess",
        lambda tenant_id, **kw: SimpleNamespace(
            evidence=[], citable_count=0, unproven=[],
        ),
    )
    monkeypatch.setattr(store, "dropped_artifacts", lambda tenant_id, **kw: [])
    # Reads source_connection. Tests that care about it set their own.
    monkeypatch.setattr(runner, "refreshable", lambda tenant_id: [])
    return onboarded


@pytest.fixture
def unonboarded(monkeypatch, signed_in):
    monkeypatch.setattr(store, "profile_bundle", lambda tenant_id, **kw: bundle(None))
    return signed_in


# --- authentication ----------------------------------------------------------


@pytest.mark.parametrize("path", [
    "/sources", "/sources/notes", "/profile", "/evidence", "/onboarding", "/privacy",
])
def test_every_ingestion_page_requires_sign_in(client, path):
    response = client.get(path)
    assert response.status_code == 302
    assert "/auth/login" in response.headers["Location"]


def test_the_sign_in_redirect_preserves_where_you_were_going(client):
    response = client.get("/sources")
    assert "next=/sources" in response.headers["Location"]


# --- the onboarding gate -----------------------------------------------------


@pytest.mark.parametrize("path", ["/sources", "/profile", "/evidence", "/dashboard"])
def test_an_un_onboarded_user_is_sent_to_onboarding(unonboarded, path):
    """Not politeness. `age_band` decides which evidence kinds exist and
    `is_minor` decides which sources may be offered at all — a connect page
    rendered before those are known offers the wrong thing to somebody."""
    response = unonboarded.get(path)
    assert response.status_code == 302
    assert "/onboarding" in response.headers["Location"]


def test_onboarding_starts_at_the_first_question(unonboarded):
    response = unonboarded.get("/onboarding")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/onboarding/stage")
    assert unonboarded.get("/onboarding/stage").status_code == 200


def test_you_cannot_skip_ahead_to_a_later_question(unonboarded):
    """A bookmarked last step would otherwise save a profile with no stage."""
    assert unonboarded.get("/onboarding/goal").headers["Location"].endswith("/stage")
    assert unonboarded.get("/onboarding/about").headers["Location"].endswith("/goal")


def test_nothing_is_written_until_the_last_question(unonboarded, monkeypatch):
    """Answers live in the session so Back genuinely goes back."""
    monkeypatch.setattr(store, "upsert_profile", lambda *a, **k: pytest.fail(
        "a profile was written before the flow finished"
    ))
    unonboarded.post("/onboarding/stage", data={"age_band": "college"})
    unonboarded.post("/onboarding/goal", data={"goal": "internship"})


def test_onboarding_rejects_an_unknown_band(unonboarded):
    response = unonboarded.post("/onboarding/stage", data={"age_band": "wizard"},
                                follow_redirects=True)
    assert b"Pick the one that fits" in response.data


def test_onboarding_rejects_an_impossible_birth_year(unonboarded, monkeypatch):
    monkeypatch.setattr(store, "upsert_profile", lambda *a, **k: pytest.fail(
        "a bad year must not reach the database"
    ))
    unonboarded.post("/onboarding/stage", data={"age_band": "college"})
    unonboarded.post("/onboarding/goal", data={"goal": "internship"})
    response = unonboarded.post("/onboarding/about", data={"birth_year": "3050"},
                                follow_redirects=True)
    # Jinja escapes the apostrophe, so match the part that cannot move.
    assert b"look right" in response.data


def test_onboarding_records_minor_status_from_the_year(unonboarded, monkeypatch):
    captured = {}
    monkeypatch.setattr(store, "upsert_profile",
                        lambda tenant_id, **kw: captured.update(kw) or {})

    unonboarded.post("/onboarding/stage", data={"age_band": "college"})
    unonboarded.post("/onboarding/goal", data={"goal": "internship"})
    unonboarded.post("/onboarding/about",
                     data={"birth_year": "2010", "jurisdiction": "DE"})

    assert captured["age_band"] == "college"
    assert captured["goal"] == "internship"
    assert captured["is_minor"] is True
    assert captured["jurisdiction"] == "DE"


def test_the_last_question_can_be_skipped(unonboarded, monkeypatch):
    """Neither field is needed for the app to work, so neither may block it."""
    captured = {}
    monkeypatch.setattr(store, "upsert_profile",
                        lambda tenant_id, **kw: captured.update(kw) or {})

    unonboarded.post("/onboarding/stage", data={"age_band": "professional"})
    unonboarded.post("/onboarding/goal", data={"goal": "job_change"})
    response = unonboarded.post("/onboarding/about", data={"skip": "1"})

    assert response.status_code == 302
    assert captured["birth_year"] is None
    assert captured["is_minor"] is False, "an adult band with no year is an adult"


# --- the consent gate --------------------------------------------------------


def test_connecting_without_consent_reads_nothing(onboarded, monkeypatch):
    monkeypatch.setattr(
        "app.services.runner.launch",
        lambda *a, **k: pytest.fail("a run must not start without consent"),
    )
    monkeypatch.setattr(store, "record_consent", lambda *a, **k: pytest.fail(
        "nothing should be recorded either"
    ))
    response = onboarded.post("/sources/notes", data={"text": "x" * 400})
    assert b"Tick the box" in response.data


def test_consent_is_recorded_before_the_run_starts(onboarded, monkeypatch):
    order = []
    monkeypatch.setattr(store, "record_consent",
                        lambda *a, **k: order.append("consent") or 1)
    monkeypatch.setattr(store, "set_connection", lambda *a, **k: {})
    monkeypatch.setattr("app.services.runner.launch",
                        lambda *a, **k: order.append("run") or "run-1")

    response = onboarded.post("/sources/notes",
                              data={"text": "x" * 400, "consent": "1"})
    assert order == ["consent", "run"], "consent must precede any reading"
    assert "/runs/run-1" in response.headers["Location"]


# --- source gating -----------------------------------------------------------


def test_a_source_with_no_connector_does_not_render_a_form(onboarded):
    """Asserted on the redirect, not the page it lands on.

    Following it would render /sources, which reads the graph — and the offline
    guard rightly refuses that. What this test is actually about is that the
    form never appears.
    """
    response = onboarded.get("/sources/slack")
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/sources")
    with onboarded.session_transaction() as sess:
        assert any("isn't ready" in m for _, m in sess["_flashes"])


def test_an_unknown_source_is_a_404(onboarded):
    assert onboarded.get("/sources/dropbox").status_code == 404


def test_a_minor_cannot_reach_an_adult_only_source(monkeypatch, signed_in):
    monkeypatch.setattr(store, "profile_bundle", lambda tenant_id, **kw: bundle(
        profile_row(tenant_id=tenant_id, age_band="college", goal="internship",
                    is_minor=True, birth_year=2010, jurisdiction="US")
    ))
    response = signed_in.get("/sources/notion")
    assert response.status_code == 302
    with signed_in.session_transaction() as sess:
        assert any("isn't available" in m for _, m in sess["_flashes"])


# --- run visibility ----------------------------------------------------------


def test_you_cannot_read_someone_elses_run(onboarded, monkeypatch):
    monkeypatch.setattr(store, "get_run", lambda run_id: {
        "id": run_id, "tenant_id": "some-other-user", "state": "done",
    })
    assert onboarded.get("/runs/abc").status_code == 404
    assert onboarded.get("/runs/abc/status").status_code == 404


def test_a_missing_run_is_a_404_not_a_crash(onboarded, monkeypatch):
    monkeypatch.setattr(store, "get_run", lambda run_id: None)
    assert onboarded.get("/runs/abc").status_code == 404


# --- the guardian message ----------------------------------------------------


def test_a_minor_is_not_warned_about_a_gate_that_does_not_apply(unonboarded, monkeypatch):
    """None of the built connectors requires a guardian.

    The first version told anyone below the consent age that "a parent or
    guardian will need to approve each source before anything is read" — which
    reads as a wall and, for every source they can actually use, is untrue. A
    fifteen-year-old was being asked to fetch a parent in order to paste a note
    about their robotics club.
    """
    monkeypatch.setattr(store, "upsert_profile", lambda tenant_id, **kw: {})
    unonboarded.post("/onboarding/stage", data={"age_band": "high_school"})
    unonboarded.post("/onboarding/goal", data={"goal": "admissions"})
    response = unonboarded.post(
        "/onboarding/about", data={"birth_year": "2011", "jurisdiction": "DE"},
        follow_redirects=True,
    )

    body = response.data.decode()
    assert "Show us something you did" in body, "should land on the connect step"
    assert "will need to approve each source" not in body


def test_a_minor_reaches_every_connector_meant_for_them(unonboarded):
    """The gating must not cost a student the paths that make the app usable.

    `social_export` is deliberately not among them: a minor's Instagram archive
    is exactly the data a career product has no business holding.
    """
    from packages.ingest.connectors import implemented, is_implemented
    from packages.ingest.registry import available_for, get

    expected = {k for k in implemented() if get(k).minor_allowed}
    for band in ("high_school", "college"):
        offered = {
            s.kind for s in available_for(band, is_minor=True) if is_implemented(s.kind)
        }
        assert offered == expected, f"{band} minors lost a working connector"
    assert not get("social_export").minor_allowed


# --- keeping up with the person ----------------------------------------------


class TestRefresh:
    """A profile is a moving thing. Re-reading the live sources is how it keeps
    up, and it has to be honest about which sources those are."""

    def test_the_page_offers_a_refresh_when_something_is_live(self, monkeypatch, sources_page):
        monkeypatch.setattr(
            runner, "refreshable",
            lambda tenant_id: [("github", {"username": "ayaan"})],
        )
        body = sources_page.get("/sources").get_data(as_text=True)
        assert "Check for anything new" in body
        assert "GitHub" in body

    def test_nothing_live_means_no_refresh_control(self, monkeypatch, sources_page):
        """Rather than a button that appears to work and does nothing."""
        monkeypatch.setattr(runner, "refreshable", lambda tenant_id: [])
        assert "Check for anything new" not in sources_page.get("/sources").get_data(as_text=True)

    def test_refreshing_with_nothing_live_says_why(self, monkeypatch, sources_page):
        monkeypatch.setattr(runner, "refresh", lambda tenant_id, kinds=None: [])
        response = sources_page.post("/sources/refresh", follow_redirects=True)
        assert "Nothing to check yet" in response.get_data(as_text=True)

    def test_one_source_goes_straight_to_its_run(self, monkeypatch, onboarded):
        monkeypatch.setattr(runner, "refresh", lambda tenant_id, kinds=None: ["run-1"])
        response = onboarded.post("/sources/refresh")
        assert response.headers["Location"].endswith("/runs/run-1")

    def test_a_named_source_only_refreshes_that_one(self, monkeypatch, onboarded):
        seen = {}
        monkeypatch.setattr(
            runner, "refresh",
            lambda tenant_id, kinds=None: seen.setdefault("kinds", kinds) or ["r"],
        )
        onboarded.post("/sources/refresh", data={"kind": "github"})
        assert seen["kinds"] == ["github"]


class TestConnectAnything:
    """Naming a platform we have no integration with is not a feature request.

    Every platform operating under GDPR or CCPA has to hand a person their own
    data, and the generic archive connector already reads whatever comes back —
    so the useful answer is the address, not a waiting list.
    """

    def test_a_known_platform_leads_to_its_export_page(self, onboarded):
        response = onboarded.post(
            "/sources/anything", data={"platform": "instagram"}, follow_redirects=True
        )
        body = response.get_data(as_text=True)
        assert "accountscenter.instagram.com" in body

    @pytest.mark.parametrize("typed,expected", [
        ("Instagram", "instagram.com"),
        ("  tiktok ", "tiktok.com"),
        ("X", "x.com"),
        ("strava", "strava.com"),
    ])
    def test_it_is_forgiving_about_how_the_name_is_typed(self, typed, expected, onboarded):
        response = onboarded.post(
            "/sources/anything", data={"platform": typed}, follow_redirects=True
        )
        assert expected in response.get_data(as_text=True)

    def test_an_unknown_platform_still_gets_a_real_answer(self, onboarded):
        """Not "we'll add it soon" — where to look on any platform."""
        response = onboarded.post(
            "/sources/anything", data={"platform": "Letterboxd"}, follow_redirects=True
        )
        body = response.get_data(as_text=True)
        assert "Letterboxd" in body
        assert "download your data" in body

    def test_an_empty_ask_just_goes_back(self, onboarded):
        response = onboarded.post("/sources/anything", data={"platform": "  "})
        assert response.headers["Location"].endswith("/sources")

    def test_the_hint_does_not_survive_into_a_later_upload(self, onboarded):
        """It belongs to the one journey that asked for it. Left in the session
        it would resurrect somebody's Instagram instructions the next time they
        came to upload a transcript."""
        onboarded.post("/sources/anything", data={"platform": "instagram"})
        onboarded.get("/sources/archive_upload")                 # consumes it
        again = onboarded.get("/sources/archive_upload").get_data(as_text=True)
        assert "accountscenter.instagram.com" not in again
