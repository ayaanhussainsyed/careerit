"""Auth slice: routing, session establishment, guards, and the redirect guard.

`AuthService` is stubbed at `app.auth.routes` — the name the view actually calls
— so nothing here reaches Supabase.
"""
from urllib.parse import parse_qs, urlparse

import pytest

from app.auth import routes
from app.services.auth_service import AuthError, AuthResult


class _StubAuth:
    """Records calls and returns/raises whatever the test configured."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def sign_in(self, email, password):
        self.calls.append(("sign_in", email, password))
        if self.error:
            raise self.error
        return self.result

    def sign_up(self, email, password):
        self.calls.append(("sign_up", email, password))
        if self.error:
            raise self.error
        return self.result

    def sign_out(self):
        self.calls.append(("sign_out",))


@pytest.fixture
def stub(monkeypatch):
    def _install(result=None, error=None):
        s = _StubAuth(result=result, error=error)
        monkeypatch.setattr(routes, "AuthService", s)
        return s

    return _install


# --- landing & guards --------------------------------------------------------


def test_landing_renders_for_anonymous(client):
    res = client.get("/")
    assert res.status_code == 200
    assert b"CareerIT" in res.data
    # The landing is the standalone page, not the app shell.
    assert b'id="grid"' in res.data


def test_root_redirects_signed_in_user_to_you(signed_in):
    res = signed_in.get("/")
    assert res.status_code == 302
    assert res.headers["Location"].endswith("/you")


def test_you_requires_login_and_preserves_target(client):
    res = client.get("/you")
    assert res.status_code == 302
    location = res.headers["Location"]
    assert "/auth/login" in location
    # Werkzeug leaves "/" unencoded in a query value — it's legal there.
    assert parse_qs(urlparse(location).query)["next"] == ["/you"]


def _bundle(profile):
    return {"profile": profile, "stage_counts": {}, "connections": {},
            "runs": [], "active_run": None}


def test_you_sends_a_new_account_to_onboarding(signed_in, monkeypatch):
    """Signing in is not the same as being set up.

    The dashboard reads a profile the moment one exists, so a brand-new account
    has to be diverted rather than rendered against nothing.
    """
    from packages.ingest import store

    monkeypatch.setattr(store, "profile_bundle", lambda tenant_id, **kw: _bundle(None))
    res = signed_in.get("/you")
    assert res.status_code == 302
    assert "/onboarding" in res.headers["Location"]


def test_you_renders_for_an_onboarded_account(signed_in, monkeypatch):
    """Auth's side of the contract: the session reaches the app shell.

    The profile and assessment are stubbed because this file tests
    authentication, not ingestion — and because the offline suite must stay
    offline.
    """
    import app.you.routes as you_routes
    from packages.ingest import store
    from packages.ingest.assess import Assessment
    from packages.ingest.profiles import AgeBand, Goal, band_for

    monkeypatch.setattr(store, "profile_bundle", lambda tenant_id, **kw: _bundle({
        "tenant_id": tenant_id, "age_band": "professional", "goal": "discover",
        "is_minor": False, "onboarded_at": "2026-07-01T00:00:00Z",
    }))
    monkeypatch.setattr(you_routes, "assess", lambda tenant_id, **kw: Assessment(
        tenant_id=tenant_id, band=band_for(AgeBand.PROFESSIONAL), goal=Goal.DISCOVER,
    ))

    res = signed_in.get("/you")
    assert res.status_code == 200
    assert b"ayaan@example.com" in res.data


# --- login -------------------------------------------------------------------


def test_login_page_renders(client):
    res = client.get("/auth/login")
    assert res.status_code == 200
    assert b"Welcome back" in res.data


def test_login_rejects_blank_fields_without_calling_the_service(client, stub):
    s = stub()
    res = client.post("/auth/login", data={"email": "", "password": ""})
    assert res.status_code == 200
    assert b"Email and password are required." in res.data
    assert s.calls == []


def test_login_success_establishes_session(client, stub, auth_result):
    stub(result=auth_result)
    res = client.post(
        "/auth/login", data={"email": "ayaan@example.com", "password": "hunter22"}
    )
    assert res.status_code == 302
    assert res.headers["Location"].endswith("/you")
    with client.session_transaction() as sess:
        assert sess["user"]["email"] == "ayaan@example.com"
        assert sess["access_token"] == "access-1"


def test_login_failure_shows_generic_message(client, stub):
    stub(error=AuthError("Invalid email or password."))
    res = client.post(
        "/auth/login", data={"email": "ayaan@example.com", "password": "wrong"}
    )
    assert res.status_code == 200
    assert b"Invalid email or password." in res.data
    with client.session_transaction() as sess:
        assert "user" not in sess


def test_login_page_redirects_when_already_signed_in(signed_in):
    res = signed_in.get("/auth/login")
    assert res.status_code == 302
    assert res.headers["Location"].endswith("/you")


# --- the `next` redirect guard ----------------------------------------------


def test_login_honours_relative_next(client, stub, auth_result):
    stub(result=auth_result)
    res = client.post(
        "/auth/login?next=/sources",
        data={"email": "a@b.com", "password": "hunter22"},
    )
    assert res.status_code == 302
    assert res.headers["Location"].endswith("/sources")


@pytest.mark.parametrize(
    "hostile",
    [
        "https://evil.example.com",
        "//evil.example.com",
        "http://evil.example.com/path",
        "javascript:alert(1)",
        "dashboard",  # not absolute-path relative
    ],
)
def test_login_ignores_offsite_next(client, stub, auth_result, hostile):
    stub(result=auth_result)
    res = client.post(
        "/auth/login",
        data={"email": "a@b.com", "password": "hunter22", "next": hostile},
    )
    assert res.status_code == 302
    assert res.headers["Location"].endswith("/you")


# --- signup ------------------------------------------------------------------


def test_signup_page_renders(client):
    res = client.get("/auth/signup")
    assert res.status_code == 200
    assert b"Create your account" in res.data


def test_signup_rejects_short_password_before_calling_the_service(client, stub):
    s = stub()
    res = client.post("/auth/signup", data={"email": "a@b.com", "password": "abc"})
    assert res.status_code == 200
    assert b"at least 6 characters" in res.data
    assert s.calls == []


def test_signup_with_session_logs_straight_in(client, stub, auth_result):
    stub(result=auth_result)
    res = client.post("/auth/signup", data={"email": "a@b.com", "password": "hunter22"})
    assert res.status_code == 302
    assert res.headers["Location"].endswith("/you")
    with client.session_transaction() as sess:
        assert sess["user"]["id"] == "user-1"


def test_signup_pending_confirmation_redirects_to_login(client, stub):
    stub(result=AuthResult(user={"id": "u", "email": "a@b.com"}, session=None))
    res = client.post("/auth/signup", data={"email": "a@b.com", "password": "hunter22"})
    assert res.status_code == 302
    assert "/auth/login" in res.headers["Location"]
    with client.session_transaction() as sess:
        assert "user" not in sess


def test_signup_surfaces_service_error(client, stub):
    stub(error=AuthError("An account with this email already exists. Try signing in."))
    res = client.post("/auth/signup", data={"email": "a@b.com", "password": "hunter22"})
    assert res.status_code == 200
    assert b"already exists" in res.data


# --- logout ------------------------------------------------------------------


def test_logout_clears_session(signed_in, stub):
    s = stub()
    res = signed_in.post("/auth/logout")
    assert res.status_code == 302
    assert "/auth/login" in res.headers["Location"]
    assert ("sign_out",) in s.calls
    with signed_in.session_transaction() as sess:
        assert "user" not in sess
        assert "access_token" not in sess


def test_logout_is_post_only(client):
    assert client.get("/auth/logout").status_code == 405
