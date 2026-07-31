"""An unconfigured Supabase backend must degrade, not 500.

This is the regression test for the RuntimeError that reached the browser when
`.env` was missing SUPABASE_ANON_KEY: `get_supabase()` raised, the route only
caught `AuthError`, and the user got a stack trace instead of a message.
"""
import pytest

from app import extensions
from app.services.auth_service import AuthError, AuthService


def _build_unconfigured(monkeypatch, config_name, *, debug):
    """Build an app whose Supabase config is absent, whatever `.env` holds.

    Blanking the *config* (not the module-level client) is what makes this
    honest: `create_app` runs `init_supabase`, so patching the client first is
    pointless once real credentials exist in `.env` — it just gets overwritten,
    and the test then talks to real Supabase.
    """
    from app import create_app
    from config import get_config

    cfg = get_config(config_name)
    monkeypatch.setattr(cfg, "SUPABASE_URL", "", raising=False)
    monkeypatch.setattr(cfg, "SUPABASE_ANON_KEY", "", raising=False)
    monkeypatch.setattr(cfg, "SECRET_KEY", "testing-only", raising=False)

    app = create_app(config_name)
    app.config.update(DEBUG=debug)
    assert extensions._supabase is None, "fixture failed: a live client was built"
    return app


@pytest.fixture
def debug_app(monkeypatch):
    """A debug app — the flash should carry the operator-facing detail."""
    return _build_unconfigured(monkeypatch, "development", debug=True)


@pytest.fixture
def quiet_app(monkeypatch):
    """A deployed-style app — the flash should stay generic."""
    return _build_unconfigured(monkeypatch, "testing", debug=False)


# --- service layer -----------------------------------------------------------


def test_sign_in_raises_autherror_not_runtimeerror(debug_app):
    with debug_app.app_context():
        with pytest.raises(AuthError):
            AuthService.sign_in("a@b.com", "hunter22")


def test_sign_up_raises_autherror_not_runtimeerror(debug_app):
    with debug_app.app_context():
        with pytest.raises(AuthError):
            AuthService.sign_up("a@b.com", "hunter22")


def test_sign_out_never_raises(debug_app):
    with debug_app.app_context():
        AuthService.sign_out()  # best-effort; the Flask session is cleared regardless


def test_debug_surfaces_the_real_reason(debug_app):
    with debug_app.app_context():
        with pytest.raises(AuthError, match="SUPABASE_ANON_KEY missing"):
            AuthService.sign_in("a@b.com", "hunter22")


def test_non_debug_stays_generic(quiet_app):
    with quiet_app.app_context():
        with pytest.raises(AuthError, match="temporarily unavailable"):
            AuthService.sign_in("a@b.com", "hunter22")
        # The internal detail must not leak to users in a deployed app.
        try:
            AuthService.sign_in("a@b.com", "hunter22")
        except AuthError as exc:
            assert "SUPABASE_ANON_KEY" not in str(exc)


# --- HTTP layer: a flash and a 200, never a 500 ------------------------------


@pytest.mark.parametrize("path", ["/auth/login", "/auth/signup"])
def test_post_renders_error_instead_of_500(debug_app, path):
    client = debug_app.test_client()
    res = client.post(path, data={"email": "a@b.com", "password": "hunter22"})
    assert res.status_code == 200, "an unconfigured backend must not 500"
    assert b"Supabase client is not initialised" in res.data
    assert b"SUPABASE_ANON_KEY" in res.data


@pytest.mark.parametrize("path", ["/auth/login", "/auth/signup"])
def test_pages_still_render_when_unconfigured(debug_app, path):
    """The form itself must stay reachable so the app is inspectable."""
    res = debug_app.test_client().get(path)
    assert res.status_code == 200


def test_landing_still_renders_when_unconfigured(debug_app):
    res = debug_app.test_client().get("/")
    assert res.status_code == 200
    assert b"CareerIT" in res.data


def test_boot_warning_names_the_missing_keys(monkeypatch, caplog):
    """The startup banner must say which vars are missing and where to get them."""
    import logging

    with caplog.at_level(logging.WARNING):
        _build_unconfigured(monkeypatch, "testing", debug=False)
    text = caplog.text
    assert "SUPABASE NOT CONFIGURED" in text
    assert "SUPABASE_ANON_KEY" in text
    assert "Project Settings" in text


def test_no_test_ever_builds_a_live_client(monkeypatch):
    """Guard rail: the unconfigured fixtures must not reach real Supabase.

    One earlier revision did — a test hit the live project and consumed its
    email rate limit. The assert inside the fixture is the real defence; this
    documents why it's there.
    """
    app = _build_unconfigured(monkeypatch, "testing", debug=False)
    with app.app_context():
        assert extensions._supabase is None
