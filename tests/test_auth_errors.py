"""Error mapping in AuthService.

Three failure classes must stay distinguishable, because collapsing them sends
users down the wrong path:

  * bad credentials      -> generic message (must not reveal which field, or
                            whether the account exists)
  * unconfirmed email    -> say so, or the user resets a working password
  * backend 5xx          -> "unavailable", or an outage looks like a bad password

The 5xx case is a real regression test: GoTrue returns 500 "Database error
querying schema" for its own faults, and that was being reported as
"Invalid email or password."
"""
import pytest

from app import extensions
from app.services.auth_service import AuthError, AuthService


class FakeAuthApiError(Exception):
    """Stands in for supabase_auth.errors.AuthApiError (status + code + message)."""

    def __init__(self, message, status=None, code=None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code


class FakeClient:
    """Minimal Supabase client whose auth calls raise a configured error."""

    def __init__(self, error):
        outer = self

        class _Auth:
            def sign_in_with_password(self, _creds):
                raise outer.error

            def sign_up(self, _creds):
                raise outer.error

            def sign_out(self):
                raise outer.error

        self.error = error
        self.auth = _Auth()


@pytest.fixture
def raising(monkeypatch, app):
    """Install a Supabase client that always raises `error`, inside app context."""

    def _install(error):
        monkeypatch.setattr(extensions, "_supabase", FakeClient(error))
        return app.app_context()

    return _install


# --- backend faults ----------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        FakeAuthApiError("Database error querying schema", status=500,
                         code="unexpected_failure"),
        FakeAuthApiError("bad gateway", status=502),
        FakeAuthApiError("overloaded", status=503, code="service_unavailable"),
        FakeAuthApiError("boom", code="unexpected_failure"),
    ],
)
def test_backend_failure_is_not_reported_as_bad_credentials(raising, error):
    with raising(error):
        with pytest.raises(AuthError) as exc:
            AuthService.sign_in("a@b.com", "hunter22")
    msg = str(exc.value).lower()
    assert "temporarily unavailable" in msg
    assert "invalid email or password" not in msg


def test_backend_failure_logs_at_error_level(raising, caplog):
    import logging

    err = FakeAuthApiError("Database error querying schema", status=500,
                           code="unexpected_failure")
    with caplog.at_level(logging.ERROR), raising(err):
        with pytest.raises(AuthError):
            AuthService.sign_in("a@b.com", "hunter22")
    assert "backend failure" in caplog.text


# --- unconfirmed email -------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        FakeAuthApiError("Email not confirmed", status=400,
                         code="email_not_confirmed"),
        FakeAuthApiError("Email not confirmed", status=400),  # code omitted
    ],
)
def test_unconfirmed_email_says_so(raising, error):
    with raising(error):
        with pytest.raises(AuthError) as exc:
            AuthService.sign_in("a@b.com", "hunter22")
    msg = str(exc.value).lower()
    assert "confirm" in msg
    assert "invalid email or password" not in msg


# --- genuine credential failures --------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        FakeAuthApiError("Invalid login credentials", status=400,
                         code="invalid_credentials"),
        FakeAuthApiError("anything else", status=401),
        FakeAuthApiError("no status at all"),
    ],
)
def test_credential_failures_stay_generic(raising, error):
    with raising(error):
        with pytest.raises(AuthError) as exc:
            AuthService.sign_in("a@b.com", "hunter22")
    msg = str(exc.value)
    assert msg == "Invalid email or password."
    # Must not hint at which field was wrong, or whether the account exists.
    for leak in ("password is", "no such user", "not found", "email not registered"):
        assert leak not in msg.lower()


# --- sign_up mapping ---------------------------------------------------------


@pytest.mark.parametrize(
    "error,needle",
    [
        (FakeAuthApiError("User already registered", status=400,
                          code="user_already_exists"), "already exists"),
        (FakeAuthApiError("email rate limit exceeded", status=429,
                          code="over_email_send_rate_limit"), "email limit"),
        (FakeAuthApiError('Email address "x@example.com" is invalid', status=400,
                          code="email_address_invalid"), "valid email"),
        (FakeAuthApiError("Password should be at least 6 characters", status=422),
         "stronger password"),
        (FakeAuthApiError("Signups not allowed", status=422,
                          code="signup_disabled"), "disabled"),
    ],
)
def test_signup_errors_are_actionable(raising, error, needle):
    with raising(error):
        with pytest.raises(AuthError) as exc:
            AuthService.sign_up("a@b.com", "hunter22")
    assert needle in str(exc.value).lower()


def test_sign_out_swallows_everything(raising):
    """Sign-out is best-effort: the Flask session is cleared either way."""
    with raising(FakeAuthApiError("nope", status=500)):
        AuthService.sign_out()
