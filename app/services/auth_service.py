"""Authentication service — thin, testable wrapper over Supabase Auth.

Routes talk to this class, never to the Supabase SDK directly. It normalises
SDK responses into plain dicts and raises a single domain error (`AuthError`)
with user-friendly messages. Raw SDK errors are logged for debugging.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from flask import current_app, has_app_context

from app.extensions import get_supabase

logger = logging.getLogger(__name__)


class AuthError(Exception):
    """Raised when an auth operation fails, with a message safe to show a user."""


def _client():
    """Return the Supabase client, converting "unconfigured" into an AuthError.

    A missing SUPABASE_ANON_KEY is an operator mistake, not a user one — but it
    must not reach the browser as a 500. The real reason is always logged; it is
    only shown in the flash when debugging, where seeing it is the whole point.
    """
    try:
        return get_supabase()
    except RuntimeError as exc:
        logger.error("Auth unavailable — %s", exc)
        debugging = has_app_context() and current_app.debug
        raise AuthError(
            str(exc)
            if debugging
            else "Sign-in is temporarily unavailable. Please try again shortly."
        ) from exc


@dataclass
class AuthResult:
    user: dict
    # `session` is None when the account was created but e-mail confirmation is
    # still pending (i.e. Supabase "Confirm email" is enabled).
    session: dict | None


class AuthService:
    @staticmethod
    def sign_up(email: str, password: str) -> AuthResult:
        client = _client()
        try:
            res = client.auth.sign_up({"email": email, "password": password})
        except Exception as exc:  # noqa: BLE001 - map any SDK error to a friendly one
            logger.warning("Supabase sign_up failed: %r", exc)
            raise AuthError(_friendly(exc)) from exc

        if res.user is None:
            raise AuthError("Could not create your account. Please try again.")
        return AuthResult(user=_user_dict(res.user), session=_session_dict(res.session))

    @staticmethod
    def sign_in(email: str, password: str) -> AuthResult:
        client = _client()
        try:
            res = client.auth.sign_in_with_password(
                {"email": email, "password": password}
            )
        except Exception as exc:  # noqa: BLE001
            # A backend fault is not a credential problem. Reporting a 5xx as
            # "invalid password" sends users to reset a password that works and
            # hides a real outage, so it gets its own branch and a louder log.
            if _is_backend_failure(exc):
                logger.error("Supabase sign_in backend failure: %r", exc)
                raise AuthError(
                    "Sign-in is temporarily unavailable. Please try again shortly."
                ) from exc

            logger.info("Supabase sign_in failed: %r", exc)
            # "Not confirmed" has to be distinguishable from "wrong password":
            # collapsing them sends a legitimate user hunting for a credential
            # problem that doesn't exist. This does reveal that the account
            # exists — an acceptable trade, since sign-up already reveals that
            # by rejecting duplicates, and the alternative is a dead end.
            if _is_unconfirmed_email(exc):
                raise AuthError(
                    "This email hasn't been confirmed yet. Check your inbox for "
                    "the confirmation link, then sign in."
                ) from exc
            # Otherwise don't leak which of email/password was wrong.
            raise AuthError("Invalid email or password.") from exc

        if res.session is None or res.user is None:
            raise AuthError("Invalid email or password.")
        return AuthResult(user=_user_dict(res.user), session=_session_dict(res.session))

    @staticmethod
    def sign_out() -> None:
        try:
            get_supabase().auth.sign_out()
        except Exception:  # noqa: BLE001 - best-effort; Flask session is cleared regardless
            pass


# --- helpers -----------------------------------------------------------------


def _user_dict(user) -> dict:
    return {"id": user.id, "email": user.email}


def _session_dict(session) -> dict | None:
    if session is None:
        return None
    return {
        "access_token": session.access_token,
        "refresh_token": session.refresh_token,
    }


def _is_backend_failure(exc: Exception) -> bool:
    """True when the auth backend itself failed, rather than rejecting the user.

    GoTrue returns 500 `unexpected_failure` for its own faults — e.g. "Database
    error querying schema". Those must never be reported as bad credentials.
    """
    status = getattr(exc, "status", None)
    if isinstance(status, int) and status >= 500:
        return True
    code = (getattr(exc, "code", "") or "").lower()
    return code in {"unexpected_failure", "service_unavailable", "internal_server_error"}


def _is_unconfirmed_email(exc: Exception) -> bool:
    """True when Supabase rejected the sign-in because the email is unconfirmed.

    Matches on both the error code and the message: the code is the reliable
    signal, the message is the fallback for SDK versions that omit it.
    """
    code = (getattr(exc, "code", "") or "").lower()
    msg = str(getattr(exc, "message", "") or exc).lower()
    return "email_not_confirmed" in code or ("email" in msg and "not confirmed" in msg)


def _friendly(exc: Exception) -> str:
    code = (getattr(exc, "code", "") or "").lower()
    msg = str(getattr(exc, "message", "") or exc).lower()

    if "over_email_send_rate_limit" in code or "rate limit" in msg:
        # The shared mailer allows only a handful per hour, so "wait a few
        # minutes" is misleading — it can genuinely be an hour. Point at the fix
        # that removes the limit rather than one that waits it out.
        return (
            "Supabase's built-in email limit was hit — it allows only a few messages "
            "per hour. Turn off Authentication → Sign In / Providers → \"Confirm email\" "
            "in Supabase for instant sign-ups, or create an account locally with "
            "`flask create-user <email>`."
        )
    if ("already" in msg and "registered" in msg) or "user_already_exists" in code:
        return "An account with this email already exists. Try signing in."
    if "password" in msg and ("short" in msg or "least" in msg or "weak" in msg):
        return "Please choose a stronger password (at least 6 characters)."
    if "email" in msg and ("invalid" in msg or "valid" in msg):
        return "That doesn't look like a valid email address."
    if "signup_disabled" in code or ("signup" in msg and ("disabled" in msg or "not allowed" in msg)):
        return "Sign-ups are disabled for this project. Enable them in Supabase Auth settings."
    return "Something went wrong creating your account. Please try again."
