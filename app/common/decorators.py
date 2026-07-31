"""Reusable view decorators."""
from functools import wraps

from flask import flash, jsonify, redirect, request, session, url_for


def login_required(view):
    """Redirect anonymous users to the sign-in page, preserving their target."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user"):
            flash("Please sign in to continue.", "error")
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def api_login_required(view):
    """JSON-API variant: 401 instead of a redirect (fetch can't follow to HTML)."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user"):
            return jsonify({"error": "Not signed in."}), 401
        return view(*args, **kwargs)

    return wrapped


def onboarding_required(view):
    """Send un-onboarded users to answer the two questions first.

    Not politeness: `age_band` decides which evidence kinds exist and `is_minor`
    decides which sources may be offered at all. A connect page rendered before
    those are known would either offer a child an adult's sources or refuse an
    adult their own, and both are worse than one extra screen.
    """

    @wraps(view)
    def wrapped(*args, **kwargs):
        from app.services.tenant import current_profile, is_onboarded

        if not session.get("user"):
            flash("Please sign in to continue.", "error")
            return redirect(url_for("auth.login", next=request.path))
        if not is_onboarded(current_profile()):
            return redirect(url_for("onboarding.index", next=request.path))
        return view(*args, **kwargs)

    return wrapped
