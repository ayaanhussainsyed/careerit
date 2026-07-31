"""HTTP layer for authentication.

Thin controllers: validate input, delegate to `AuthService`, translate the
result into a redirect + flash. No business logic lives here.
"""
from urllib.parse import urlparse

from flask import flash, redirect, render_template, request, session, url_for

from app.auth import bp
from app.services.auth_service import AuthError, AuthResult, AuthService

MIN_PASSWORD_LEN = 6


@bp.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user"):
        return redirect(url_for("you.index"))

    if request.method == "POST":
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""

        if not email or not password:
            flash("Email and password are required.", "error")
            return render_template("auth/login.html", email=email)

        try:
            result = AuthService.sign_in(email, password)
        except AuthError as exc:
            flash(str(exc), "error")
            return render_template("auth/login.html", email=email)

        _establish_session(result)
        return redirect(_safe_next() or url_for("you.index"))

    return render_template("auth/login.html", email="")


@bp.route("/signup", methods=["GET", "POST"])
def signup():
    if session.get("user"):
        return redirect(url_for("you.index"))

    if request.method == "POST":
        email = (request.form.get("email") or "").strip()
        password = request.form.get("password") or ""

        if not email or not password:
            flash("Email and password are required.", "error")
            return render_template("auth/signup.html", email=email)
        if len(password) < MIN_PASSWORD_LEN:
            flash(
                f"Password must be at least {MIN_PASSWORD_LEN} characters.", "error"
            )
            return render_template("auth/signup.html", email=email)

        try:
            result = AuthService.sign_up(email, password)
        except AuthError as exc:
            flash(str(exc), "error")
            return render_template("auth/signup.html", email=email)

        # If confirmation is disabled, Supabase returns a session -> log straight in.
        if result.session:
            _establish_session(result)
            return redirect(url_for("you.index"))

        # Otherwise the user must confirm via email before signing in.
        flash("Account created. Check your email to confirm, then sign in.", "success")
        return redirect(url_for("auth.login", email=email))

    return render_template("auth/signup.html", email="")


@bp.route("/logout", methods=["POST"])
def logout():
    AuthService.sign_out()
    session.clear()
    flash("You've been signed out.", "success")
    return redirect(url_for("auth.login"))


# --- helpers -----------------------------------------------------------------


def _establish_session(result: AuthResult) -> None:
    session.clear()
    session["user"] = result.user
    if result.session:
        session["access_token"] = result.session["access_token"]
        session["refresh_token"] = result.session["refresh_token"]
    session.permanent = True


def _safe_next() -> str | None:
    """Return the `next` param only if it's a safe, same-site relative path."""
    target = request.args.get("next") or request.form.get("next")
    if not target:
        return None
    parsed = urlparse(target)
    if (
        parsed.scheme
        or parsed.netloc
        or not target.startswith("/")
        or target.startswith("//")
    ):
        return None
    return target
