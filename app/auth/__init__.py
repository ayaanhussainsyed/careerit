"""Auth blueprint: sign-up, sign-in, sign-out."""
from flask import Blueprint

bp = Blueprint("auth", __name__, template_folder="../templates/auth")

from app.auth import routes  # noqa: E402,F401  (attach routes to bp)
