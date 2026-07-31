"""Profile: the skill map, the evidence behind it, and why each claim stands."""
from flask import Blueprint

bp = Blueprint("profile", __name__, template_folder="../templates/profile")

from app.profile import routes  # noqa: E402,F401
