"""Sources: connecting things, and the consent that has to precede reading them."""
from flask import Blueprint

bp = Blueprint("sources", __name__, template_folder="../templates/sources")

from app.sources import routes  # noqa: E402,F401
