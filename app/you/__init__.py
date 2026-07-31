"""You: everything the system believes about one person, in one place."""
from flask import Blueprint

bp = Blueprint("you", __name__, template_folder="../templates/you")

from app.you import routes  # noqa: E402,F401
