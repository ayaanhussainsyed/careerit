"""Skill Inference: ask your own graph what you can do, and make it show you why."""
from flask import Blueprint

bp = Blueprint("infer", __name__, template_folder="../templates/infer")

from app.infer import routes  # noqa: E402,F401
