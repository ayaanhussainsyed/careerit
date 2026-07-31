"""Onboarding: the two questions that change everything downstream.

Age band decides vocabulary and which evidence kinds exist; minor status decides
consent requirements and which sources are offered at all. They are separate
axes, and getting either wrong makes the rest of the product wrong politely.
"""
from flask import Blueprint

bp = Blueprint("onboarding", __name__, template_folder="../templates/onboarding")

from app.onboarding import routes  # noqa: E402,F401
