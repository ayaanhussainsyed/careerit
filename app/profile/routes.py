"""Where a skill came from.

The only page left in this blueprint. Skills live on You and the claims behind
them live on Sources; what neither can show inline is the chain — this skill,
because of that claim, because of this thing you gave us.

It is also the page no competing product can render, since it needs a traversal
back through implication edges to a real artifact.
"""
from flask import abort, redirect, render_template, url_for

from app.common.decorators import onboarding_required
from app.profile import bp
from app.services.tenant import current_tenant, request_bundle
from packages.graph.closure import explain, skill_mastery
from packages.ingest.extract import skill_meta


@bp.route("/profile")
@bp.route("/evidence")
@onboarding_required
def index():
    """Both folded into other pages. Kept so old links still land somewhere."""
    return redirect(url_for("you.index"))


@bp.route("/skill/<path:skill_key>")
@onboarding_required
def why(skill_key: str):
    if not skill_key.startswith("skill:"):
        abort(404)
    tenant_id = current_tenant()

    rows = explain(tenant_id, skill_key)
    mastery = next(
        (m for m in skill_mastery(tenant_id, include_uncited=True)
         if m.skill_key == skill_key),
        None,
    )
    return render_template(
        "profile/why.html",
        skill_key=skill_key,
        meta=skill_meta(skill_key),
        mastery=mastery,
        # Grouped by distance: zero hops was said outright, anything further was
        # worked out. That split IS the explanation.
        direct=[r for r in rows if r["via_hops"] == 0],
        indirect=[r for r in rows if r["via_hops"] > 0],
        active_run=request_bundle()["active_run"],
    )
