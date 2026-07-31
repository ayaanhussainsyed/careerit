"""The "You" page — what onboarding produced, and the graph it built.

One page rather than four, because "where is my stuff" should have one answer.
Everything a person told us, everything we read, everything we worked out, and a
picture of how those connect.
"""
import json
import logging
import queue
import threading

from flask import (
    Response, jsonify, redirect, render_template, request, stream_with_context, url_for,
)

from app.common.decorators import api_login_required, onboarding_required
from app.services.tenant import current_tenant, request_bundle
from app.you import bp
from packages.graph.viz import graph_for
from packages.inference import compare as compare_mod
from packages.inference import field as field_mod
from packages.inference import hops, identity
from packages.ingest import store as ingest_store
from packages.ingest.assess import assess
from packages.ingest.profiles import AgeBand, Goal, band_for
from packages.ingest.registry import get as get_source

logger = logging.getLogger(__name__)

GOAL_LABEL = {
    Goal.DISCOVER: "Working out what I'm good at",
    Goal.ADMISSIONS: "Applying to a university or programme",
    Goal.INTERNSHIP: "Looking for an internship",
    Goal.FIRST_JOB: "Looking for a first job",
    Goal.JOB_CHANGE: "Moving to a different company",
    Goal.PROMOTION: "Going for a promotion",
    Goal.PIVOT: "Changing field",
}


@bp.route("/you")
@onboarding_required
def index():
    tenant_id = current_tenant()
    bundle = request_bundle()
    a = assess(tenant_id, bundle=bundle)
    profile = a.profile or {}

    sources = []
    for kind, connection in (a.connections or {}).items():
        try:
            label = get_source(kind).label
        except KeyError:
            label = kind
        sources.append({
            "label": label,
            "status": connection.get("status"),
            "account": connection.get("account_label"),
            "at": connection.get("connected_at"),
        })

    return render_template(
        "you/index.html",
        a=a,
        profile=profile,
        band=band_for(profile.get("age_band") or AgeBand.PROFESSIONAL.value),
        goal_label=GOAL_LABEL.get(a.goal, a.goal.value.replace("_", " ")),
        sources=sorted(sources, key=lambda s: s["label"]),
        direct=[m for m in a.skills if not m.is_inferred][:8],
        inferred=[m for m in a.skills if m.is_inferred][:8],
        field=_field_for(tenant_id, bundle),
        active_run=a.active_run,
    )


def _field_for(tenant_id: str, bundle: dict) -> dict:
    """The profession the graph implies, for the banner and the compare form.

    Wrapped because a failure here must not take the page down. The field is a
    derived convenience on a page whose job is to show what was read; an
    adjudication timeout should cost the banner, not everything under it.
    """
    try:
        adjudication = hops.adjudicate(tenant_id)
        shape = None
        if adjudication.credited:
            shape = identity.shape_of(
                adjudication,
                evidence_rows=ingest_store.evidence_rows(tenant_id, limit=None),
            )
        detected = field_mod.detect(
            adjudication, shape=shape, profile=bundle.get("profile") or {}
        )
        return {
            **detected.to_dict(),
            "credited": len(adjudication.credited),
            "proven": sum(1 for c in adjudication.credited if c.proven),
        }
    except Exception:  # noqa: BLE001
        logger.exception("could not work out the field for %s", tenant_id)
        return {"role": "", "basis": "none", "topics": [], "skills": [], "credited": 0}


@bp.route("/you/graph")
@onboarding_required
def graph():
    """The graph on its own, full bleed. Same data, more room."""
    return render_template("you/graph.html", active_run=request_bundle()["active_run"])


@bp.route("/you/graph.json")
@onboarding_required
def graph_data():
    bundle = request_bundle()
    name = (bundle["profile"] or {}).get("display_name") or "You"
    return jsonify(graph_for(current_tenant(), display_name=name.split("@")[0]))


@bp.route("/dashboard")
@onboarding_required
def dashboard_redirect():
    """The old home. One page called You is less to explain than two."""
    return redirect(url_for("you.index"))


# --- comparing two professions ------------------------------------------------


@bp.route("/you/compare")
@onboarding_required
def compare():
    """The comparison, on its own page. The tree needs the room."""
    bundle = request_bundle()
    return render_template(
        "you/compare.html",
        field=_field_for(current_tenant(), bundle),
        target=(request.args.get("q") or "").strip()[:80],
        active_run=bundle["active_run"],
    )


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


@bp.route("/you/compare/run", methods=["POST"])
@api_login_required
def compare_run():
    """Stream one comparison.

    Same shape as `infer.ask`, and for the same reason: this reads a dozen web
    pages and then makes a large model call, which is minutes, and a spinner for
    minutes reads as broken. Every stage line the browser draws is a stage that
    really ran.
    """
    payload = request.get_json(silent=True) or {}
    target = " ".join((payload.get("target") or "").split())[:80]
    if not target:
        return jsonify({"error": "Name a profession to compare against."}), 400

    # Captured while the request context still exists — the generator body runs
    # after it has been torn down.
    tenant_id = current_tenant()
    bundle = request_bundle()

    events: queue.Queue = queue.Queue()
    DONE = object()

    def run() -> None:
        try:
            result = compare_mod.run(
                tenant_id, target, bundle=bundle,
                on_stage=lambda n, d: events.put(("stage", {"name": n, "detail": d})),
            )
            events.put(("result", result.to_dict()))
        except Exception as exc:  # noqa: BLE001
            logger.exception("comparison failed")
            events.put(("error", {"error": str(exc)[:400]}))
        finally:
            events.put((DONE, None))

    threading.Thread(target=run, name="compare", daemon=True).start()

    @stream_with_context
    def stream():
        yield _sse("open", {"target": target})
        while True:
            try:
                name, data = events.get(timeout=10)
            except queue.Empty:
                yield ": keep-alive\n\n"
                continue
            if name is DONE:
                break
            yield _sse(name, data)
        yield _sse("close", {})

    return Response(
        stream(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
