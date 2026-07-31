"""Sources — one page for everything that comes in.

Adding a source, seeing what was read, and reading what came out of it used to
be three tabs. They are one question with three views, and splitting them meant
nobody could answer "where did that come from" without navigating twice.

The tier model is unchanged underneath; it is simply never shown as a letter.
"""
from __future__ import annotations

from flask import (
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from app.common.decorators import login_required, onboarding_required
from app.services import runner
from app.services.tenant import current_profile, current_tenant, request_bundle
from app.sources import bp
from packages.ingest import store
from packages.graph.wheel import H as WHEEL_H, W as WHEEL_W, layout
from packages.ingest.assess import assess
from packages.ingest.connectors import ConnectorError, is_implemented
from packages.ingest.connectors.archive import classify as classify_archive
from packages.ingest.profiles import AgeBand
from packages.ingest.registry import available_for
from packages.ingest.registry import get as get_source

MAX_UPLOAD_BYTES = 40 * 1024 * 1024

# One line each, in the user's words. The registry's `notes` field is written
# for whoever maintains the tier model; it does not belong on a card someone is
# scanning to decide what to click.
BLURB = {
    "notes": "Just describe something you did. Thirty seconds.",
    "resume_upload": "Your CV. The quickest way to fill this in.",
    "github": "Your repositories. Commits can't be edited after the fact.",
    "document_upload": "A report, plan, deck or notebook. Any profession.",
    "linkedin_export": "Your LinkedIn archive — jobs, projects, recommendations.",
    "archive_upload": "Google Takeout, Notion, Obsidian — any export.",
    "social_export": "Your own archive. Works for private accounts too.",
    "personal_site": "Your site or blog. We read it and follow what's worth reading.",
}

# Fastest first: a new account should reach a filled-in profile soonest.
ORDER = ["notes", "resume_upload", "github", "personal_site", "document_upload",
         "linkedin_export", "archive_upload", "social_export"]


@bp.route("/sources")
@onboarding_required
def index():
    tenant_id = current_tenant()
    bundle = request_bundle()
    profile = bundle["profile"] or {}
    band = AgeBand(profile.get("age_band") or AgeBand.PROFESSIONAL.value)
    is_minor = bool(profile.get("is_minor"))
    connections = bundle["connections"]

    # Only what actually runs. The registry catalogues forty more; a wall of
    # things you cannot click is worse than a short list of things you can.
    offered = [
        s for s in available_for(band, is_minor=is_minor) if is_implemented(s.kind)
    ]
    offered.sort(key=lambda s: ORDER.index(s.kind) if s.kind in ORDER else 99)

    a = assess(tenant_id, bundle=bundle)
    found = a.evidence[:200]

    # How much each source actually contributed, for the diagram.
    per_source: dict[str, int] = {}
    for row in a.evidence:
        kind = row.get("source_kind")
        if kind:
            per_source[kind] = per_source.get(kind, 0) + 1
    spokes = layout([
        {"kind": s.kind, "label": s.label, "found": per_source.get(s.kind, 0),
         "connected": (connections.get(s.kind) or {}).get("status") == "connected"}
        for s in offered
    ])
    for row in found:
        row["source_label"] = _label(row.get("source_kind"))
    skipped = store.dropped_artifacts(tenant_id, limit=40)
    for row in skipped:
        row["source_label"] = _label(row.get("source_kind"))

    live = [kind for kind, _ in runner.refreshable(tenant_id)]

    return render_template(
        "sources/index.html",
        cards=[
            {"source": s, "blurb": BLURB.get(s.kind, ""),
             "connection": connections.get(s.kind)}
            for s in offered
        ],
        live=live,
        live_labels=[_label(k) for k in live],
        a=a,
        spokes=spokes,
        wheel_w=WHEEL_W,
        wheel_h=WHEEL_H,
        connected_count=sum(1 for s in spokes if s.connected),
        found=found,
        skipped=skipped,
        runs=bundle["runs"],
        active_run=bundle["active_run"],
    )


@bp.route("/sources/<kind>", methods=["GET", "POST"])
@onboarding_required
def connect(kind: str):
    tenant_id = current_tenant()
    profile = current_profile() or {}
    is_minor = bool(profile.get("is_minor"))

    try:
        source = get_source(kind)
    except KeyError:
        abort(404)

    band = AgeBand(profile.get("age_band") or AgeBand.PROFESSIONAL.value)
    if source not in available_for(band, is_minor=is_minor):
        flash(f"{source.label} isn't available for your profile.", "error")
        return redirect(url_for("sources.index"))
    if not is_implemented(kind):
        flash(f"{source.label} isn't ready yet. Try a file or a few sentences.", "error")
        return redirect(url_for("sources.index"))

    if request.method == "POST":
        if not request.form.get("consent"):
            flash("Tick the box — nothing is read without it.", "error")
            return _render_connect(source, is_minor)

        guardian_email = (request.form.get("guardian_email") or "").strip()
        if source.requires_guardian and is_minor and not guardian_email:
            flash("A parent or guardian's email is needed for this one.", "error")
            return _render_connect(source, is_minor)

        try:
            config = _build_config(kind)
        except ConnectorError as exc:
            flash(str(exc), "error")
            return _render_connect(source, is_minor)

        # An export gets read by whichever connector recognises what is inside
        # it, not by the page it arrived on. Someone who clicks "any platform"
        # and uploads their Instagram archive must not have their captions read
        # as documents with a history behind them.
        kind = _resolve_archive(kind, config)
        if kind != source.kind:
            source = get_source(kind)
            if is_minor and not source.minor_allowed:
                flash(f"{source.label} isn't available for your profile.", "error")
                return redirect(url_for("sources.index"))

        store.record_consent(
            tenant_id, kind, action="granted",
            purpose=f"Read {source.label} to build my profile.",
            scopes=source.scopes, actor="user",
            guardian_email=guardian_email or None,
            guardian_method="email_declared" if guardian_email else None,
        )
        store.set_connection(tenant_id, kind, status="connected")
        return redirect(url_for("sources.run", run_id=runner.launch(tenant_id, kind, config)))

    return _render_connect(source, is_minor)


def _render_connect(source, is_minor: bool):
    # Popped, not read: the hint belongs to the one journey that asked for it,
    # and leaving it in the session would resurrect somebody's Instagram
    # instructions the next time they came to upload a transcript.
    hint = session.pop("export_hint", None) if source.kind == "archive_upload" else None
    return render_template(
        "sources/connect.html", source=source, is_minor=is_minor,
        blurb=BLURB.get(source.kind, ""), hint=hint,
    )


def _resolve_archive(kind: str, config: dict) -> str:
    """Re-file a generic export as the specific one it turns out to be.

    Only ever narrows `archive_upload`. Somebody who deliberately chose
    "LinkedIn" has told us what they are giving us, and second-guessing that
    would be the same overreach in the other direction.
    """
    if kind != "archive_upload":
        return kind
    files = config.get("files") or []
    return classify_archive(f["data"] for f in files) if files else kind


def _build_config(kind: str) -> dict:
    """Turn a submitted form into a connector's config. Validation lives in the
    connector; this only translates HTTP into a dict."""
    if kind == "notes":
        return {"title": (request.form.get("title") or "").strip(),
                "text": request.form.get("text") or ""}

    if kind in ("document_upload", "resume_upload", "linkedin_export",
                "archive_upload", "social_export"):
        uploads = [f for f in request.files.getlist("files") if f and f.filename]
        if not uploads:
            raise ConnectorError("Choose at least one file.")
        files, total = [], 0
        for upload in uploads:
            data = upload.read()
            total += len(data)
            if total > MAX_UPLOAD_BYTES:
                raise ConnectorError(
                    f"That's over {MAX_UPLOAD_BYTES // (1024 * 1024)} MB. "
                    "Try fewer files."
                )
            files.append({"filename": upload.filename, "data": data})
        return {"files": files}

    if kind == "personal_site":
        return {"url": (request.form.get("url") or "").strip()}

    if kind == "github":
        username = (request.form.get("username") or "").strip().lstrip("@")
        if not username:
            raise ConnectorError("Enter your GitHub username.")
        # Never persisted. Used for this run and discarded with the request; a
        # stored token would need a vault, which is what `credential_id` on
        # source_connection is reserved for.
        return {"username": username,
                "token": (request.form.get("token") or "").strip() or None}

    raise ConnectorError(f"No connector for {kind}.")


# --- run progress -------------------------------------------------------------

STAGE_LABELS = {
    "enumerate": ("Found", "everything there"),
    "filter": ("Filtered", "dropped the obvious no"),
    "relevance": ("Yours?", "left out what isn't about you"),
    "triage": ("Chose", "what looked worth reading"),
    "extract": ("Read", "one at a time"),
}


@bp.route("/runs/<run_id>")
@onboarding_required
def run(run_id: str):
    row = store.get_run(run_id)
    if not row or str(row["tenant_id"]) != current_tenant():
        abort(404)
    return render_template(
        "sources/run.html", run=row, source=get_source(row["source_kind"]),
        stages=_stage_view(run_id), stage_labels=STAGE_LABELS,
    )


@bp.route("/runs/<run_id>/status")
@login_required
def run_status(run_id: str):
    """Polled by the run page. A read over Postgres, so a reload loses nothing
    and two tabs agree."""
    row = store.get_run(run_id)
    if not row or str(row["tenant_id"]) != current_tenant():
        return jsonify({"error": "not found"}), 404

    stats = row["stats"] or {}
    return jsonify({
        "state": row["state"],
        "done": row["state"] in ("done", "failed", "cancelled", "budget_exceeded"),
        "error": row["error"],
        "evidence": stats.get("evidence", 0),
        "artifacts": stats.get("artifacts", 0),
        "skills": stats.get("skills", []),
        "notes": stats.get("notes", []),
        "stages": _stage_view(run_id),
    })


def _stage_view(run_id: str) -> list[dict]:
    out = []
    for row in store.run_stages(run_id):
        label, blurb = STAGE_LABELS.get(row["stage"], (row["stage"], ""))
        out.append({
            "stage": row["stage"], "label": label, "blurb": blurb,
            "items_in": row["items_in"], "items_out": row["items_out"],
            "dropped": max(0, row["items_in"] - row["items_out"]),
            "model": row["model"], "drops": row["drops"] or {},
        })
    return out


# --- keeping up with the person ----------------------------------------------


@bp.route("/sources/refresh", methods=["POST"])
@onboarding_required
def refresh():
    """Read the live sources again.

    Safe to press repeatedly: enumeration hashes content, so anything unchanged
    since last time is recognised and skipped before a model is involved.
    """
    tenant_id = current_tenant()
    kind = request.form.get("kind") or None
    runs = runner.refresh(tenant_id, [kind] if kind else None)

    if not runs:
        flash(
            "Nothing to check yet — this works on GitHub and your website, "
            "which we can go and look at again. Files you upload can't be "
            "re-read on their own.",
            "error",
        )
        return redirect(url_for("sources.index"))
    if len(runs) == 1:
        return redirect(url_for("sources.run", run_id=runs[0]))
    flash(f"Checking {len(runs)} sources for anything new.", "success")
    return redirect(url_for("sources.index"))


# Where each platform hands you your own data. Every one of these exists because
# GDPR Article 20 and CCPA oblige it, which is why "connect to anything" is
# answerable at all: no API is needed, and no permission has to be negotiated
# with a company that would rather not give one.
EXPORT_ROUTES: dict[str, tuple[str, str]] = {
    "instagram": ("Instagram", "https://accountscenter.instagram.com/info_and_permissions/dyi/"),
    "x": ("X / Twitter", "https://x.com/settings/download_your_data"),
    "twitter": ("X / Twitter", "https://x.com/settings/download_your_data"),
    "tiktok": ("TikTok", "https://www.tiktok.com/setting/download-your-data"),
    "reddit": ("Reddit", "https://www.reddit.com/settings/data-request"),
    "linkedin": ("LinkedIn", "https://www.linkedin.com/mypreferences/d/download-my-data"),
    "facebook": ("Facebook", "https://accountscenter.facebook.com/info_and_permissions/dyi/"),
    "youtube": ("YouTube", "https://takeout.google.com/"),
    "google": ("Google", "https://takeout.google.com/"),
    "gmail": ("Gmail", "https://takeout.google.com/"),
    "drive": ("Google Drive", "https://takeout.google.com/"),
    "notion": ("Notion", "https://www.notion.so/help/export-your-content"),
    "spotify": ("Spotify", "https://www.spotify.com/account/privacy/"),
    "discord": ("Discord", "https://support.discord.com/hc/en-us/articles/360004027692"),
    "slack": ("Slack", "https://slack.com/help/articles/201658943"),
    "strava": ("Strava", "https://www.strava.com/athlete/delete_your_account"),
    "duolingo": ("Duolingo", "https://www.duolingo.com/settings/privacy"),
    "figma": ("Figma", "https://help.figma.com/hc/en-us/articles/360039823654"),
    "medium": ("Medium", "https://medium.com/me/settings/security"),
    "substack": ("Substack", "https://substack.com/settings"),
    "behance": ("Behance", "https://www.behance.net/account/data"),
    "devpost": ("Devpost", "https://devpost.com/settings/account"),
    "kaggle": ("Kaggle", "https://www.kaggle.com/settings/account"),
    "leetcode": ("LeetCode", "https://leetcode.com/profile/"),
    "goodreads": ("Goodreads", "https://www.goodreads.com/review/import"),
    "steam": ("Steam", "https://help.steampowered.com/en/accountdata"),
    "twitch": ("Twitch", "https://www.twitch.tv/settings/security"),
    "pinterest": ("Pinterest", "https://www.pinterest.com/settings/privacy-data"),
    "snapchat": ("Snapchat", "https://accounts.snapchat.com/accounts/downloadmydata"),
    "whatsapp": ("WhatsApp", "https://faq.whatsapp.com/1180416310880067"),
}


@bp.route("/sources/anything", methods=["POST"])
@onboarding_required
def anything():
    """Somebody names a platform we have no integration with.

    This is not a waiting list. Every platform that operates in the EU, the UK
    or California has to hand a person a machine-readable copy of their own data
    on request, and `archive_upload` already reads whatever comes back. So the
    useful answer is the address of that platform's export page — a real path
    that works today, not a promise to build a connector.
    """
    asked = (request.form.get("platform") or "").strip()
    if not asked:
        return redirect(url_for("sources.index"))

    key = "".join(ch for ch in asked.lower() if ch.isalnum())
    match = EXPORT_ROUTES.get(key)

    # Only then a partial, and only for names long enough to mean something.
    # Substring matching on every name sent "Letterboxd" to X's export page,
    # because "x" is inside it — and so is it inside Linux, Dropbox and Xbox.
    if match is None:
        for name, route in EXPORT_ROUTES.items():
            if len(name) >= 4 and (name in key or key in name):
                match = route
                break

    label, url = match if match else (asked, "")
    session["export_hint"] = {"label": label, "url": url, "asked": asked}
    return redirect(url_for("sources.connect", kind="archive_upload"))


@bp.route("/sources/<kind>/disconnect", methods=["POST"])
@onboarding_required
def disconnect(kind: str):
    tenant_id = current_tenant()
    store.record_consent(tenant_id, kind, action="revoked",
                         purpose="Withdrawn by the account owner.", actor="user")
    store.set_connection(tenant_id, kind, status="revoked")
    flash(f"{get_source(kind).label} disconnected. What it already found stays.",
          "success")
    return redirect(url_for("sources.index"))


@bp.route("/privacy")
@login_required
def privacy():
    """The consent record, readable. Append-only, so this is the whole history."""
    events = store.consent_log(current_tenant())
    for event in events:
        event["source_label"] = _label(event["source_kind"])
    return render_template("sources/privacy.html", events=events)


def _label(kind: str | None) -> str:
    if not kind:
        return "unknown"
    try:
        return get_source(kind).label
    except KeyError:
        return kind
