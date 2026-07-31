"""Onboarding, one question per screen.

Three questions, and each one changes something concrete downstream. They used
to sit on a single screen with all their reasoning printed alongside, which made
the first thing a new user saw look like a form at a doctor's surgery.

The answers live in the session until the last step, so nothing is written to a
profile until the person has actually finished — and Back genuinely goes back.
"""
from flask import flash, redirect, render_template, request, session, url_for

from app.common.decorators import login_required
from app.onboarding import bp
from app.services import runner
from app.services.tenant import current_profile, current_tenant
from packages.ingest import store
from packages.ingest.connectors import is_implemented
from packages.ingest.connectors.archive import classify as classify_archive
from packages.ingest.profiles import BANDS, AgeBand, Goal, assess
from packages.ingest.registry import available_for, get as get_source

# One flow, five screens. Connecting used to live on its own page behind the
# nav, which meant a new account finished "onboarding" with an empty profile and
# no idea that was the wrong place to stop.
STEPS = ("stage", "goal", "about", "connect", "extra")

# You cannot finish with nothing. A résumé is the floor because everyone has one
# and it needs no integration — but anything counts.
REQUIRED_SOURCES = 1

# Shown on the goal step. Plain verbs, in the words someone would use about
# themselves — not the enum names.
GOAL_LABELS = {
    Goal.DISCOVER: ("Work out what I'm good at", "No target yet"),
    Goal.ADMISSIONS: ("Get into a university or programme", ""),
    Goal.INTERNSHIP: ("Land an internship", ""),
    Goal.FIRST_JOB: ("Get my first job", ""),
    Goal.JOB_CHANGE: ("Move to a different company", ""),
    Goal.PROMOTION: ("Get promoted where I am", ""),
    Goal.PIVOT: ("Change field entirely", ""),
}

MAX_UPLOAD_BYTES = 40 * 1024 * 1024

COUNTRIES = [
    ("", "Rather not say"),
    ("US", "United States"), ("GB", "United Kingdom"), ("IN", "India"),
    ("CA", "Canada"), ("AU", "Australia"), ("DE", "Germany"), ("FR", "France"),
    ("ES", "Spain"), ("IT", "Italy"), ("NL", "Netherlands"), ("IE", "Ireland"),
    ("SE", "Sweden"), ("BR", "Brazil"), ("SG", "Singapore"), ("JP", "Japan"),
    ("KR", "South Korea"), ("NZ", "New Zealand"), ("PL", "Poland"),
]


def _draft() -> dict:
    return session.setdefault("onboarding", {})


@bp.route("/onboarding")
@login_required
def index():
    return redirect(url_for("onboarding.step", name="stage"))


@bp.route("/onboarding/<name>", methods=["GET", "POST"])
@login_required
def step(name: str):
    if name not in STEPS:
        return redirect(url_for("onboarding.step", name="stage"))
    draft = _draft()

    # You cannot deep-link past a question you have not answered. Without this,
    # a bookmarked /onboarding/about saves a profile with no stage.
    if name == "goal" and not draft.get("age_band"):
        return redirect(url_for("onboarding.step", name="stage"))
    if name in ("about", "connect", "extra") and not draft.get("goal"):
        return redirect(url_for("onboarding.step", name="goal"))
    if name == "extra" and not draft.get("added"):
        return redirect(url_for("onboarding.step", name="connect"))

    if request.method == "POST":
        return _save(name, draft)

    return render_template(
        f"onboarding/{name}.html",
        step=STEPS.index(name) + 1,
        total=len(STEPS),
        draft=draft,
        bands=[BANDS[b] for b in AgeBand],
        goals=[(g, *GOAL_LABELS[g]) for g in Goal],
        countries=COUNTRIES,
        profile=current_profile(),
        runs=draft.get("runs", []),
    )


def _save(name: str, draft: dict):
    if name == "stage":
        value = request.form.get("age_band") or ""
        if value not in {b.value for b in AgeBand}:
            flash("Pick the one that fits best.", "error")
            return redirect(url_for("onboarding.step", name="stage"))
        draft["age_band"] = value
        session.modified = True
        return redirect(url_for("onboarding.step", name="goal"))

    if name == "goal":
        value = request.form.get("goal") or ""
        if value not in {g.value for g in Goal}:
            flash("Pick the one that fits best.", "error")
            return redirect(url_for("onboarding.step", name="goal"))
        draft["goal"] = value
        session.modified = True
        return redirect(url_for("onboarding.step", name="about"))

    if name == "connect":
        return _connect(draft)

    if name == "extra":
        return _extra(draft)

    # --- the `about` step: this is where the profile is written --------------
    raw_year = (request.form.get("birth_year") or "").strip()
    if raw_year and (not raw_year.isdigit() or not (1920 <= int(raw_year) <= 2030)):
        flash("That year doesn't look right.", "error")
        return redirect(url_for("onboarding.step", name="about"))

    birth_year = int(raw_year) if raw_year else None
    country = (request.form.get("jurisdiction") or "").strip().upper() or None
    band = AgeBand(draft["age_band"])
    requirement = assess(band, birth_year, country)

    store.upsert_profile(
        current_tenant(),
        age_band=band.value,
        goal=draft["goal"],
        birth_year=birth_year,
        is_minor=requirement.is_minor,
        jurisdiction=country,
        display_name=(session.get("user") or {}).get("email"),
    )
    draft["saved"] = True
    session.modified = True

    # Only mention a gate that actually applies. Telling a fifteen-year-old that
    # "a parent or guardian must approve each source" reads as a wall, and for
    # every source they can currently use it is untrue.
    gated = [
        s for s in available_for(band, is_minor=requirement.is_minor)
        if s.requires_guardian and is_implemented(s.kind)
    ]
    if requirement.guardian_required and gated:
        flash(
            ", ".join(s.label for s in gated)
            + " needs a parent or guardian's approval; everything else you can "
            "connect yourself.",
            "success",
        )
    return redirect(url_for("onboarding.step", name="connect"))


def _connect(draft: dict):
    """Add at least one thing. This is the step that made it one flow.

    Three inputs on one screen — a file, a GitHub username, a paste — because
    the goal is that everybody has at least one of them to hand right now.
    """
    tenant_id = current_tenant()
    started: list[dict] = []

    uploads = [f for f in request.files.getlist("files") if f and f.filename]
    username = (request.form.get("username") or "").strip().lstrip("@")
    website = (request.form.get("url") or "").strip()
    pasted = (request.form.get("text") or "").strip()

    if not (uploads or username or website or pasted):
        flash("Add one thing to carry on — a file, a GitHub name, a website, or "
              "a few sentences.", "error")
        return redirect(url_for("onboarding.step", name="connect"))

    if uploads:
        files, total = [], 0
        for upload in uploads:
            data = upload.read()
            total += len(data)
            if total > MAX_UPLOAD_BYTES:
                flash(f"That is over {MAX_UPLOAD_BYTES // (1024 * 1024)} MB. "
                      "Try fewer files.", "error")
                return redirect(url_for("onboarding.step", name="connect"))
            files.append({"filename": upload.filename, "data": data})
        # A .zip is an export; anything else is a document. Asking the person
        # which kind of upload they are doing is a question about our schema.
        #
        # A LinkedIn archive is detected by looking inside rather than by its
        # filename: uploading one during onboarding used to file it as a generic
        # export, which meant its recommendations then told the person to add
        # LinkedIn — the thing they had just added.
        if all(f["filename"].lower().endswith(".zip") for f in files):
            kind = classify_archive(f["data"] for f in files)
        else:
            kind = "resume_upload"
        started.append(_launch(tenant_id, kind, {"files": files}))

    if username:
        started.append(_launch(tenant_id, "github", {"username": username,
                                                     "token": None}))
    if website:
        started.append(_launch(tenant_id, "personal_site", {"url": website}))
    if pasted:
        started.append(_launch(tenant_id, "notes", {"text": pasted}))

    draft["added"] = True
    draft["runs"] = draft.get("runs", []) + started
    session.modified = True
    return redirect(url_for("onboarding.step", name="extra"))


def _extra(draft: dict):
    """Anything else. Skippable, and filtered like everything else.

    The relevance gate runs over this exactly as it does over an upload, so
    somebody pasting their grandmother's portfolio here gets the same answer
    they would get anywhere: kept out, with the reason shown.
    """
    text = (request.form.get("text") or "").strip()
    if text and not request.form.get("skip"):
        draft["runs"] = draft.get("runs", []) + [
            _launch(current_tenant(), "notes", {"text": text})
        ]
        session.modified = True

    session.pop("onboarding", None)
    flash("You're set.", "success")
    return redirect(url_for("you.index"))




def _launch(tenant_id: str, kind: str, config: dict) -> dict:
    """Consent, then read. Never the other way round."""
    source = get_source(kind)
    store.record_consent(
        tenant_id, kind, action="granted",
        purpose=f"Read {source.label} to build my profile.",
        scopes=source.scopes, actor="user",
    )
    store.set_connection(tenant_id, kind, status="connected")
    return {"kind": kind, "label": source.label,
            "run_id": runner.launch(tenant_id, kind, config)}
