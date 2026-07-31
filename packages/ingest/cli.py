"""Ingestion from a terminal: `flask ingest`, `flask sources`, `flask assess`.

The web UI is the product; these exist so the pipeline can be driven and
inspected without a browser, which is how it gets verified.
"""
from __future__ import annotations

from pathlib import Path

import click
from flask.cli import with_appcontext

from packages.agents import client as agents
from packages.graph.db import connect
from packages.ingest import assess as assessment, pipeline, registry, store
from packages.ingest.connectors import implemented, is_implemented
from packages.ingest.profiles import AgeBand, Goal, assess as consent_assess


def _tenant(email: str | None, tenant: str | None) -> str:
    if tenant:
        return tenant
    if not email:
        raise click.ClickException("Pass --email or --tenant.")
    with connect() as conn, conn.cursor() as cur:
        cur.execute("select id from auth.users where email = %s", (email,))
        row = cur.fetchone()
    if not row:
        raise click.ClickException(f"No user with email {email}.")
    return str(row["id"])


@click.command("catalog-sync")
@with_appcontext
def catalog_sync() -> None:
    """Mirror the code registry into `source_catalog`."""
    click.echo(f"synced {registry.sync_catalog()} sources")


@click.command("onboard")
@click.option("--email")
@click.option("--tenant")
@click.option("--band", type=click.Choice([b.value for b in AgeBand]), required=True)
@click.option("--goal", type=click.Choice([g.value for g in Goal]), default="discover")
@click.option("--birth-year", type=int)
@click.option("--jurisdiction", help="ISO country code, e.g. GB. Drives consent age.")
@with_appcontext
def onboard(email, tenant, band, goal, birth_year, jurisdiction) -> None:
    """Create or update a profile."""
    tid = _tenant(email, tenant)
    requirement = consent_assess(AgeBand(band), birth_year, jurisdiction)
    store.upsert_profile(
        tid, age_band=band, goal=goal, birth_year=birth_year,
        is_minor=requirement.is_minor, jurisdiction=jurisdiction,
    )
    click.echo(f"{tid}: {band} / {goal}")
    click.echo(f"  {requirement.reason}")
    if requirement.guardian_required:
        click.echo("  guardian consent is REQUIRED before any source may be read")


@click.command("sources")
@click.option("--email")
@click.option("--tenant")
@with_appcontext
def sources_cmd(email, tenant) -> None:
    """What this profile can connect, and what it has."""
    tid = _tenant(email, tenant)
    profile = store.get_profile(tid)
    if not profile:
        raise click.ClickException("No profile. Run `flask onboard` first.")

    connections = store.list_connections(tid)
    available = registry.available_for(
        profile["age_band"], is_minor=profile["is_minor"]
    )
    click.echo(f"\n{len(available)} source(s) available to a "
               f"{profile['age_band']} profile"
               + (" (minor)" if profile["is_minor"] else ""))
    for source in available:
        connection = connections.get(source.kind)
        state = connection["status"] if connection else "available"
        ready = "  " if is_implemented(source.kind) else " ·"
        click.echo(
            f" {ready} [{source.best_tier}] {source.label:<34} {state:<16} {source.category.value}"
        )
    click.echo(f"\n· = no connector yet. Implemented: {', '.join(implemented())}")


@click.command("ingest")
@click.option("--email")
@click.option("--tenant")
@click.option("--source", required=True, help="notes | document_upload | github")
@click.option("--text", help="notes: the text to ingest")
@click.option("--file", "files", multiple=True, type=click.Path(exists=True),
              help="document_upload: one or more files")
@click.option("--username", help="github: the account to read")
@click.option("--token", envvar="GITHUB_TOKEN", help="github: raises the rate limit")
@click.option("--model/--no-model", default=None,
              help="Force the model path on or off. Defaults to whether a key exists.")
@click.option("--budget", type=int, default=pipeline.DEFAULT_TOKEN_BUDGET)
@with_appcontext
def ingest_cmd(email, tenant, source, text, files, username, token, model, budget) -> None:
    """Run one source through the whole funnel."""
    tid = _tenant(email, tenant)
    if not store.get_profile(tid):
        raise click.ClickException("No profile. Run `flask onboard` first.")

    config: dict = {}
    if source == "notes":
        if not text:
            raise click.ClickException("--text is required for notes.")
        config = {"text": text}
    elif source == "document_upload":
        if not files:
            raise click.ClickException("--file is required for document_upload.")
        config = {
            "files": [
                {"filename": Path(f).name, "data": Path(f).read_bytes()} for f in files
            ]
        }
    elif source == "github":
        if not username:
            raise click.ClickException("--username is required for github.")
        config = {"username": username, "token": token}

    if not store.has_consent(tid, source):
        store.record_consent(
            tid, source, action="granted",
            purpose="Granted at the command line by the account owner.",
            actor="user",
        )
        click.echo(f"recorded consent for {source}")

    click.echo(f"\ningesting {source} "
               f"({'model-backed' if (model or (model is None and agents.is_available())) else 'deterministic'})…")
    outcome = pipeline.run_ingest(tid, source, config, use_model=model, token_budget=budget)

    click.echo(f"\n{outcome.state.upper()}")
    for report in outcome.reports:
        drops = "  " + ", ".join(f"{k}={v}" for k, v in report.drops.items()) if report.drops else ""
        click.echo(f"  {report.summary()}{drops}")
    click.echo(f"\n  {outcome.summary()}")
    for note in outcome.notes:
        click.echo(f"  · {note}")
    if outcome.error:
        raise click.ClickException(outcome.error)


@click.command("assess")
@click.option("--email")
@click.option("--tenant")
@with_appcontext
def assess_cmd(email, tenant) -> None:
    """The full profile assessment."""
    tid = _tenant(email, tenant)
    a = assessment.assess(tid)
    label, note = a.readiness

    click.echo(f"\n{a.band.label} · {a.goal.value}")
    click.echo(f"{label.upper()} — {note}")
    click.echo(f"\n{a.headline()}\n")

    click.echo(f"  proof coverage   {a.proof_coverage:.0%}   "
               f"({a.citable_count}/{a.evidence_total} checkable by someone else)")
    click.echo(f"  metric coverage  {a.metric_coverage:.0%}   "
               f"({a.metric_count} could carry a figure)")
    click.echo(f"  breadth          {a.breadth:.0%}   "
               f"({len(a.kinds_present)}/{len(a.band.evidence_kinds)} evidence kinds)")
    click.echo(f"  inferred reach   {a.reach:.0%}   "
               f"({a.inferred_count} skills nothing named)")

    if a.tier_counts:
        click.echo("\n  tiers: " + "  ".join(
            f"{k.upper()}={v}" for k, v in sorted(a.tier_counts.items())
        ))

    if a.skills:
        click.echo("\nSTRONGEST SKILLS")
        for m in a.skills[:12]:
            tag = f"inferred +{m.nearest_hop}" if m.is_inferred else "direct"
            click.echo(f"  {m.mastery:.2f}  {m.label:<32} {m.domain:<13} ({tag})")

    if a.unproven:
        click.echo(f"\nUNPROVEN ({len(a.unproven)}) — recorded, not citable")
        for claim in a.unproven[:5]:
            click.echo(f"  · {claim.claim[:88]}")
            if claim.fixable_by:
                click.echo("      provable via: "
                           + ", ".join(s.label for s in claim.fixable_by))

    if a.recommendations:
        click.echo("\nNEXT")
        for rec in a.recommendations[:5]:
            mark = " " if rec.ready else "·"
            click.echo(f" {mark} [{rec.tier}] {rec.source.label}")
            click.echo(f"      {rec.reason}")


@click.command("runs")
@click.option("--email")
@click.option("--tenant")
@with_appcontext
def runs_cmd(email, tenant) -> None:
    """Recent ingestion runs and what each stage cost."""
    tid = _tenant(email, tenant)
    for run in store.recent_runs(tid, limit=8):
        click.echo(
            f"\n{run['started_at']:%Y-%m-%d %H:%M}  {run['source_kind']:<18} "
            f"{run['state']:<10} {run['mode']:<14} {run['tokens_spent']:,} tokens"
        )
        for stage in store.run_stages(str(run["id"])):
            drops = (
                "  " + ", ".join(f"{k}={v}" for k, v in (stage["drops"] or {}).items())
                if stage["drops"] else ""
            )
            click.echo(
                f"    {stage['stage']:<10} {stage['items_in']:>5} -> {stage['items_out']:<5}"
                f" {stage['model'] or 'no model':<18} "
                f"in={stage['input_tokens']:<7} max_ctx={stage['max_context_tokens']}{drops}"
            )
        if run["error"]:
            click.echo(f"    error: {run['error']}")


def register_cli(app) -> None:
    for cmd in (catalog_sync, onboard, sources_cmd, ingest_cmd, assess_cmd, runs_cmd):
        app.cli.add_command(cmd)
