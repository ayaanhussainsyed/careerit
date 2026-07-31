"""Graph commands: `flask ontology-load`, `flask mastery`, `flask why`,
`flask reembed`.

Inspection tools, not application surface. They exist so the graph is legible
from a terminal before there is any UI to read it with.
"""
from __future__ import annotations

import click
from flask.cli import with_appcontext

from packages.graph import ontology
from packages.graph.closure import explain, skill_mastery
from packages.graph.db import connect
from packages.graph.embeddings import BATCH_SIZE, embed, to_pgvector


def _resolve_tenant(email: str | None, tenant: str | None) -> str:
    """Accept either a tenant UUID or the email of a Supabase user."""
    if tenant:
        return tenant
    if not email:
        raise click.ClickException("Pass --email or --tenant.")
    with connect() as conn, conn.cursor() as cur:
        cur.execute("select id from auth.users where email = %s", (email,))
        row = cur.fetchone()
    if not row:
        raise click.ClickException(
            f"No user with email {email}. Create one: flask create-user {email}"
        )
    return str(row["id"])


@click.command("ontology-load")
@click.option("--version", default=ontology.DEFAULT_VERSION, show_default=True)
@with_appcontext
def ontology_load(version: str) -> None:
    """Install the shared skill ontology into the system tenant."""
    cycles = ontology.detect_cycles(version)
    if cycles:
        raise click.ClickException(f"implies-cycles present, refusing to load: {cycles}")

    delta = ontology.build_delta(version)
    skills = sum(1 for n in delta["nodes"] if n["kind"] == "skill")
    clusters = sum(1 for n in delta["nodes"] if n["kind"] == "skill_cluster")
    click.echo(f"{version}: {skills} skills, {clusters} clusters, {len(delta['edges'])} edges")

    result = ontology.install(version)
    click.echo(result.summary())
    if result.is_noop:
        click.echo("already installed and unchanged")


@click.command("mastery")
@click.option("--email", help="Supabase user email.")
@click.option("--tenant", help="Tenant UUID, if you have it.")
@click.option("--all", "show_all", is_flag=True,
              help="Include self-asserted (tier D) claims, shown as unproven.")
@click.option("--domain", help="Filter to one domain (software, healthcare, ...).")
@with_appcontext
def mastery_cmd(email: str | None, tenant: str | None, show_all: bool, domain: str | None) -> None:
    """Derived skill mastery, including skills inferred but never named."""
    tid = _resolve_tenant(email, tenant)
    rows = skill_mastery(tid, include_uncited=show_all)
    if domain:
        rows = [m for m in rows if m.domain == domain]

    if not rows:
        click.echo("no mastery yet — this profile has no cited evidence")
        return

    direct = [m for m in rows if not m.is_inferred]
    inferred = [m for m in rows if m.is_inferred]

    click.echo(f"\nDIRECT ({len(direct)}) — named by the evidence")
    for m in direct:
        click.echo(f"  {m.mastery:.2f}  {m.label:<34} {m.domain}")

    click.echo(f"\nINFERRED ({len(inferred)}) — never named in any source")
    for m in inferred:
        click.echo(f"  {m.mastery:.2f}  {m.label:<34} {m.domain}  (+{m.nearest_hop} hop)")

    click.echo(f"\n{len(rows)} skills total. `flask why --skill <key>` to trace one.")


@click.command("why")
@click.option("--email", help="Supabase user email.")
@click.option("--tenant", help="Tenant UUID.")
@click.option("--skill", required=True, help="e.g. skill:statistical-inference")
@with_appcontext
def why_cmd(email: str | None, tenant: str | None, skill: str) -> None:
    """Trace a skill back to the evidence and artifacts behind it."""
    tid = _resolve_tenant(email, tenant)
    rows = explain(tid, skill)
    if not rows:
        click.echo(f"nothing supports {skill} for this profile")
        return
    click.echo(f"\n{skill} is supported by:")
    for r in rows:
        via = "directly" if r["via_hops"] == 0 else f"via {r['via_hops']} implication(s)"
        click.echo(f"\n  [tier {r['tier']}] {via}")
        click.echo(f"    {r['claim']}")
        click.echo(f"    artifact: {r['artifact_key']}")


@click.command("reembed")
@click.option("--tenant", default=None, help="Limit to one tenant. Default: every node.")
@click.option("--batch", default=BATCH_SIZE, show_default=True, help="Rows per API call.")
@click.option("--dry-run", is_flag=True, help="Report what would change and stop.")
@with_appcontext
def reembed_cmd(tenant: str | None, batch: int, dry_run: bool) -> None:
    """Rebuild every node embedding with the currently configured model.

    Run this after changing `EMBEDDING_MODEL`. Two embedding models do not share
    a vector space: measured on this database, re-embedding a node's own text
    with a different model scored 0.004 cosine against its stored vector, while
    two entirely unrelated sentences under one model score 0.150. So the vector
    channel does not get worse after a model change — it stops carrying any
    signal at all, while continuing to return confidently ranked rows.

    Updates the embedding column **in place** rather than opening a new
    bitemporal version. That is deliberate: `valid_from`/`valid_to` record what
    the graph claimed about a person, and re-indexing changes how a row is
    found, not what it says. Versioning it would put a change with no semantic
    content into the history that `flask why` and the as-of reconstruction read.
    """
    where = "valid_to is null and embedding is not null"
    params: tuple = ()
    if tenant:
        where += " and tenant_id = %s"
        params = (tenant,)

    select = f"""
        select id::text as id,
               coalesce(props->>'text', props->>'label', props->>'title',
                        props->>'claim') as text
        from node
        where {where}
        order by id
    """

    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(select, params)
        rows = [r for r in cur.fetchall() if (r["text"] or "").strip()]

    if not rows:
        click.echo("nothing to re-embed")
        return

    click.echo(f"{len(rows)} node(s) to re-embed with the configured model")
    if dry_run:
        click.echo("dry run — nothing written")
        return

    done = 0
    for start in range(0, len(rows), batch):
        chunk = rows[start : start + batch]
        vectors = embed([r["text"] for r in chunk]).vectors
        # One statement per chunk rather than per row: against a database this
        # far away, the round trips dominate everything else.
        with connect() as conn, conn.cursor() as cur:
            cur.executemany(
                "update node set embedding = %s::halfvec where id = %s::uuid",
                [(to_pgvector(v), r["id"]) for r, v in zip(chunk, vectors)],
            )
        done += len(chunk)
        click.echo(f"  {done}/{len(rows)}")

    click.echo(f"re-embedded {done} node(s)")


def register_cli(app) -> None:
    for cmd in (ontology_load, mastery_cmd, why_cmd, reembed_cmd):
        app.cli.add_command(cmd)
