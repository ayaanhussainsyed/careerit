"""Migration runner.

Plain numbered SQL files applied in order, each recorded with a checksum. No
framework: migrations are the one place where knowing exactly what ran matters
more than convenience, and a checksum mismatch on an already-applied file is a
hard error rather than a silent re-run.
"""
from __future__ import annotations

import hashlib
import pathlib
import re

import click
from flask.cli import with_appcontext

from packages.graph.db import connect

MIGRATIONS_DIR = pathlib.Path(__file__).parent / "migrations"
_NAME_RE = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")

_LEDGER = """
create table if not exists schema_migration (
  version    text primary key,
  filename   text not null,
  checksum   bytea not null,
  applied_at timestamptz not null default now()
)
"""


def _discover() -> list[tuple[str, pathlib.Path]]:
    found = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        m = _NAME_RE.match(path.name)
        if not m:
            raise click.ClickException(
                f"Migration {path.name!r} must be named NNNN_snake_case.sql"
            )
        found.append((m.group(1), path))
    versions = [v for v, _ in found]
    if len(set(versions)) != len(versions):
        raise click.ClickException(f"Duplicate migration version in {versions}")
    return found


def _checksum(path: pathlib.Path) -> bytes:
    return hashlib.sha256(path.read_bytes()).digest()


def status() -> list[dict]:
    """Report each migration: applied, pending, or checksum-drifted."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(_LEDGER)
        cur.execute("select version, checksum from schema_migration")
        applied = {r["version"]: bytes(r["checksum"]) for r in cur.fetchall()}

    out = []
    for version, path in _discover():
        digest = _checksum(path)
        if version not in applied:
            state = "pending"
        elif applied[version] != digest:
            state = "DRIFTED"
        else:
            state = "applied"
        out.append({"version": version, "filename": path.name, "state": state})
    return out


def upgrade() -> list[str]:
    """Apply pending migrations in order. Each file runs in its own transaction."""
    applied_now = []
    with connect() as conn, conn.cursor() as cur:
        cur.execute(_LEDGER)
        cur.execute("select version, checksum from schema_migration")
        applied = {r["version"]: bytes(r["checksum"]) for r in cur.fetchall()}
        conn.commit()

    for version, path in _discover():
        digest = _checksum(path)
        if version in applied:
            if applied[version] != digest:
                raise click.ClickException(
                    f"{path.name} was already applied but its contents changed. "
                    "Migrations are immutable once applied — add a new file instead."
                )
            continue

        with connect() as conn, conn.cursor() as cur:
            cur.execute(path.read_text())
            cur.execute(
                "insert into schema_migration (version, filename, checksum) "
                "values (%s, %s, %s)",
                (version, path.name, digest),
            )
            conn.commit()
        applied_now.append(path.name)

    return applied_now


# --- CLI ---------------------------------------------------------------------


@click.command("db-upgrade")
@with_appcontext
def db_upgrade() -> None:
    """Apply pending database migrations."""
    done = upgrade()
    if not done:
        click.echo("already up to date")
        return
    for name in done:
        click.echo(f"applied {name}")


@click.command("db-status")
@with_appcontext
def db_status() -> None:
    """Show which migrations are applied, pending, or drifted."""
    rows = status()
    if not rows:
        click.echo("no migrations found")
        return
    for r in rows:
        marker = {"applied": "  ", "pending": "->", "DRIFTED": "!!"}[r["state"]]
        click.echo(f"{marker} {r['version']}  {r['filename']:<32} {r['state']}")


def register_cli(app) -> None:
    app.cli.add_command(db_upgrade)
    app.cli.add_command(db_status)
