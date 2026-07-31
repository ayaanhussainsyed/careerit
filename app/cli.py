"""Local admin commands: `flask <command>`.

These talk to Postgres directly rather than going through Supabase Auth, which
means they work when the Auth API won't — most usefully, they sidestep the
built-in SMTP rate limit (a few emails per hour on the shared mailer) that makes
sign-up unusable for development while "Confirm email" is on.

Creating a user here writes the same rows GoTrue writes, including the token
columns it cannot read as NULL: `confirmation_token`, `recovery_token`, and
`email_change` must be empty strings, or every password grant fails with
HTTP 500 "Database error querying schema".
"""
from __future__ import annotations

import os

import click
from flask import current_app
from flask.cli import with_appcontext

# GoTrue scans these into non-nullable Go strings.
_EMPTY_TOKEN_COLUMNS = (
    "confirmation_token",
    "recovery_token",
    "email_change",
    "email_change_token_new",
    "email_change_token_current",
    "phone_change",
    "phone_change_token",
    "reauthentication_token",
)


def _connect():
    """Open a Postgres connection, with a useful error if DATABASE_URL is unset."""
    url = current_app.config.get("DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not url:
        raise click.ClickException(
            "DATABASE_URL is not set. Add the Supabase session-pooler string to "
            ".env (Project → Connect → Session pooler)."
        )
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover
        raise click.ClickException("psycopg is not installed: pip install 'psycopg[binary]'") from exc
    return psycopg.connect(url, connect_timeout=20)


@click.command("create-user")
@click.argument("email")
@click.option(
    "--password",
    prompt=True,
    hide_input=True,
    confirmation_prompt=True,
    help="Prompted for securely if omitted, so it never lands in shell history.",
)
@click.option(
    "--unconfirmed",
    is_flag=True,
    help="Leave the email unconfirmed, to exercise the confirmation path.",
)
@with_appcontext
def create_user(email: str, password: str, unconfirmed: bool) -> None:
    """Create a user directly in Postgres, confirmed by default.

    Bypasses Supabase Auth entirely — no email is sent and no rate limit applies.
    """
    if len(password) < 6:
        raise click.ClickException("Password must be at least 6 characters.")

    columns = ", ".join(_EMPTY_TOKEN_COLUMNS)
    blanks = ", ".join(["''"] * len(_EMPTY_TOKEN_COLUMNS))

    with _connect() as conn, conn.cursor() as cur:
        cur.execute("select 1 from auth.users where email = %s", (email,))
        if cur.fetchone():
            raise click.ClickException(
                f"{email} already exists. Use `flask confirm-user {email}` or "
                f"`flask delete-user {email}`."
            )

        cur.execute(
            f"""
            insert into auth.users (
                instance_id, id, aud, role, email, encrypted_password,
                email_confirmed_at, raw_app_meta_data, raw_user_meta_data,
                created_at, updated_at, {columns}
            ) values (
                '00000000-0000-0000-0000-000000000000', gen_random_uuid(),
                'authenticated', 'authenticated', %s, crypt(%s, gen_salt('bf')),
                case when %s::boolean then null else now() end,
                '{{"provider":"email","providers":["email"]}}', '{{}}',
                now(), now(), {blanks}
            ) returning id
            """,
            (email, password, unconfirmed),
        )
        uid = cur.fetchone()[0]

        cur.execute(
            """
            insert into auth.identities (
                provider, provider_id, user_id, identity_data,
                created_at, updated_at, last_sign_in_at
            ) values ('email', %s, %s,
                      jsonb_build_object('sub', %s::text, 'email', %s::text,
                                         'email_verified', %s::boolean,
                                         'phone_verified', false),
                      now(), now(), now())
            """,
            (email, uid, uid, email, not unconfirmed),
        )
        conn.commit()

    state = "unconfirmed" if unconfirmed else "confirmed"
    click.echo(f"created {email}  ({state})  id={uid}")
    if not unconfirmed:
        click.echo("You can sign in with this account now — no email needed.")


@click.command("confirm-user")
@click.argument("email")
@with_appcontext
def confirm_user(email: str) -> None:
    """Mark an existing user's email confirmed (what the email link does)."""
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            "update auth.users set email_confirmed_at = coalesce(email_confirmed_at, now()), "
            "updated_at = now() where email = %s returning email_confirmed_at",
            (email,),
        )
        row = cur.fetchone()
        if not row:
            raise click.ClickException(f"No user with email {email}.")
        conn.commit()
    click.echo(f"confirmed {email} at {row[0]:%Y-%m-%d %H:%M:%S}")


@click.command("list-users")
@with_appcontext
def list_users() -> None:
    """List users and whether their email is confirmed."""
    with _connect() as conn, conn.cursor() as cur:
        cur.execute(
            "select email, email_confirmed_at, last_sign_in_at, created_at "
            "from auth.users order by created_at"
        )
        rows = cur.fetchall()

    if not rows:
        click.echo("no users yet — try: flask create-user you@example.com")
        return
    click.echo(f"{'EMAIL':<42} {'CONFIRMED':<10} {'LAST SIGN-IN':<20} CREATED")
    for email, confirmed, last, created in rows:
        click.echo(
            f"{email:<42} {'yes' if confirmed else 'NO':<10} "
            f"{last.strftime('%Y-%m-%d %H:%M') if last else '-':<20} "
            f"{created:%Y-%m-%d %H:%M}"
        )


@click.command("delete-user")
@click.argument("email")
@click.confirmation_option(prompt="Delete this user permanently?")
@with_appcontext
def delete_user(email: str) -> None:
    """Delete a user and their identities."""
    with _connect() as conn, conn.cursor() as cur:
        cur.execute("delete from auth.users where email = %s returning id", (email,))
        row = cur.fetchone()
        if not row:
            raise click.ClickException(f"No user with email {email}.")
        conn.commit()
    click.echo(f"deleted {email}")


def register_cli(app) -> None:
    """Attach the admin commands to the Flask app."""
    for cmd in (create_user, confirm_user, list_users, delete_user):
        app.cli.add_command(cmd)
