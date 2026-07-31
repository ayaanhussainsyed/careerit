"""Third-party client singletons.

The Supabase client is created once per process from the anon (public) key and
reused. Auth calls return their own session objects, which we copy into the
Flask session immediately, so we never depend on the client's internal
per-instance auth state across requests.
"""
from __future__ import annotations

from supabase import Client, create_client

_supabase: Client | None = None
# Which config vars were absent at init, so the runtime error can name exactly
# those rather than listing every var and sending the reader on a hunt.
_missing: list[str] = []


def init_supabase(app) -> None:
    """Initialise the shared Supabase client from app config (idempotent)."""
    global _supabase, _missing
    url = app.config.get("SUPABASE_URL")
    key = app.config.get("SUPABASE_ANON_KEY")
    if url and key:
        _supabase = create_client(url, key)
        _missing = []
        return

    _supabase = None
    _missing = missing = [
        name
        for name, value in (("SUPABASE_URL", url), ("SUPABASE_ANON_KEY", key))
        if not value
    ]
    # Loud and specific: this fails at first login attempt, long after boot, so
    # the message has to carry enough to fix it without further digging.
    app.logger.warning(
        "\n"
        "  ┌─ SUPABASE NOT CONFIGURED " + "─" * 46 + "\n"
        f"  │ Missing in .env: {', '.join(missing)}\n"
        "  │\n"
        "  │ Get them from: Supabase Dashboard → Project Settings → API Keys\n"
        "  │   SUPABASE_URL       → Project URL\n"
        "  │   SUPABASE_ANON_KEY  → the `anon` / `public` key (a long eyJ... JWT)\n"
        "  │\n"
        "  │ Pages will render. Sign-in and sign-up will fail until these are set.\n"
        "  └" + "─" * 72
    )


def get_supabase() -> Client:
    """Return the shared client, or raise a clear error if unconfigured."""
    if _supabase is None:
        names = ", ".join(_missing) or "SUPABASE_URL, SUPABASE_ANON_KEY"
        raise RuntimeError(
            f"Supabase client is not initialised — {names} missing from .env. "
            "Get it from: Supabase Dashboard → Project Settings → API Keys "
            "(the `anon` / `public` key)."
        )
    return _supabase
