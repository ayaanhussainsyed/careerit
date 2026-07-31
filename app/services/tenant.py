"""Who the signed-in request belongs to.

The Supabase auth user id IS the tenant id. Every graph and ingestion row keys
off it, and RLS policies compare against it, so resolving it in one place keeps
the two from ever disagreeing.

The per-request cache is here for a concrete reason. `onboarding_required` has
to read the profile before the view runs, and then the view reads it again — two
round trips to answer the same question, on a database where a round trip costs
more than the query. Caching the whole bundle on `g` means the decorator's read
IS the view's read.
"""
from __future__ import annotations

from flask import g, has_request_context, session

from packages.ingest import store


class NoTenant(RuntimeError):
    """No signed-in user. Routes behind `login_required` cannot hit this."""


def current_tenant() -> str:
    user = session.get("user") or {}
    tenant_id = user.get("id")
    if not tenant_id:
        raise NoTenant("No signed-in user.")
    return str(tenant_id)


def request_bundle() -> dict:
    """Profile, connections, funnel counts and runs — fetched at most once per request.

    Outside a request context (the ingestion worker thread) it simply queries,
    so the same call works in both places without the caller knowing which.
    """
    tenant_id = current_tenant()
    if not has_request_context():
        return store.profile_bundle(tenant_id)
    cached = getattr(g, "_careerit_bundle", None)
    if cached is not None and cached.get("_tenant") == tenant_id:
        return cached
    bundle = store.profile_bundle(tenant_id)
    bundle["_tenant"] = tenant_id
    g._careerit_bundle = bundle
    return bundle


def current_profile() -> dict | None:
    """The profile row, or None if this person has not been onboarded."""
    return request_bundle()["profile"]


def is_onboarded(profile: dict | None) -> bool:
    return bool(profile and profile.get("onboarded_at"))
