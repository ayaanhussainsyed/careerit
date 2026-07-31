"""Shared test fixtures.

The app is built with the `testing` config, which supplies its own SECRET_KEY so
sessions work without a `.env`. Supabase is deliberately left unconfigured —
every test that touches auth stubs `AuthService`, so no test makes a network
call.

The offline suite is kept offline by a guard rather than by discipline. A view
that starts reading a new table, or a stub that names a function the code no
longer calls, otherwise turns a fast unit test into a slow network one that
still passes — until it does not, somewhere unrelated, on someone else's
machine. `no_database` makes that a loud, immediate failure that names the fix.
"""
import pytest

from app import create_app
from app.services.auth_service import AuthResult


@pytest.fixture(autouse=True)
def no_database(request, monkeypatch):
    """Every non-integration test is forbidden from opening a connection."""
    if request.node.get_closest_marker("integration"):
        return

    from packages.graph import db

    def refuse(*args, **kwargs):
        raise AssertionError(
            "This test opened a database connection. The offline suite must not "
            "touch the network: stub the `packages.ingest.store` function the "
            "view actually calls, or mark the test `integration`."
        )

    monkeypatch.setattr(db, "_get_pool", refuse)
    monkeypatch.setattr(db.psycopg, "connect", refuse)


@pytest.fixture(autouse=True)
def no_model(request, monkeypatch):
    """And no live model calls, for the same reason and by the same means.

    `no_database` already makes the point: a suite kept offline by discipline
    is a suite that is offline until somebody forgets. The model half of that
    guard was missing, and it cost a real afternoon — a rerank test that never
    stubbed `is_available()` quietly issued a request to OpenAI on every run.
    It passed, so nothing complained; it just made the offline suite depend on
    a network, and when that network went flaky the whole suite hung instead of
    failing.

    Patched at the two functions that actually open a socket, so any test that
    legitimately stubs `complete_json` or `is_available` is unaffected.
    """
    if request.node.get_closest_marker("integration"):
        return

    from packages.agents import client
    from packages.graph import embeddings

    def refuse(*args, **kwargs):
        raise AssertionError(
            "This test called a model. The offline suite must not touch the "
            "network: stub `agents.complete_json`, or set `is_available()` to "
            "False to exercise the deterministic path, or mark the test "
            "`integration`."
        )

    monkeypatch.setattr(client, "_post", refuse)
    monkeypatch.setattr(embeddings, "embed", refuse)


@pytest.fixture
def app():
    return create_app("testing")


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def signed_in(client):
    """A client with an established session, bypassing the auth round-trip."""
    with client.session_transaction() as sess:
        sess["user"] = {"id": "user-1", "email": "ayaan@example.com"}
        sess["access_token"] = "access-1"
        sess["refresh_token"] = "refresh-1"
    return client


@pytest.fixture
def auth_result():
    """A successful sign-in/sign-up result (session present => logged straight in)."""
    return AuthResult(
        user={"id": "user-1", "email": "ayaan@example.com"},
        session={"access_token": "access-1", "refresh_token": "refresh-1"},
    )
