"""The Skill Inference routes, with the database stubbed out.

Guards and wiring only. What the engine *says* is covered in `test_answer.py`;
what matters here is that nobody reaches somebody else's thread, that the stream
is a real stream, and that a listing failure degrades the rail rather than the
page.
"""
import json

import pytest

from app.infer import routes as infer_routes
from packages.inference import modes
from packages.inference.modes import Mode
from packages.ingest import store


def bundle(profile: dict | None) -> dict:
    return {
        "profile": profile, "stage_counts": {}, "connections": {},
        "runs": [], "active_run": None,
    }


def profile_row(**overrides) -> dict:
    row = {
        "tenant_id": "t", "age_band": "professional", "goal": "job_change",
        "is_minor": False, "birth_year": 1994, "jurisdiction": "GB",
        "onboarded_at": "2026-07-01T00:00:00Z", "display_name": "ayaan",
        "domain_hint": None,
    }
    row.update(overrides)
    return row


@pytest.fixture
def onboarded(monkeypatch, signed_in):
    monkeypatch.setattr(
        store, "profile_bundle",
        lambda tenant_id, **kw: bundle(profile_row(tenant_id=tenant_id)),
    )
    monkeypatch.setattr(infer_routes.infer_store, "list_threads", lambda *a, **k: [])
    return signed_in


# --- the gates ----------------------------------------------------------------


def test_the_page_requires_a_signed_in_user(client):
    response = client.get("/infer")
    assert response.status_code == 302
    assert "/auth/login" in response.headers["Location"]


def test_the_page_requires_onboarding(monkeypatch, signed_in):
    monkeypatch.setattr(store, "profile_bundle", lambda tenant_id, **kw: bundle(None))
    response = signed_in.get("/infer")
    assert response.status_code == 302
    assert "/onboarding" in response.headers["Location"]


@pytest.mark.parametrize("path,method", [
    ("/infer/threads", "get"),
    ("/infer/threads", "post"),
    ("/infer/ask", "post"),
    ("/infer/tree/abc", "get"),
])
def test_the_api_answers_401_rather_than_redirecting(client, path, method):
    """A fetch cannot follow a redirect to an HTML login page."""
    response = getattr(client, method)(path, json={})
    assert response.status_code == 401
    assert response.get_json()["error"]


def test_an_empty_question_is_refused_before_any_work(onboarded):
    response = onboarded.post("/infer/ask", json={"question": "   "})
    assert response.status_code == 400
    assert "Ask something" in response.get_json()["error"]


def test_an_essay_is_refused(onboarded):
    response = onboarded.post("/infer/ask", json={"question": "x" * 1001})
    assert response.status_code == 400


def test_another_tenants_thread_is_not_reachable(monkeypatch, onboarded):
    """`get_thread` filters on tenant, so a miss is indistinguishable from absent."""
    monkeypatch.setattr(infer_routes.infer_store, "get_thread", lambda *a, **k: None)
    assert onboarded.get("/infer/threads/someone-elses").status_code == 404
    assert onboarded.post(
        "/infer/ask", json={"question": "hi", "thread_id": "someone-elses"}
    ).status_code == 404


# --- the page -----------------------------------------------------------------


def test_the_page_renders_with_the_starters(onboarded):
    """The default mode's starters are server-rendered.

    Not an implementation detail: the script swaps them when the mode changes,
    and a hero whose only affordance arrives with JavaScript breaks the promise
    the rest of this tab keeps.
    """
    response = onboarded.get("/infer")
    assert response.status_code == 200
    body = response.get_data(as_text=True)
    for starter in infer_routes.STARTERS[Mode.AUTO]:
        assert starter["label"] in body


def test_every_mode_is_offered_and_the_unbuilt_ones_are_marked(onboarded):
    """The picker lists all of them; the ones that cannot run say so."""
    body = onboarded.get("/infer").get_data(as_text=True)
    for spec in modes.picker():
        assert spec["label"] in body
    assert body.count(">soon<") == len([s for s in modes.picker() if not s["available"]])


def test_a_listing_failure_degrades_the_rail_not_the_page(monkeypatch, onboarded):
    def boom(*a, **k):
        raise RuntimeError("the database went away")

    monkeypatch.setattr(infer_routes.infer_store, "list_threads", boom)
    response = onboarded.get("/infer")
    assert response.status_code == 200
    assert "nothing asked yet" in response.get_data(as_text=True)


def test_the_tab_is_in_the_navigation(onboarded):
    assert 'href="/infer"' in onboarded.get("/infer").get_data(as_text=True)


# --- the stream ---------------------------------------------------------------


def frames(response):
    """Parse an SSE body into `[(event, data), ...]`."""
    out = []
    for chunk in response.get_data(as_text=True).split("\n\n"):
        name = data = None
        for line in chunk.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:].strip())
        if name:
            out.append((name, data))
    return out


@pytest.fixture
def streaming(monkeypatch, onboarded):
    """A thread that exists, and messages that go nowhere."""
    monkeypatch.setattr(
        infer_routes.infer_store, "create_thread",
        lambda tenant_id, **kw: {"id": "thread-1", "title": kw.get("title", "")},
    )
    monkeypatch.setattr(
        infer_routes.infer_store, "get_thread",
        lambda tenant_id, thread_id: {"id": thread_id, "title": "t"},
    )
    monkeypatch.setattr(infer_routes.infer_store, "history_for", lambda *a, **k: [])
    monkeypatch.setattr(infer_routes.infer_store, "add_message", lambda *a, **k: {})
    return onboarded


def test_the_stream_reports_every_stage_then_the_answer(monkeypatch, streaming):
    from packages.inference.answer import Answer
    from packages.inference.intent import Intent

    def fake_ask(tenant_id, question, **kw):
        on_stage = kw.get("on_stage")
        on_stage("rewrite", {"question": question})
        on_stage("searched", {"unique": 4, "channels": {"vector": 4, "fts": 2}})
        return Answer(question=question, text="You built it.", intent=Intent.INFER_SKILLS,
                      tree={"tree": {"id": "r"}, "nodes": 1, "truncated": 0})

    monkeypatch.setattr(infer_routes.answer_mod, "ask", fake_ask)

    response = streaming.post("/infer/ask", json={"question": "what can I do?"})
    assert response.status_code == 200
    assert response.mimetype == "text/event-stream"

    events = frames(response)
    names = [name for name, _ in events]
    assert names[0] == "open"
    assert names[-1] == "close"
    assert "stage" in names and "answer" in names

    stages = [d["name"] for n, d in events if n == "stage"]
    assert stages == ["rewrite", "searched"]

    payload = next(d for n, d in events if n == "answer")
    assert payload["text"] == "You built it."
    assert payload["thread_id"] == "thread-1"
    assert payload["tree"]["nodes"] == 1


def test_an_engine_failure_becomes_an_error_event_not_a_500(monkeypatch, streaming):
    def boom(*a, **k):
        raise RuntimeError("the graph is on fire")

    monkeypatch.setattr(infer_routes.answer_mod, "ask", boom)

    response = streaming.post("/infer/ask", json={"question": "what can I do?"})
    assert response.status_code == 200
    events = dict((n, d) for n, d in frames(response))
    assert "the graph is on fire" in events["error"]["error"]
    assert "close" in events


def test_a_persistence_failure_does_not_withhold_the_answer(monkeypatch, streaming):
    from packages.inference.answer import Answer
    from packages.inference.intent import Intent

    def add_message(*a, **k):
        if k.get("role") == "assistant":
            raise RuntimeError("disk full")
        return {}

    monkeypatch.setattr(infer_routes.infer_store, "add_message", add_message)
    monkeypatch.setattr(
        infer_routes.answer_mod, "ask",
        lambda tenant_id, question, **kw: Answer(
            question=question, text="Still an answer.", intent=Intent.GENERAL
        ),
    )

    events = dict((n, d) for n, d in frames(
        streaming.post("/infer/ask", json={"question": "q"})
    ))
    assert events["answer"]["text"] == "Still an answer."


def test_the_stream_is_not_buffered_by_a_proxy(monkeypatch, streaming):
    from packages.inference.answer import Answer
    from packages.inference.intent import Intent

    monkeypatch.setattr(
        infer_routes.answer_mod, "ask",
        lambda tenant_id, question, **kw: Answer(question=question, text="ok",
                                                 intent=Intent.GENERAL),
    )
    response = streaming.post("/infer/ask", json={"question": "q"})
    assert response.headers["X-Accel-Buffering"] == "no"
    assert "no-cache" in response.headers["Cache-Control"]
