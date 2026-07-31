"""Backoff: what the client does when the API says "not now".

Found the hard way. On an exhausted daily quota OpenAI returns 429 with a
`retry-after` measured in tens of minutes, and the client slept for it — so a
request that should have degraded to the deterministic path in under a second
sat in `time.sleep()` for twenty-nine minutes instead. Every caller in this
codebase has a deterministic fallback; none of them can reach it while the
client is asleep.
"""
import httpx
import pytest

from packages.agents import client as agents


#: Captured at import, before conftest's `no_model` guard stubs it out. This is
#: the one file that tests `_post` itself rather than calling through it, so the
#: guard has to come off — and nothing here reaches a network, because every
#: test replaces `httpx.Client` with a scripted double.
_REAL_POST = agents._post


@pytest.fixture(autouse=True)
def real_post(monkeypatch):
    monkeypatch.setattr(agents, "_post", _REAL_POST)


class FakeResponse:
    def __init__(self, status, headers=None, body='{"ok": true}'):
        self.status_code = status
        self.headers = headers or {}
        self.text = body

    def json(self):
        return {"choices": [{"message": {"content": self.text}}]}


class FakeClient:
    """Stands in for httpx.Client, returning a scripted sequence."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def post(self, *a, **kw):
        self.calls += 1
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.fixture
def no_sleeping(monkeypatch):
    """Record what the client would have slept for, without sleeping."""
    slept = []
    monkeypatch.setattr(agents.time, "sleep", lambda s: slept.append(s))
    return slept


def run(monkeypatch, responses, **kw):
    fake = FakeClient(responses)
    monkeypatch.setattr(agents.httpx, "Client", lambda **_: fake)
    return fake


# --- retry-after parsing ------------------------------------------------------


def test_both_retry_after_headers_are_read():
    """OpenAI sends the millisecond form on rate limits; only reading the
    second form meant it was silently ignored."""
    assert agents._retry_after(FakeResponse(429, {"retry-after-ms": "2500"})) == 2.5
    assert agents._retry_after(FakeResponse(429, {"retry-after": "30"})) == 30.0
    assert agents._retry_after(FakeResponse(429, {})) is None


def test_an_http_date_retry_after_is_ignored_rather_than_crashing():
    header = {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}
    assert agents._retry_after(FakeResponse(429, header)) is None


# --- the behaviour that matters -----------------------------------------------


def test_a_long_rate_limit_gives_up_instead_of_sleeping(monkeypatch, no_sleeping):
    """The real failure: "try again in 28m48s" on a 20-second budget."""
    fake = run(monkeypatch, [FakeResponse(429, {"retry-after": "1728"}, "quota")])

    with pytest.raises(agents.ModelUnavailable) as excinfo:
        agents._post({"model": "gpt-4.1-mini"}, "key", timeout=20, retries=2)

    assert "rate-limited" in str(excinfo.value)
    assert no_sleeping == [], "it must not sleep at all"
    assert fake.calls == 1, "and must not try again"


def test_a_short_rate_limit_is_waited_out(monkeypatch, no_sleeping):
    """A brief 429 is exactly what backoff is for."""
    fake = run(monkeypatch, [
        FakeResponse(429, {"retry-after": "2"}),
        FakeResponse(200),
    ])
    agents._post({"model": "gpt-4.1-mini"}, "key", timeout=20, retries=2)
    assert no_sleeping == [2.0]
    assert fake.calls == 2


def test_the_sleep_is_capped_even_when_the_server_asks_for_less_than_the_budget(
    monkeypatch, no_sleeping
):
    """Eight seconds is the ceiling on any single backoff."""
    run(monkeypatch, [FakeResponse(429, {"retry-after": "15"}), FakeResponse(200)])
    agents._post({"model": "gpt-5-mini"}, "key", timeout=120, retries=2)
    assert no_sleeping == [8.0]


def test_a_rate_limit_raises_unavailable_so_callers_degrade(monkeypatch, no_sleeping):
    """`ModelUnavailable` is the signal every caller already handles by falling
    back to its deterministic path — which is the right outcome for "no quota"."""
    run(monkeypatch, [FakeResponse(429, {"retry-after": "9999"})])
    with pytest.raises(agents.ModelUnavailable):
        agents._post({"model": "gpt-4.1-mini"}, "key", timeout=30, retries=4)


def test_a_500_still_backs_off_exponentially(monkeypatch, no_sleeping):
    run(monkeypatch, [FakeResponse(500), FakeResponse(500), FakeResponse(200)])
    agents._post({"model": "gpt-4.1-mini"}, "key", timeout=60, retries=3)
    assert no_sleeping == [1.0, 2.0]


def test_a_400_is_not_retried(monkeypatch, no_sleeping):
    fake = run(monkeypatch, [FakeResponse(400, {}, "bad request")])
    with pytest.raises(agents.ModelError):
        agents._post({"model": "gpt-4.1-mini"}, "key", timeout=60, retries=4)
    assert fake.calls == 1
    assert no_sleeping == []


def test_a_network_error_retries_up_to_the_stage_limit(monkeypatch, no_sleeping):
    fake = run(monkeypatch, [
        httpx.ConnectError("dropped"),
        httpx.ConnectError("dropped"),
    ])
    with pytest.raises(agents.ModelError):
        agents._post({"model": "gpt-4.1-mini"}, "key", timeout=20, retries=2)
    assert fake.calls == 2


def test_interactive_stages_retry_fewer_times_than_batch_ones():
    """Shorter timeouts multiplied by four attempts is the same wait rearranged."""
    for stage in (agents.Stage.REWRITE, agents.Stage.RERANK,
                  agents.Stage.INFER, agents.Stage.CRITIC):
        assert agents.POLICY[stage].max_retries < agents.MAX_RETRIES
