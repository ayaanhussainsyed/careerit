"""Routing: which machine answers a question.

The interesting cases are not "does the regex match". They are the four places
where routing can be quietly wrong in a way nobody notices:

  - an unbuilt mode is detected and then *used*, which crashes or, worse,
    answers a market question out of the graph;
  - an explicit choice is second-guessed, making the picker a suggestion;
  - a question with both a market word and a gap word lands on the wrong one;
  - the router pays for a model call that cannot change the outcome.
"""
import pytest

from packages.agents import client as agents
from packages.inference.modes import (
    AVAILABLE,
    ORDER,
    SPECS,
    Mode,
    parse,
    picker,
    route,
)


# --- the invariant ------------------------------------------------------------


def test_auto_is_never_something_that_can_run():
    """`AUTO` is the absence of a choice, not a pipeline.

    It is `available` because the picker offers it, and excluded from
    `AVAILABLE` because nothing can be routed to it. Conflating the two made the
    router believe a second mode existed and call a model to choose between one
    option.
    """
    assert Mode.AUTO not in AVAILABLE
    assert SPECS[Mode.AUTO].available is True


@pytest.mark.parametrize("question", [
    "what pays best in my field",
    "write my résumé for this role",
    "am I ready for a senior backend job",
    "what am I credited with",
    "",
    "hello",
])
def test_routing_only_ever_lands_on_a_mode_that_can_run(monkeypatch, question):
    """The whole point of `_land`. Nothing else in the module is allowed to
    return a mode that has no pipeline behind it."""
    monkeypatch.setattr(agents, "is_available", lambda: False)
    assert route(question).mode in AVAILABLE


def test_every_mode_has_a_spec_and_a_place_in_the_picker():
    assert set(SPECS) == set(Mode)
    assert set(ORDER) == set(Mode)
    assert [p["value"] for p in picker()] == [m.value for m in ORDER]


# --- explicit choices ---------------------------------------------------------


def test_an_explicit_choice_is_obeyed():
    r = route("what does the market want", requested="skill")
    assert r.mode is Mode.SKILL
    assert r.basis == "explicit"
    assert not r.redirected


def test_an_explicit_choice_of_an_unbuilt_mode_is_reported_not_run():
    r = route("anything at all", requested="resume")
    assert r.mode is Mode.SKILL           # what actually ran
    assert r.detected is Mode.RESUME      # what was asked for
    assert r.redirected
    assert "Résumé" in r.note


def test_a_built_mode_chosen_explicitly_actually_runs():
    for value, mode in (("market", Mode.MARKET), ("gap", Mode.GAP)):
        r = route("anything at all", requested=value)
        assert r.mode is mode
        assert not r.redirected
        assert r.note == ""


def test_an_unrecognised_mode_behaves_as_no_choice():
    """It arrives from a form field. A bad value must not raise on the request
    path, and must not be honoured either."""
    assert parse("nonsense") is Mode.AUTO
    assert parse(None) is Mode.AUTO
    assert route("what am I credited with", requested="nonsense").basis != "explicit"


# --- detection ----------------------------------------------------------------


@pytest.mark.parametrize("question,expected", [
    ("write my résumé for this role", Mode.RESUME),
    ("tailor my CV to this posting", Mode.RESUME),
    ("draft a cover letter", Mode.RESUME),
    ("am I ready for a senior backend role", Mode.GAP),
    ("what's missing for this job", Mode.GAP),
    ("what should I learn", Mode.GAP),
    ("compare me against three roles", Mode.GAP),
    ("which skills are rising in my field", Mode.MARKET),
    ("what pays best right now", Mode.MARKET),
    ("who is hiring for Rust", Mode.MARKET),
    ("pull the requirements out of this job description", Mode.MARKET),
])
def test_the_rules_detect_the_right_mode(question, expected):
    assert route(question).detected is expected


@pytest.mark.parametrize("question", [
    "what skills am I credited with",
    "do I have evidence for Kubernetes",
    "what is my strongest evidence for Python, ranked",
    "what kind of engineer am I",
    "what did my profile look like in March",
    "show me the graph",
])
def test_graph_questions_stay_on_skill_inference(question):
    r = route(question)
    assert r.detected is Mode.SKILL
    assert not r.redirected


def test_a_gap_question_wins_over_a_market_word_in_it():
    """"gaps ... against the market" names the market and is still a gap
    question — the market is the yardstick, not the subject."""
    r = route("what gaps do I have against the current market?")
    assert r.detected is Mode.GAP


def test_an_attached_job_description_routes_before_the_words_do():
    """"thoughts?" over a pasted posting is a gap question, and no regex over
    the sentence could ever know that."""
    r = route("thoughts?", attachment_hints=("job_description",))
    assert r.detected is Mode.GAP
    assert r.basis == "rules"


def test_an_ordinary_attachment_does_not_route():
    assert route("what am I credited with", attachment_hints=("document",)).detected is Mode.SKILL


# --- continuity ---------------------------------------------------------------


def test_a_follow_up_with_no_signal_stays_in_the_mode_it_is_continuing():
    """"why?" after a gap answer is still a gap question. Routing it to the
    default would silently end the conversation and start a new one somewhere
    else, which is the most disorienting thing a multi-mode chat can do."""
    r = route("why?", previous=Mode.SKILL)
    assert r.mode is Mode.SKILL
    assert r.basis == "continuity"


def test_a_question_that_names_its_own_mode_beats_continuity():
    """Somebody in a résumé thread asking what they are credited with is asking
    a graph question. Stickiness must not be able to swallow that."""
    r = route("what am I credited with?", previous=Mode.SKILL)
    assert r.basis == "intent"

    r = route("which skills are rising in my field?", previous=Mode.SKILL)
    assert r.detected is Mode.MARKET
    assert r.basis == "rules"


def test_continuity_never_resurrects_a_mode_that_cannot_run():
    """`previous` is the mode that RAN, so it is always available — but a stale
    or hand-edited value must not become a way round `AVAILABLE`."""
    r = route("why?", previous="resume")
    assert r.mode in AVAILABLE
    assert r.basis == "default"


def test_an_unknown_previous_mode_is_ignored():
    assert route("why?", previous="nonsense").basis == "default"
    assert route("why?", previous=None).basis == "default"


def test_continuity_carries_a_market_thread_forward():
    """Follow-ups in a market conversation stay in market. Without this, "and
    the pay?" leaves the mode it is a follow-up to."""
    for follow_up in ("why?", "and the pay?", "go on"):
        assert route(follow_up, previous=Mode.MARKET).mode is Mode.MARKET


def test_continuity_is_consulted_before_the_model(monkeypatch):
    """A bare follow-up must never reach a classifier that cannot see the turn
    it is following up on — and must not pay 15-30s to be guessed at."""
    def boom(*a, **k):
        raise AssertionError("continuity should have answered this")

    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(agents, "complete_json", boom)
    assert route("so what about that one", previous=Mode.MARKET).basis == "continuity"


# --- the model path -----------------------------------------------------------


def test_a_terse_question_is_not_worth_a_routing_call(monkeypatch):
    """A routing call is 15-30s on this deployment. "ok" carries no signal for a
    classifier to find, and the default is already right for it."""
    def boom(*a, **k):
        raise AssertionError("the router called a model it did not need")

    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(agents, "complete_json", boom)

    assert route("mmm").mode is Mode.SKILL
    assert route("ok then").basis == "default"


def test_a_substantial_unrouted_question_does_reach_the_model(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(
        agents, "complete_json",
        lambda *a, **k: SimpleNamespace(data={"mode": "market", "why": "about the field"}),
    )
    r = route("anything worth picking up in rust these days")
    assert r.mode is Mode.MARKET
    assert r.basis == "model"


def test_the_router_falls_back_to_rules_when_the_model_fails(monkeypatch):
    """A router failure narrows routing; it must never take an answer down."""
    monkeypatch.setattr(agents, "is_available", lambda: True)

    def fail(*a, **k):
        raise agents.ModelError("upstream is down")

    monkeypatch.setattr(agents, "complete_json", fail)
    r = route("something the rules have no opinion about at all")
    assert r.mode is Mode.SKILL
    assert r.basis == "default"


def test_a_model_naming_a_built_mode_is_honoured(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(
        agents, "complete_json",
        lambda *a, **k: SimpleNamespace(data={"mode": "skill", "why": "about them"}),
    )
    r = route("zzz zzz zzz zzz zzz")
    assert r.mode is Mode.SKILL
    assert r.basis == "model"


def test_a_model_naming_an_unbuilt_mode_is_still_not_run(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(
        agents, "complete_json",
        lambda *a, **k: SimpleNamespace(data={"mode": "resume", "why": "wants a file"}),
    )
    r = route("zzz zzz zzz zzz zzz")
    assert r.detected is Mode.RESUME
    assert r.mode is Mode.SKILL
    assert r.note


def test_a_model_returning_rubbish_abstains(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(agents, "is_available", lambda: True)
    monkeypatch.setattr(
        agents, "complete_json",
        lambda *a, **k: SimpleNamespace(data={"mode": "telepathy"}),
    )
    assert route("zzz zzz zzz zzz zzz").basis == "default"


# --- the bank -----------------------------------------------------------------


def test_the_routing_bank_routes_cleanly():
    """`flask route --bank` is the tool for checking routing by hand. Running the
    same battery here means it cannot rot between the times somebody remembers
    to run it."""
    from packages.inference.cli import BANK

    wrong = [
        (question, expected.value, route(question).detected.value)
        for question, expected in BANK
        if route(question).detected is not expected
    ]
    assert not wrong, f"misrouted: {wrong}"


def test_the_bank_covers_every_mode_that_can_be_detected():
    from packages.inference.cli import BANK

    covered = {expected for _, expected in BANK}
    assert covered == set(Mode) - {Mode.AUTO}


# --- the trace ----------------------------------------------------------------


def test_the_trace_records_both_what_was_asked_and_what_ran():
    trace = route("what pays best", requested="auto").to_trace()
    assert trace["requested"] == "auto"
    assert trace["detected"] == "market"
    assert trace["mode"] == "market"
    assert trace["redirected"] is False


def test_the_trace_shows_a_redirect_when_one_happened():
    trace = route("write my résumé for this role").to_trace()
    assert trace["detected"] == "resume"
    assert trace["mode"] == "skill"
    assert trace["redirected"] is True
