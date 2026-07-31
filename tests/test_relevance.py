"""The ownership gate, rules layer only — no network.

This is the filter that decides whether something belongs to the person at all,
and it runs before quality is ever considered. A beautifully written account of
somebody else's career should not be scored on its merits and then filed under
yours.

The asymmetry the whole module is tuned around: wrongly rejecting something
erases a real piece of a person's history and they never find out why; wrongly
keeping something adds one weak item, which the tier system marks unproven
anyway. Every test below is really a test of which way an ambiguous case falls.
"""
import pytest

from packages.ingest.relevance import MIN_REAL_WORDS, check, inspect

REAL = (
    "I designed a split test on the payment step and ran it for three weeks, "
    "segmenting results by device before deciding which variant to ship."
)


# --- what the rules catch for free -------------------------------------------


@pytest.mark.parametrize("relation", [
    "grandmother", "mother", "father", "sister", "friend", "colleague", "boss",
])
def test_somebody_elses_work_is_caught_by_grammar(relation):
    """Ownership is unusually legible in a possessive. No model required."""
    text = (
        f"My {relation}'s portfolio, built up between 1974 and 1998, covering "
        "landscape work and several commissions for local businesses across "
        "the county during that time."
    )
    verdict = inspect("Portfolio", text)
    assert verdict is not None and not verdict.belongs
    assert verdict.whose == "other"
    assert relation in verdict.reason


def test_sustained_third_person_is_caught():
    text = (
        "She completed her dissertation on coastal erosion in 2019. Her fieldwork "
        "covered eleven sites across two counties and her findings were cited by "
        "the council. She now leads the marine unit and supervises four students."
    )
    verdict = inspect("Research", text)
    assert verdict is not None and not verdict.belongs


def test_first_person_anywhere_defeats_the_third_person_rule():
    """Plenty of real writing says "she asked me to". The rule must not fire on it."""
    text = (
        "She asked me to rebuild the reporting pipeline, so I rewrote the nightly "
        "job and added the retry logic her team had been missing. Her deadline was "
        "the quarter end and we hit it with a week to spare."
    )
    assert inspect("Pipeline", text) is None, "this is the writer's own work"


@pytest.mark.parametrize("junk", [
    "asdf asdf asdf asdf asdf asdf asdf asdf asdf asdf asdf asdf asdf asdf",
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod "
    "tempor incididunt ut labore et dolore magna aliqua enim ad minim veniam.",
    "test test test test test test test test test test test test test test",
    "aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa aaaa",
])
def test_someone_playing_with_the_box_is_caught(junk):
    verdict = inspect("", junk)
    assert verdict is not None and not verdict.belongs


def test_something_too_short_to_say_anything_is_caught():
    verdict = inspect("", "did some stuff at work")
    assert verdict is not None and not verdict.belongs
    assert str(MIN_REAL_WORDS) not in verdict.reason, "the reason is for a human"


# --- what the rules must NOT catch -------------------------------------------


def test_real_work_passes_straight_through():
    assert inspect("Checkout rebuild", REAL) is None


@pytest.mark.parametrize("text", [
    # A hobby is skill. The profile is not restricted to paid employment.
    "I have been baking sourdough for two years. I built a spreadsheet tracking "
    "hydration against crumb structure and worked out my starter was underfed.",
    # Caring work, unpaid, and real.
    "I coordinate my father's care between three visiting services and keep the "
    "medication schedule they all work from. I rewrote it after a missed dose.",
    # A failure still evidences the doing.
    "I spent four months building a scheduling tool nobody used. I had not asked "
    "anyone what they needed first, which I would do differently now.",
])
def test_the_rules_do_not_reject_unusual_but_real_work(text):
    """Each of these has a surface feature that a blunter rule would catch."""
    assert inspect("", text) is None


def test_a_possessive_yields_to_the_writer_doing_something():
    """"I coordinate my father's care" is the writer's work, not their father's.

    The first version rejected it on the possessive alone, which would have
    erased unpaid caring work — the kind a career product is least likely to
    hear about and most likely to undervalue. A first-person action anywhere in
    the text now overrides the possessive.
    """
    assert inspect(
        "Care coordination",
        "I coordinate my father's care between three services and rewrote the "
        "medication schedule they all work from after a missed dose.",
    ) is None


def test_the_possessive_still_fires_when_the_writer_did_nothing():
    """The override must not defeat the rule it is qualifying."""
    verdict = inspect(
        "Portfolio",
        "My grandmother's watercolour portfolio, painted between 1974 and 1998, "
        "covering landscape work and several commissions for local businesses "
        "around the county over that period.",
    )
    assert verdict is not None and verdict.whose == "other"


# --- the whole gate, rules only ----------------------------------------------


def test_nothing_is_rejected_by_silence():
    """An item nobody judged is kept. An outage must not prune a profile."""
    result = check([("a", "Checkout", REAL)], use_model=False)
    assert result.kept == ["a"]
    assert result.verdicts["a"].belongs


def test_every_item_gets_exactly_one_verdict():
    items = [(f"id-{i}", "t", REAL) for i in range(5)]
    result = check(items, use_model=False)
    assert set(result.verdicts) == {f"id-{i}" for i in range(5)}
    assert len(result.kept) + len(result.rejected) == 5


def test_rejections_carry_a_reason_a_person_would_accept():
    """It is shown verbatim on the evidence page under "things we skipped"."""
    result = check(
        [("a", "Portfolio",
          "My grandmother's watercolour portfolio, painted between 1974 and 1998, "
          "covering landscape work and several commissions for local businesses.")],
        use_model=False,
    )
    reason = result.rejected[0].reason
    assert "grandmother" in reason
    assert "regex" not in reason and "possessive" not in reason


def test_an_empty_batch_is_not_an_error():
    result = check([], use_model=False)
    assert result.kept == [] and result.rejected == []


# --- the rejections that made the app look broken ----------------------------


REALLY_YOURS = [
    # A founder describing what they built. Rejected as "describes a product,
    # not your personal work" — a category error: your company is you.
    ("Diadrome AI is a harness for long-running agentic workflows. It handles "
     "retries, checkpointing and evaluation so agents run for hours unsupervised."),
    # A claim with nothing attached. Rejected as "personal claims without
    # artifacts" — but unproven is a tier, not a reason to delete something.
    ("I have done 13+ hackathons, winning all of them. Most are posted on my "
     "LinkedIn. I also do AI research and have a few preprints out."),
    # Present tense. Rejected as "a fragment with no clear deliverable".
    ("I am also working on a startup of mine called Diadrome AI available at "
     "diadrome.tech which is a harness for running long agentic tasks reliably."),
]


@pytest.mark.parametrize("text", REALLY_YOURS)
def test_the_rules_keep_what_the_model_was_throwing_away(text):
    assert inspect("", text) is None


@pytest.mark.parametrize("kind", ["notes", "resume_upload", "personal_site", "github"])
def test_things_you_handed_over_are_not_second_guessed(kind):
    """When the person typed it, picked it, or gave us the address, ownership is
    settled before anything reads a word. Asking a model produced answers like
    "describes a product, not your personal work" about somebody's own site."""
    result = check([("a", "About", REALLY_YOURS[0])], use_model=True, source_kind=kind)
    assert result.escalated == 0, f"{kind} should not need a model to prove it is theirs"
    assert result.verdicts["a"].belongs


def test_a_listed_drive_still_gets_judged():
    """The exemption is about how we got it, not about being lenient."""
    from packages.ingest.relevance import OWNERSHIP_IS_GIVEN

    assert "gdrive" not in OWNERSHIP_IS_GIVEN
    assert "notes" in OWNERSHIP_IS_GIVEN


def test_the_grandmother_is_still_caught_from_a_hand_typed_note():
    """Skipping the model must not skip the check that mattered."""
    result = check(
        [("a", "Portfolio",
          "My grandmother's watercolour portfolio, painted between 1974 and 1998, "
          "covering landscape work and several commissions for local businesses.")],
        use_model=True, source_kind="notes",
    )
    assert not result.verdicts["a"].belongs


# --- a body we have not fetched yet ------------------------------------------


class TestBodyPending:
    """The bug that made GitHub contribute nothing to anybody's graph.

    A repository is enumerated as a name; its README is fetched two stages
    later. Judging the name against MIN_REAL_WORDS measured our own fetch order
    and rejected every repository with "too short to describe anything" before a
    line of it was read.
    """

    @pytest.mark.parametrize("name", [
        "careerit", "agentit-main", "dotfiles", "Diadrome-AI-orchestrator",
    ])
    def test_a_repository_name_is_not_judged_for_length(self, name):
        assert inspect(name, None, body_pending=True) is None

    def test_the_same_name_is_rejected_when_that_is_all_there_will_ever_be(self):
        """Proves the flag is doing the work, not a loosened rule."""
        verdict = inspect("careerit", None)
        assert verdict is not None and not verdict.belongs
        assert "too short" in verdict.reason

    @pytest.mark.parametrize("junk", ["asdf", "lorem ipsum dolor sit amet"])
    def test_test_input_is_still_caught_with_a_body_pending(self, junk):
        """The volume rules are suspended; the junk rules are not."""
        verdict = inspect(junk, None, body_pending=True)
        assert verdict is not None and not verdict.belongs

    def test_somebody_elses_work_is_still_caught_with_a_body_pending(self):
        verdict = inspect(
            "notes", "my grandmother's watercolours, shown at the village fair",
            body_pending=True,
        )
        assert verdict is not None and verdict.whose == "other"

    def test_a_pending_item_is_kept_rather_than_sent_to_a_model(self):
        """There is nothing to show a model but a filename, and a model asked to
        judge a filename invents a rationale for whichever way it guesses."""
        result = check(
            [("a1", "careerit", None), ("a2", "dotfiles", None)],
            use_model=True, source_kind="gdrive", body_pending=True,
        )
        assert set(result.kept) == {"a1", "a2"}
        assert result.escalated == 0
