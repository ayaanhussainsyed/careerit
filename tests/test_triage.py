"""Stage 3's deterministic scorer.

Two failure modes this guards against, and the first one already happened:

  1. Scoring provenance twice — once as the tier and again as everything the
     tier implies — so self-authored work could never clear the bar. A user
     pasted a substantial, structured account of real work and it scored 0.0.
  2. Second-guessing an explicit submission. Triage exists to sift ten thousand
     files nobody chose. A file the user hand-picked is already curated.
"""
from datetime import datetime, timedelta, timezone

from packages.ingest.artifact import Artifact
from packages.ingest.triage import (
    CONFIDENT_DROP,
    CONFIDENT_KEEP,
    KEEP_THRESHOLD,
    score,
    triage_rules,
)

NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)


def artifact(**kwargs) -> Artifact:
    base = dict(source_kind="document_upload", source_id="x", title="Quarterly plan")
    base.update(kwargs)
    return Artifact(**base)


# --- the two regressions -----------------------------------------------------


def test_a_deliberately_submitted_note_is_never_dropped():
    """The regression that started this file.

    A short self-reported note scores badly on every provenance axis, which is
    correct — it IS weak evidence. But the person typed it and pressed a button,
    and dropping their single input with "only 83 words" is both rude and wrong.
    The tier still says what it can prove; that is where the honesty lives.
    """
    thin = artifact(
        source_kind="notes", tier="d",
        signals={"word_count": 83, "self_reported": True, "user_submitted": True},
    )
    value, reason = score(thin)
    assert value >= KEEP_THRESHOLD, reason
    assert "gave us this directly" in reason


def test_a_direct_submission_never_reaches_the_model():
    """The first version of the floor set 0.55 — dead centre of the escalation
    band — so every hand-typed note went to the model anyway, and the model
    dropped things like "I'm building a startup called X" as "a personal note
    with no clear deliverable". A floor the next stage can overrule is not one.
    """
    from packages.ingest.triage import CONFIDENT_DROP, CONFIDENT_KEEP, is_direct

    given = artifact(source_kind="notes", tier="d",
                     signals={"word_count": 38, "user_submitted": True})
    value, _ = score(given)
    assert value >= CONFIDENT_KEEP, "must sit above the escalation band, not inside it"
    assert not (CONFIDENT_DROP <= value < CONFIDENT_KEEP)
    assert is_direct(given)


def test_something_we_found_ourselves_is_still_judged():
    """The exemption is for things a person handed over, not everything."""
    from packages.ingest.triage import is_direct

    found = artifact(source_kind="gdrive", tier="c", signals={"word_count": 38})
    assert not is_direct(found)
    assert score(found)[0] < 0.9


def test_the_same_note_without_the_submission_flag_would_be_dropped():
    """Proves the floor above is doing the work, not an accidentally lax scorer."""
    bulk = artifact(source_kind="notes", tier="d",
                    signals={"word_count": 83, "self_reported": True})
    assert score(bulk)[0] < KEEP_THRESHOLD


def test_tier_d_bulk_content_can_still_be_worth_reading():
    """Triage answers 'is a full read worth it', not 'can this be cited'.

    A long, corroborated Tier D artifact is worth reading precisely so the
    profile can say the work is unproven and name what would prove it.
    """
    substantial = artifact(
        tier="d", collaborator_count=3, revision_count=22,
        first_touched_at=NOW - timedelta(days=30), last_touched_at=NOW,
        signals={"word_count": 2400},
    )
    assert score(substantial)[0] >= KEEP_THRESHOLD


# --- ordering ----------------------------------------------------------------


def test_corroboration_raises_the_score():
    bare = artifact(tier="c", signals={"word_count": 300})
    backed = artifact(tier="c", collaborator_count=4, revision_count=30,
                      signals={"word_count": 300})
    assert score(backed)[0] > score(bare)[0]


def test_a_stronger_tier_scores_higher_all_else_equal():
    weak = artifact(tier="d", signals={"word_count": 500})
    strong = artifact(tier="a", signals={"word_count": 500})
    assert score(strong)[0] > score(weak)[0]


def test_an_uninformative_title_is_penalised():
    named = artifact(title="Ward discharge protocol", tier="c", signals={"word_count": 500})
    generic = artifact(title="Copy of Untitled document", tier="c", signals={"word_count": 500})
    assert score(named)[0] > score(generic)[0]


def test_structure_counts_for_plain_text():
    flat = artifact(tier="d", signals={"word_count": 500})
    organised = artifact(tier="d", signals={"word_count": 500, "structured_blocks": 6})
    assert score(organised)[0] > score(flat)[0]


def test_repository_signals_are_scored():
    """A repo has no word count, so without these every repo scores identically."""
    quiet = artifact(source_kind="github", tier="a", revision_count=12, signals={})
    popular = artifact(source_kind="github", tier="a", revision_count=12,
                       signals={"stars": 400, "authored_share": 0.9})
    assert score(popular)[0] > score(quiet)[0]


# --- the reason string -------------------------------------------------------


def test_the_reason_names_numbers_not_the_score():
    """It is shown to the user verbatim. '3 revisions, 40 words' explains a
    decision; '0.31' does not."""
    _, reason = score(artifact(tier="c", collaborator_count=5, revision_count=30,
                               signals={"word_count": 2000}))
    assert "5 contributors" in reason
    assert "30 revisions" in reason
    assert "0." not in reason


def test_every_artifact_gets_exactly_one_verdict():
    pairs = [(f"id-{i}", artifact(source_id=str(i), tier="c")) for i in range(5)]
    verdicts = triage_rules(pairs)
    assert set(verdicts) == {f"id-{i}" for i in range(5)}


# --- the escalation band -----------------------------------------------------


def test_the_escalation_band_is_a_real_middle():
    """Rules settle the obvious cases; the model only sees what they cannot.

    If the thresholds collapsed onto each other, every item would escalate and
    the token bill would scale with volume instead of ambiguity.
    """
    assert CONFIDENT_DROP < KEEP_THRESHOLD < CONFIDENT_KEEP
    assert CONFIDENT_KEEP - CONFIDENT_DROP >= 0.3


def test_scores_stay_in_range():
    extremes = [
        artifact(tier="a", collaborator_count=50, revision_count=500,
                 first_touched_at=NOW - timedelta(days=900), last_touched_at=NOW,
                 signals={"word_count": 90_000, "stars": 9_000, "authored_share": 1.0}),
        artifact(tier="d", title="", signals={"word_count": 3}),
    ]
    for a in extremes:
        assert 0.0 <= score(a)[0] <= 1.0
