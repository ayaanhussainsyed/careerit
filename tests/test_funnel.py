"""The funnel: tiering, the free filter, and the token budget.

The two properties worth protecting:

  * A self-authored document with no corroboration is Tier D, not C. If this
    slips, a marketer's own doc becomes citable and the anti-fabrication
    guarantee is gone.
  * A stage refuses to start when its projected cost exceeds the budget.
    Discovering an overrun halfway through is the same as having no budget.
"""
from datetime import datetime, timedelta, timezone

import pytest

from packages.ingest.artifact import (
    Artifact,
    apply_tier,
    citable,
    classify_tier,
    metric_citable,
)
from packages.ingest.funnel import (
    CACHED_PREFIX_TOKENS,
    MAX_REQUEST_TOKENS,
    BudgetExceeded,
    DropReason,
    FilterPolicy,
    Stage,
    TokenBudget,
    build_extraction_request,
    filter_reason,
    plan_extraction,
    plan_triage,
    run_filter,
    triage_item_tokens,
)

NOW = datetime(2026, 7, 30, tzinfo=timezone.utc)


def doc(**kw) -> Artifact:
    """A Google Drive doc — Tier C ceiling, so corroboration decides c vs d."""
    base = dict(
        source_kind="gdrive", source_id="d1", title="Q3 campaign plan",
        mime_type="application/vnd.google-apps.document",
        authored_by_user=True, collaborator_count=1, revision_count=12,
        size_bytes=40_000,
        first_touched_at=NOW - timedelta(days=20), last_touched_at=NOW,
    )
    base.update(kw)
    return Artifact(**base)


# --- tiering: the guarantee -------------------------------------------------


def test_uncorroborated_self_authored_doc_is_tier_d():
    """Wrote it alone, in one sitting, nobody touched it. That is self-reporting."""
    a = doc(collaborator_count=1, revision_count=1,
            first_touched_at=NOW, last_touched_at=NOW)
    tier, why = classify_tier(a)
    assert tier == "d"
    assert "no corroboration" in why
    assert not citable(tier)


def test_collaborators_lift_a_doc_to_tier_c():
    a = doc(collaborator_count=4, revision_count=1,
            first_touched_at=NOW, last_touched_at=NOW)
    tier, why = classify_tier(a)
    assert tier == "c"
    assert "4 collaborators" in why


def test_revision_history_lifts_a_doc_to_tier_c():
    a = doc(collaborator_count=1, revision_count=30,
            first_touched_at=NOW, last_touched_at=NOW)
    assert classify_tier(a)[0] == "c"


def test_editing_across_days_lifts_a_doc_to_tier_c():
    a = doc(collaborator_count=1, revision_count=1,
            first_touched_at=NOW - timedelta(days=9), last_touched_at=NOW)
    tier, why = classify_tier(a)
    assert tier == "c"
    assert "day(s)" in why


def test_third_party_assignment_is_corroboration():
    """A teacher set it, so a second party's record references the work."""
    a = doc(collaborator_count=1, revision_count=1,
            first_touched_at=NOW, last_touched_at=NOW, third_party_assigned=True)
    tier, why = classify_tier(a)
    assert tier == "c"
    assert "assigned by someone else" in why


def test_source_ceiling_cannot_be_exceeded():
    """No amount of collaboration turns a Drive doc into a commit."""
    a = doc(collaborator_count=50, revision_count=500, third_party_reviewed=True)
    assert classify_tier(a)[0] == "c"


def test_commits_are_tier_a_regardless_of_signals():
    a = Artifact(source_kind="github", source_id="r1", title="raft",
                 collaborator_count=1, revision_count=1)
    tier, why = classify_tier(a)
    assert tier == "a"
    assert "independently verifiable" in why


def test_uploaded_resume_is_always_tier_d():
    a = Artifact(source_kind="resume_upload", source_id="r", title="CV",
                 collaborator_count=99, revision_count=99, third_party_reviewed=True)
    tier, why = classify_tier(a)
    assert tier == "d"
    assert "self-reported" in why
    assert not citable(tier)


def test_transcript_is_tier_b_without_needing_corroboration():
    a = Artifact(source_kind="transcript_upload", source_id="t", title="Transcript")
    assert classify_tier(a)[0] == "b"


# --- what each tier may support ---------------------------------------------


@pytest.mark.parametrize("tier,expected", [("a", True), ("b", True), ("c", True), ("d", False)])
def test_citability(tier, expected):
    assert citable(tier) is expected


@pytest.mark.parametrize("tier,expected", [("a", True), ("b", True), ("c", False), ("d", False)])
def test_metrics_need_a_system_of_record(tier, expected):
    """Tier C supports "led the migration" but never "cut latency 40%"."""
    assert metric_citable(tier) is expected


# --- stage 2: free filtering -------------------------------------------------


def test_viewed_not_authored_is_dropped():
    assert filter_reason(doc(authored_by_user=False), FilterPolicy()) is DropReason.NOT_AUTHORED


def test_empty_file_is_dropped():
    assert filter_reason(doc(size_bytes=10), FilterPolicy()) is DropReason.EMPTY


def test_single_revision_is_dropped_as_trivial():
    assert filter_reason(doc(revision_count=1), FilterPolicy()) is DropReason.TRIVIAL_EDIT


def test_third_party_assignment_survives_the_trivial_edit_rule():
    """A ticket somebody else closed matters even with one edit."""
    a = doc(revision_count=1, third_party_assigned=True)
    assert filter_reason(a, FilterPolicy()) is None


def test_wrong_mime_type_is_dropped():
    assert filter_reason(doc(mime_type="video/mp4"), FilterPolicy()) is DropReason.WRONG_TYPE


def test_real_work_survives():
    assert filter_reason(doc(), FilterPolicy()) is None


def test_run_filter_reports_and_tiers():
    items = [
        doc(source_id="keep1"),
        doc(source_id="keep2", collaborator_count=3),
        doc(source_id="drop1", authored_by_user=False),
        doc(source_id="drop2", size_bytes=5),
        doc(source_id="drop3", revision_count=1,
            first_touched_at=NOW, last_touched_at=NOW),
    ]
    kept, report = run_filter(items)

    assert len(kept) == 2
    assert report.items_in == 5 and report.items_out == 2
    assert report.model is None          # stage 2 costs nothing
    assert report.input_tokens == 0
    assert report.reduction == pytest.approx(0.6)
    assert report.drops == {
        DropReason.NOT_AUTHORED.value: 1,
        DropReason.EMPTY.value: 1,
        DropReason.TRIVIAL_EDIT.value: 1,
    }
    assert all(a.tier is not None for a in kept), "filter must assign tiers"


# --- token budget: refuse up front ------------------------------------------


def test_free_stages_cost_nothing():
    b = TokenBudget(total=1_000)
    assert b.project(Stage.ENUMERATE, 10_000, 50) == 0
    assert b.project(Stage.FILTER, 10_000, 50) == 0
    b.reserve(Stage.ENUMERATE, 10_000, 50)   # must not raise even at 10k items


def test_triage_of_a_huge_corpus_is_refused_before_it_runs():
    b = TokenBudget(total=50_000)
    artifacts = [doc(source_id=f"d{i}") for i in range(10_000)]
    with pytest.raises(BudgetExceeded) as exc:
        plan_triage(artifacts, b)
    assert "10,000" in str(exc.value)
    assert b.spent == 0, "a refused stage must not consume budget"


def test_triage_fits_when_the_corpus_is_small():
    b = TokenBudget(total=200_000)
    artifacts = [doc(source_id=f"d{i}") for i in range(300)]
    projected, planned = plan_triage(artifacts, b)
    assert planned is artifacts
    assert 0 < projected <= b.total


def test_extraction_reservation_scales_with_item_count():
    b = TokenBudget(total=5_000_000)
    small, _ = plan_extraction([doc(source_id="a")], TokenBudget(total=5_000_000))
    large, _ = plan_extraction([doc(source_id=f"d{i}") for i in range(100)], b)
    assert large > small * 50


def test_recording_actual_spend_frees_the_reservation():
    b = TokenBudget(total=100_000)
    plan_triage([doc(source_id=f"d{i}") for i in range(50)], b)
    assert b.reservations
    b.record(Stage.TRIAGE, 9_000)
    assert not b.reservations
    assert b.spent == 9_000
    assert b.remaining == 91_000


def test_budget_never_reports_negative_remaining():
    b = TokenBudget(total=1_000)
    b.record(Stage.EXTRACT, 5_000)
    assert b.remaining == 0


# --- invariant 1: one artifact per context, always capped --------------------


def test_a_giant_document_is_truncated_not_passed_through():
    huge = "x" * 5_000_000
    req = build_extraction_request(doc(), huge)
    assert req.truncated
    assert req.projected_tokens <= MAX_REQUEST_TOKENS
    assert len(req.body) < len(huge)


def test_a_normal_document_is_not_truncated():
    req = build_extraction_request(doc(), "y" * 4_000)
    assert not req.truncated
    assert req.projected_tokens > CACHED_PREFIX_TOKENS


def test_request_construction_rejects_an_oversized_projection():
    """Belt and braces: if truncation ever regresses, construction fails loudly."""
    from packages.ingest.funnel import ExtractionRequest

    with pytest.raises(ValueError, match="over the"):
        ExtractionRequest(artifact=doc(), body="x", truncated=False,
                          projected_tokens=MAX_REQUEST_TOKENS + 1)


def test_triage_cost_per_item_is_bounded_by_the_head_limit():
    """Triage cost must not scale with document size — only the head is sent."""
    small = triage_item_tokens(doc(title="short"))
    big = triage_item_tokens(doc(title="short", size_bytes=50_000_000))
    assert small == big
