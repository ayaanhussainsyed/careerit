"""The ingestion funnel and its token budget.

The failure this exists to prevent: a 10,000-file Drive meeting a language model.

Four stages, each cheaper than the next and each cutting volume hard. The first
two involve no model at all, which is why they come first — they are free, and
they remove the overwhelming majority of the work.

    stage             mechanism                        10k files ->   LLM?
    ----------------------------------------------------------------------
    1 enumerate       MCP list ops, metadata only      10,000 rows    no
    2 filter          SQL heuristics                   ~800           no
    3 triage          Haiku, title + 200 chars, batch  ~120           tiny
    4 extract         one artifact per call            evidence       bounded

Five invariants, each enforced in code rather than hoped for:

  1. ONE ARTIFACT PER EXTRACTION CONTEXT. Never batch documents into a prompt.
     Context size is then bounded by construction, not by luck.
  2. Enumeration never enters a context window. Metadata goes to Postgres and
     agents query it.
  3. Every stage projects its token cost BEFORE running and refuses to start if
     the projection exceeds the remaining budget. Discovering an overrun halfway
     through is the same as not having a budget.
  4. Per-request context is capped. A single oversized artifact is truncated
     with a recorded reason, never silently.
  5. Every stage records what it saw, dropped, and spent, so "context management
     is good" is a measurement rather than a claim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from packages.ingest.artifact import Artifact, apply_tier

# --- token limits ------------------------------------------------------------

# A single extraction request may never exceed this. Well under any model's
# window: the point is that one document plus a cached prompt is a *small*
# request, and if it isn't, something upstream is wrong.
MAX_REQUEST_TOKENS = 24_000

# Chars per token, for projection only. Real accounting uses count_tokens; this
# is for the pre-flight estimate, and it deliberately over-estimates so the
# guard errs toward refusing rather than overrunning.
CHARS_PER_TOKEN = 3.5

# What stage 3 sends per artifact: title, path, and a short head. Small on
# purpose — triage is a relevance question, not a comprehension one.
TRIAGE_HEAD_CHARS = 200
TRIAGE_OVERHEAD_TOKENS = 120

# Cached system prompt + tools, paid once per stage rather than per item.
CACHED_PREFIX_TOKENS = 2_400


class Stage(str, Enum):
    ENUMERATE = "enumerate"
    FILTER = "filter"
    # Ownership, not quality: is this a record of work THIS person did? It runs
    # before triage because a well-written account of somebody else's career
    # should not be scored on its merits and then filed under yours.
    RELEVANCE = "relevance"
    TRIAGE = "triage"
    EXTRACT = "extract"


class BudgetExceeded(RuntimeError):
    """Raised pre-flight when a stage's projected cost exceeds what remains."""


@dataclass
class TokenBudget:
    """A run's token ceiling, checked before each stage rather than after.

    `reserve()` is the whole point: it answers "can this stage run at all?" and
    refuses up front, so a run either completes within budget or declines to
    start a stage — it never burns the budget and then fails.
    """

    total: int
    spent: int = 0
    reservations: dict[str, int] = field(default_factory=dict)

    @property
    def remaining(self) -> int:
        return max(0, self.total - self.spent)

    def project(self, stage: Stage, items: int, avg_item_tokens: int) -> int:
        """Estimated cost of running `stage` over `items`."""
        if items <= 0:
            return 0
        if stage in (Stage.ENUMERATE, Stage.FILTER):
            return 0                      # no model involved
        if stage is Stage.RELEVANCE:
            # Most items are settled by grammar alone; only the rest escalate.
            return CACHED_PREFIX_TOKENS + items * avg_item_tokens
        return CACHED_PREFIX_TOKENS + items * avg_item_tokens

    def reserve(self, stage: Stage, items: int, avg_item_tokens: int) -> int:
        projected = self.project(stage, items, avg_item_tokens)
        if projected > self.remaining:
            raise BudgetExceeded(
                f"{stage.value} needs ~{projected:,} tokens but only "
                f"{self.remaining:,} of {self.total:,} remain. "
                f"Reduce the item count ({items:,}) or raise the run budget."
            )
        self.reservations[stage.value] = projected
        return projected

    def record(self, stage: Stage, actual_tokens: int) -> None:
        """Replace a reservation with what the stage actually cost."""
        self.reservations.pop(stage.value, None)
        self.spent += actual_tokens


def estimate_tokens(text: str | None) -> int:
    if not text:
        return 0
    return int(len(text) / CHARS_PER_TOKEN) + 1


def chars_for_tokens(tokens: int) -> int:
    """Inverse of `estimate_tokens`: the longest body that fits in `tokens`.

    Derived from the estimator rather than re-deriving its arithmetic, because
    the estimator's `+1` rounding guard is easy to forget — the first version of
    the truncation below did exactly that and breached the request cap by one
    token, which its own assertion then caught.
    """
    if tokens <= 1:
        return 0
    return int((tokens - 1) * CHARS_PER_TOKEN)


def triage_item_tokens(artifact: Artifact) -> int:
    """Tokens one artifact costs at triage. Bounded by TRIAGE_HEAD_CHARS."""
    return (
        estimate_tokens(artifact.title)
        + estimate_tokens("x" * TRIAGE_HEAD_CHARS)
        + TRIAGE_OVERHEAD_TOKENS
    )


@dataclass
class ExtractionRequest:
    """Exactly one artifact, with its body already capped.

    There is no variant of this carrying two artifacts. Invariant 1 is a type,
    not a convention.
    """

    artifact: Artifact
    body: str
    truncated: bool
    projected_tokens: int

    def __post_init__(self) -> None:
        if self.projected_tokens > MAX_REQUEST_TOKENS:
            raise ValueError(
                f"Extraction request for {self.artifact.source_id} projects "
                f"{self.projected_tokens:,} tokens, over the "
                f"{MAX_REQUEST_TOKENS:,} cap. Truncation failed to apply."
            )


def build_extraction_request(artifact: Artifact, body: str) -> ExtractionRequest:
    """Cap one artifact's body so a single request can never blow the window.

    Truncation is recorded on the request and surfaced in the stage log — an
    artifact that got cut is a fact about the run, not something to hide.
    """
    budget_chars = chars_for_tokens(MAX_REQUEST_TOKENS - CACHED_PREFIX_TOKENS)
    truncated = len(body) > budget_chars
    kept = body[:budget_chars] if truncated else body
    return ExtractionRequest(
        artifact=artifact,
        body=kept,
        truncated=truncated,
        projected_tokens=CACHED_PREFIX_TOKENS + estimate_tokens(kept),
    )


# --- stage 2: the deterministic filter ---------------------------------------

# Reasons an artifact is dropped without costing a token. Surfaced in the UI so
# a user can see why their file was skipped instead of wondering.
class DropReason(str, Enum):
    NOT_AUTHORED = "not_authored"          # viewed, never edited
    TRIVIAL_EDIT = "trivial_edit"          # opened and touched, not worked on
    EMPTY = "empty"
    TOO_OLD = "too_old"
    WRONG_TYPE = "wrong_type"
    DUPLICATE = "duplicate"


@dataclass(frozen=True)
class FilterPolicy:
    """Stage-2 thresholds. Tunable per source; conservative by default."""

    min_size_bytes: int = 512
    min_revisions: int = 2
    max_age_days: int | None = None         # None = no recency limit
    require_authorship: bool = True
    allowed_mime_prefixes: tuple[str, ...] = (
        "text/", "application/pdf", "application/vnd.openxmlformats",
        "application/vnd.google-apps.document",
        "application/vnd.google-apps.presentation",
        "application/vnd.google-apps.spreadsheet",
        "application/json", "application/x-ipynb+json",
    )


def filter_reason(
    artifact: Artifact,
    policy: FilterPolicy,
    *,
    now_days_old: float | None = None,
) -> DropReason | None:
    """Why this artifact should be dropped, or None to keep it.

    Runs in SQL-equivalent logic with no model, so it is free. Anything droppable
    here must be dropped here — every item that survives to stage 3 costs money.
    """
    if policy.require_authorship and artifact.authored_by_user is False:
        return DropReason.NOT_AUTHORED

    if artifact.size_bytes is not None and artifact.size_bytes < policy.min_size_bytes:
        return DropReason.EMPTY

    # A revision count of 1 means it was created and never returned to. Real work
    # gets revisited. Third-party assignment or review overrides this: a ticket
    # someone else closed is meaningful even with one edit.
    if (
        artifact.revision_count is not None
        and artifact.revision_count < policy.min_revisions
        and not (artifact.third_party_assigned or artifact.third_party_reviewed)
    ):
        return DropReason.TRIVIAL_EDIT

    if (
        policy.max_age_days is not None
        and now_days_old is not None
        and now_days_old > policy.max_age_days
    ):
        return DropReason.TOO_OLD

    if artifact.mime_type and not any(
        artifact.mime_type.startswith(p) for p in policy.allowed_mime_prefixes
    ):
        return DropReason.WRONG_TYPE

    return None


@dataclass
class FunnelReport:
    """What a run actually did, per stage. Written to ingest_stage_log."""

    stage: Stage
    items_in: int
    items_out: int
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    max_context_tokens: int = 0
    drops: dict[str, int] = field(default_factory=dict)

    @property
    def reduction(self) -> float:
        if not self.items_in:
            return 0.0
        return 1.0 - (self.items_out / self.items_in)

    def summary(self) -> str:
        pct = f"{self.reduction * 100:.0f}%"
        cost = "free" if not self.input_tokens else f"{self.input_tokens:,} in"
        return (
            f"{self.stage.value}: {self.items_in:,} -> {self.items_out:,} "
            f"({pct} dropped, {cost})"
        )

    def to_row(self, run_id: str) -> dict:
        return {
            "run_id": run_id,
            "stage": self.stage.value,
            "items_in": self.items_in,
            "items_out": self.items_out,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "max_context_tokens": self.max_context_tokens,
        }


def run_filter(
    artifacts: list[Artifact],
    policy: FilterPolicy | None = None,
) -> tuple[list[Artifact], FunnelReport]:
    """Stage 2. Free, deterministic, and where most volume disappears.

    Also assigns each surviving artifact its tier — tiering depends only on
    provenance metadata, so it can happen before any model sees anything.
    """
    policy = policy or FilterPolicy()
    kept: list[Artifact] = []
    drops: dict[str, int] = {}

    for a in artifacts:
        reason = filter_reason(a, policy)
        if reason is not None:
            drops[reason.value] = drops.get(reason.value, 0) + 1
            continue
        kept.append(apply_tier(a))

    return kept, FunnelReport(
        stage=Stage.FILTER,
        items_in=len(artifacts),
        items_out=len(kept),
        model=None,
        drops=drops,
    )


def plan_triage(
    artifacts: list[Artifact], budget: TokenBudget
) -> tuple[int, list[Artifact]]:
    """Reserve budget for stage 3, refusing up front if it will not fit."""
    if not artifacts:
        return 0, []
    avg = max(triage_item_tokens(a) for a in artifacts)
    projected = budget.reserve(Stage.TRIAGE, len(artifacts), avg)
    return projected, artifacts


def plan_extraction(
    artifacts: list[Artifact], budget: TokenBudget, avg_body_chars: int = 8_000
) -> tuple[int, list[Artifact]]:
    """Reserve budget for stage 4.

    Costed per artifact because each is its own request. If the reservation does
    not fit, the caller reduces the selection rather than discovering the overrun
    mid-run.
    """
    if not artifacts:
        return 0, []
    per_item = min(
        MAX_REQUEST_TOKENS,
        CACHED_PREFIX_TOKENS + estimate_tokens("x" * avg_body_chars),
    )
    projected = budget.reserve(Stage.EXTRACT, len(artifacts), per_item)
    return projected, artifacts
