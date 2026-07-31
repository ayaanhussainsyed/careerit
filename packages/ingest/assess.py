"""Assessing a profile across every factor the graph knows about.

Deliberately **not** a score out of 100. A single number is what every generic
career app produces, and it is worthless for the same reason every time: nobody
can say what it measures, so nobody can act on it, and it can be moved by
rewording rather than by doing anything.

What is produced instead is a set of ratios that each mean one checkable thing:

  proof coverage    of the evidence in your profile, how much a stranger could
                    verify. The product's whole thesis reduces to this number.
  metric coverage   how much of it could carry a FIGURE. Stricter, because a
                    document can support "led the migration" without supporting
                    "cut latency 40%".
  breadth           how much of what your life stage typically evidences you
                    have anything at all for.
  reach             how many skills the graph credits you with that no source
                    ever named — the part keyword matching cannot reach.

Plus the thing that actually helps: for every unproven claim, the specific source
that would prove it. "Connect Google Analytics and this becomes citable" is an
action; "your profile is 62/100" is not.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from packages.graph.closure import Mastery, skill_mastery
from packages.ingest import store
from packages.ingest.artifact import citable, metric_citable
from packages.ingest.connectors import is_implemented
from packages.ingest.profiles import AgeBand, BandProfile, Goal, band_for
from packages.ingest.registry import Source, available_for, sources_yielding

# Readiness bands. Thresholds are on proof coverage, which is a real ratio, and
# they are stated here rather than inlined so they can be argued with.
#
# "Nothing ingested" is NOT a band — it is the absence of one, and it is handled
# separately below. Folding it in as a 0.0 threshold made a profile of twenty-five
# self-reported claims report "no evidence yet", which is plainly false: that
# person has evidence, none of it checkable. Those are different problems with
# different fixes and the label has to distinguish them.
READINESS = (
    (0.75, "well evidenced", "Most of your profile is independently checkable."),
    (0.40, "partly corroborated", "A good share is checkable; the rest rests on your word."),
    (0.00, "mostly self-reported", "Your claims are recorded, but a stranger cannot verify them."),
)
NO_EVIDENCE = ("no evidence yet", "Nothing has been ingested.")


@dataclass
class Recommendation:
    """One concrete next step, with the reason it would help."""

    source: Source
    reason: str
    unlocks: tuple[str, ...]        # evidence kinds it would newly corroborate
    tier: str                       # best tier it could yield
    priority: int                   # lower sorts first
    # Whether a connector exists. Defaulted because the ranking passes below
    # build candidates without caring, and it is resolved once at the end.
    ready: bool = False


@dataclass
class UnprovenClaim:
    claim: str
    kind: str
    evidence_key: str
    artifact_title: str
    fixable_by: tuple[Source, ...]

    @property
    def best_tier(self) -> str | None:
        return min((s.best_tier for s in self.fixable_by), default=None)


@dataclass
class Assessment:
    tenant_id: str
    band: BandProfile
    goal: Goal

    # --- evidence -----------------------------------------------------------
    evidence_total: int = 0
    tier_counts: dict[str, int] = field(default_factory=dict)
    citable_count: int = 0
    metric_count: int = 0
    # Every live evidence row, unlimited. The ratios above are computed over all
    # of it — a coverage figure taken from a page's worth would be a statistic
    # about a sample presented as a fact about the profile.
    evidence: list[dict] = field(default_factory=list)

    # --- skills -------------------------------------------------------------
    skills: list[Mastery] = field(default_factory=list)
    direct_count: int = 0
    inferred_count: int = 0
    domains: dict[str, float] = field(default_factory=dict)
    depth_counts: dict[str, int] = field(default_factory=dict)

    # --- breadth ------------------------------------------------------------
    kinds_present: tuple[str, ...] = ()
    kinds_missing: tuple[str, ...] = ()

    # --- funnel + sources ---------------------------------------------------
    artifact_stages: dict[str, int] = field(default_factory=dict)
    connected: tuple[str, ...] = ()
    unproven: list[UnprovenClaim] = field(default_factory=list)
    recommendations: list[Recommendation] = field(default_factory=list)

    # Carried through because they arrive free with the profile query and every
    # signed-in page needs them — the navigation shows a live-run pill on all of
    # them. Re-fetching would be two more round trips for rows already in hand.
    profile: dict = field(default_factory=dict)
    connections: dict[str, dict] = field(default_factory=dict)
    runs: list[dict] = field(default_factory=list)
    active_run: dict | None = None

    # --- ratios -------------------------------------------------------------
    @property
    def proof_coverage(self) -> float:
        """Share of evidence a stranger could check. The hero metric."""
        return (self.citable_count / self.evidence_total) if self.evidence_total else 0.0

    @property
    def metric_coverage(self) -> float:
        """Share that could carry a number on a résumé."""
        return (self.metric_count / self.evidence_total) if self.evidence_total else 0.0

    @property
    def breadth(self) -> float:
        expected = len(self.band.evidence_kinds)
        return (len(self.kinds_present) / expected) if expected else 0.0

    @property
    def reach(self) -> float:
        """Share of credited skills that no source ever named.

        This is the number no keyword-matching product can report at all,
        because it has no mechanism that could produce a non-zero value.
        """
        total = self.direct_count + self.inferred_count
        return (self.inferred_count / total) if total else 0.0

    @property
    def readiness(self) -> tuple[str, str]:
        if not self.evidence_total:
            return NO_EVIDENCE
        for threshold, label, note in READINESS:
            if self.proof_coverage >= threshold:
                return label, note
        return READINESS[-1][1], READINESS[-1][2]

    @property
    def is_empty(self) -> bool:
        return self.evidence_total == 0

    def headline(self) -> str:
        if self.is_empty:
            return "Nothing ingested yet — connect a source to begin."
        return (
            f"{self.citable_count} of {self.evidence_total} claims are checkable "
            f"by someone else. {len(self.skills)} skills credited, "
            f"{self.inferred_count} of them inferred rather than stated."
        )


# --- gathering ----------------------------------------------------------------


def assess(tenant_id: str, *, bundle: dict | None = None) -> Assessment:
    """Everything the graph can say about one profile.

    Three round trips, not seven: the profile, connections, funnel counts and
    runs come back together, then the evidence detail, then the skill closure.
    The last two are genuinely different shapes of query and stay separate.

    `bundle` lets a caller that already fetched the first one hand it over — the
    web layer's onboarding gate reads it before the view does, and paying for
    that twice would undo the point of bundling it.
    """
    bundle = bundle if bundle is not None else store.profile_bundle(tenant_id)
    profile = bundle["profile"] or {}
    band = band_for(profile.get("age_band") or AgeBand.PROFESSIONAL.value)
    goal = Goal(profile.get("goal") or Goal.DISCOVER.value)
    is_minor = bool(profile.get("is_minor"))

    out = Assessment(
        tenant_id=tenant_id, band=band, goal=goal,
        profile=profile,
        connections=bundle["connections"],
        runs=bundle["runs"],
        active_run=bundle["active_run"],
    )

    # --- evidence ------------------------------------------------------------
    # The same query the evidence page renders from, so the page reuses these
    # rows instead of issuing a near-identical one. Two queries over the same
    # join returning overlapping columns is a drift risk as much as a slow page.
    rows = store.evidence_rows(tenant_id, limit=None)
    out.evidence = rows
    out.evidence_total = len(rows)
    kinds_present: list[str] = []
    for row in rows:
        tier = row["tier"]
        out.tier_counts[tier or "none"] = out.tier_counts.get(tier or "none", 0) + 1
        if citable(tier):
            out.citable_count += 1
        if metric_citable(tier):
            out.metric_count += 1
        if row["kind"] and row["kind"] not in kinds_present:
            kinds_present.append(row["kind"])
        for skill in row["skills"] or []:
            depth = skill.get("depth", "used")
            out.depth_counts[depth] = out.depth_counts.get(depth, 0) + 1

    out.kinds_present = tuple(kinds_present)
    out.kinds_missing = tuple(
        k for k in band.evidence_kinds if k not in kinds_present
    )

    # --- skills --------------------------------------------------------------
    # Uncited claims included deliberately: a profile that shows only what is
    # proven hides the gap between what someone says and what they can show,
    # and that gap is the thing this product exists to close.
    out.skills = skill_mastery(tenant_id, include_uncited=True)
    for m in out.skills:
        if m.is_inferred:
            out.inferred_count += 1
        else:
            out.direct_count += 1
        if m.domain:
            out.domains[m.domain] = max(out.domains.get(m.domain, 0.0), m.mastery)

    # --- funnel + connections ------------------------------------------------
    out.artifact_stages = bundle["stage_counts"]
    out.connected = tuple(
        k for k, c in bundle["connections"].items() if c["status"] == "connected"
    )

    # --- unproven claims -----------------------------------------------------
    # A fix has to be something the person has not already done. Suggesting
    # GitHub to somebody whose GitHub is connected reads as the app not having
    # noticed — and it is worse than useless when the claim CAME from the source
    # being suggested, which is what happened with LinkedIn entries telling
    # people to add LinkedIn.
    for row in rows:
        if citable(row["tier"]):
            continue
        came_from = row.get("source_kind")
        fixers = tuple(
            s for s in sources_yielding(row["kind"] or "")
            # Anything citable is a genuine fix: moving a claim off "your word
            # alone" is the whole improvement, and it does not have to reach the
            # top tier to count. Tier D sources are excluded because suggesting
            # one to fix a Tier D claim is circular.
            if citable(s.best_tier)
            and is_implemented(s.kind)          # advice you can actually take
            and not (is_minor and not s.minor_allowed)
            and s.kind not in out.connected
            and s.kind != came_from
        )
        out.unproven.append(
            UnprovenClaim(
                claim=row["claim"] or "",
                kind=row["kind"] or "",
                evidence_key=row["evidence_key"],
                # NULL when the artifact node was retired out from under live
                # evidence; the shared query no longer coalesces it, so this does.
                artifact_title=row["artifact_title"] or "",
                fixable_by=fixers[:4],
            )
        )

    out.recommendations = recommend(out, band, is_minor=is_minor)
    return out


# --- recommendations ----------------------------------------------------------


def recommend(
    assessment: Assessment, band: BandProfile, *, is_minor: bool
) -> list[Recommendation]:
    """What to connect next, ranked by what it would actually change.

    Three reasons a source rises, in priority order:

      1. It would make an existing unproven claim citable. Highest value —
         the person has already done the work and just cannot show it.
      2. It covers an evidence kind their life stage typically has and their
         profile has nothing for.
      3. It is a strong source they simply have not connected.

    A source with no connector is still shown, marked not-ready, rather than
    hidden. Advertising an integration that does not exist is worse than saying
    what is coming.
    """
    already = set(assessment.connected)
    offered = {
        s.kind: s for s in available_for(band.band, is_minor=is_minor)
    }
    scored: dict[str, Recommendation] = {}

    # 1. sources that would prove something already claimed
    unproven_kinds: dict[str, int] = {}
    for claim in assessment.unproven:
        if claim.kind:
            unproven_kinds[claim.kind] = unproven_kinds.get(claim.kind, 0) + 1

    for kind, count in sorted(unproven_kinds.items(), key=lambda kv: -kv[1]):
        for source in sources_yielding(kind):
            if source.kind in already or source.kind not in offered:
                continue
            if source.best_tier not in ("a", "b"):
                continue
            existing = scored.get(source.kind)
            if existing and existing.priority <= 1:
                continue
            # The card already shows the source name, so the reason must not
            # repeat it — "LinkedIn would make it checkable" under a heading
            # that says LinkedIn reads like a template that forgot its variable.
            plural = count > 1
            scored[source.kind] = Recommendation(
                source=source,
                reason=(
                    f"{count} claim{'s' if plural else ''} about "
                    f"{kind.replace('_', ' ')} "
                    f"{'rest' if plural else 'rests'} on your word alone. "
                    f"This would make {'them' if plural else 'it'} checkable."
                ),
                unlocks=(kind,),
                tier=source.best_tier,
                priority=1,
            )

    # 2. evidence kinds this life stage usually has and this profile lacks
    for kind in assessment.kinds_missing[:6]:
        for source in sources_yielding(kind):
            if source.kind in already or source.kind not in offered:
                continue
            if source.kind in scored:
                continue
            scored[source.kind] = Recommendation(
                source=source,
                reason=(
                    f"You have nothing covering {kind.replace('_', ' ')} yet."
                ),
                unlocks=(kind,),
                tier=source.best_tier,
                priority=2,
            )

    # 3. strong sources simply not connected
    for source in offered.values():
        if source.kind in already or source.kind in scored:
            continue
        if source.best_tier != "a" or not source.default_enabled:
            continue
        scored[source.kind] = Recommendation(
            source=source,
            reason="Yields evidence anyone can verify independently.",
            unlocks=source.yields[:3],
            tier=source.best_tier,
            priority=3,
        )

    # Only what the person can actually do. Recommending a source with no
    # connector is advice they cannot take — the same reason the sources page
    # stopped rendering unbuilt ones greyed out.
    return sorted(
        (
            Recommendation(
                source=r.source, reason=r.reason, unlocks=r.unlocks, tier=r.tier,
                priority=r.priority, ready=True,
            )
            for r in scored.values()
            if is_implemented(r.source.kind)
        ),
        key=lambda r: (r.priority, r.tier, r.source.label),
    )
