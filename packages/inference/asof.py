"""Reconstructing a profile as it stood on a past date.

The graph is bitemporal — nothing is ever updated in place, every node and edge
carries `valid_from` / `valid_to`, and a "change" is a row closed and a row
opened. That was not free, and this is what it was for: the profile from March
is not a snapshot somebody remembered to take, it is a query.

## The one decision that is not obvious

The reconstruction rewinds **the person's rows and not the ontology**.

Their evidence, their artifacts and the edges from those to skills are read as
of the date. The `implies` ontology in the system tenant is read as it stands
today.

That asymmetry is deliberate, and the argument for it is that the two tables
answer different questions. A person's evidence is a record of *what they had
done by then*, and rewinding it is the entire point. An `implies` edge is a
claim about how skills relate in the world — that Raft implies consensus is not
a fact about March. If the ontology has since learned that relationship, the
March profile was always entitled to it; we simply had not noticed yet.

Rewinding both would produce a genuinely different and worse answer: "your
profile in March" would silently become "what our software would have said in
March", and every ontology improvement since would read to the user as evidence
they have lost. The distinction is between reconstructing a person and
reconstructing a deployment, and only one of those is what was asked for.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from packages.graph.closure import (
    CITABLE_TIERS,
    HOP_DECAY,
    MAX_HOPS,
    MIN_MASTERY,
    Mastery,
)
from packages.graph.db import connect
from packages.graph.ontology import SYSTEM_TENANT

# The person's rows use the as-of predicate; the ontology arm does not. See the
# module docstring — this is the whole design and it lives in one WHERE clause.
_CLOSURE_SQL = """
with recursive seed as (
    select
        e.dst as skill_id,
        max(
            e.weight
            * coalesce((e.props->>'depth_w')::real, 0.5)
            * coalesce(n.confidence, 1.0)
        )::double precision as m,
        0 as hop
    from edge e
    join node n on n.id = e.src
    where e.tenant_id = %(tenant)s
      and e.rel in ('evidences', 'demonstrates')
      and e.valid_from <= %(at)s and (e.valid_to is null or e.valid_to > %(at)s)
      and n.kind = 'evidence'
      and n.valid_from <= %(at)s and (n.valid_to is null or n.valid_to > %(at)s)
      and (%(include_uncited)s or n.tier = any(%(tiers)s))
    group by e.dst
),
closure as (
    select skill_id, m, hop from seed
    union all
    select
        e.dst,
        (c.m * e.weight * %(decay)s)::double precision,
        c.hop + 1
    from closure c
    join edge e
      on e.src = c.skill_id
     and e.rel = 'implies'
     and e.valid_to is null
     and e.tenant_id = any(%(tenants)s)
    where c.hop < %(max_hops)s
      and c.m * e.weight * %(decay)s > %(min_mastery)s
)
select
    n.key               as skill_key,
    n.props->>'label'   as label,
    n.props->>'domain'  as domain,
    n.props->>'cluster' as cluster,
    max(c.m)            as mastery,
    min(c.hop)          as nearest_hop
from closure c
join node n on n.id = c.skill_id and n.valid_to is null
group by n.key, n.props->>'label', n.props->>'domain', n.props->>'cluster'
order by mastery desc, skill_key
"""

_COUNTS_SQL = """
select
    count(*) filter (where kind = 'evidence')                as evidence_total,
    count(*) filter (where kind = 'evidence' and tier = 'a') as tier_a,
    count(*) filter (where kind = 'evidence' and tier = 'b') as tier_b,
    count(*) filter (where kind = 'evidence' and tier = 'c') as tier_c,
    count(*) filter (where kind = 'evidence' and tier = 'd') as tier_d,
    count(*) filter (where kind = 'artifact')                as artifact_total,
    min(valid_from) filter (where kind = 'evidence')         as first_evidence_at
from node
where tenant_id = %(tenant)s
  and valid_from <= %(at)s
  and (valid_to is null or valid_to > %(at)s)
"""


@dataclass
class Snapshot:
    """One profile, as of one instant."""

    at: datetime
    label: str = ""
    skills: list[Mastery] = field(default_factory=list)
    evidence_total: int = 0
    tier_counts: dict[str, int] = field(default_factory=dict)
    artifact_total: int = 0
    first_evidence_at: datetime | None = None

    @property
    def is_empty(self) -> bool:
        return self.evidence_total == 0

    @property
    def citable_count(self) -> int:
        return sum(self.tier_counts.get(t, 0) for t in CITABLE_TIERS)

    @property
    def direct(self) -> list[Mastery]:
        return [m for m in self.skills if not m.is_inferred]

    @property
    def inferred(self) -> list[Mastery]:
        return [m for m in self.skills if m.is_inferred]

    def keys(self) -> set[str]:
        return {m.skill_key for m in self.skills}

    def to_dict(self) -> dict:
        return {
            "at": self.at.isoformat(),
            "label": self.label,
            "evidence_total": self.evidence_total,
            "citable_count": self.citable_count,
            "tier_counts": dict(self.tier_counts),
            "artifact_total": self.artifact_total,
            "skills": [
                {
                    "skill_key": m.skill_key,
                    "label": m.label,
                    "mastery": round(m.mastery, 3),
                    "hops": m.nearest_hop,
                    "inferred": m.is_inferred,
                }
                for m in self.skills
            ],
        }


@dataclass
class Diff:
    """What changed between two snapshots. Ordered then -> now."""

    then: Snapshot
    now: Snapshot
    gained: list[Mastery] = field(default_factory=list)
    lost: list[Mastery] = field(default_factory=list)
    strengthened: list[tuple[Mastery, float]] = field(default_factory=list)

    @property
    def evidence_delta(self) -> int:
        return self.now.evidence_total - self.then.evidence_total

    @property
    def citable_delta(self) -> int:
        return self.now.citable_count - self.then.citable_count

    def headline(self) -> str:
        if self.then.is_empty and not self.now.is_empty:
            return (
                f"As of {self.then.label or self.then.at.date()} there was nothing "
                f"here yet — everything in your profile arrived after that."
            )
        bits = []
        if self.gained:
            bits.append(f"{len(self.gained)} skill{_s(self.gained)} credited since")
        if self.lost:
            bits.append(f"{len(self.lost)} no longer credited")
        if self.evidence_delta:
            bits.append(f"{abs(self.evidence_delta)} piece"
                        f"{'' if abs(self.evidence_delta) == 1 else 's'} of evidence "
                        f"{'added' if self.evidence_delta > 0 else 'retired'}")
        if not bits:
            return "Nothing has changed since then."
        return "Since then: " + ", ".join(bits) + "."

    def to_dict(self) -> dict:
        return {
            "then": self.then.to_dict(),
            "now": self.now.to_dict(),
            "gained": [m.skill_key for m in self.gained],
            "lost": [m.skill_key for m in self.lost],
            "strengthened": [
                {"skill_key": m.skill_key, "by": round(delta, 3)}
                for m, delta in self.strengthened
            ],
            "evidence_delta": self.evidence_delta,
            "citable_delta": self.citable_delta,
            "headline": self.headline(),
        }


def _s(items: list) -> str:
    return "" if len(items) == 1 else "s"


def mastery_as_of(
    tenant_id: str,
    at: datetime,
    *,
    include_uncited: bool = True,
    max_hops: int = MAX_HOPS,
    decay: float = HOP_DECAY,
    min_mastery: float = MIN_MASTERY,
) -> list[Mastery]:
    """The skill closure as it would have been computed on `at`."""
    params = {
        "tenant": tenant_id,
        "tenants": [tenant_id, SYSTEM_TENANT],
        "tiers": list(CITABLE_TIERS),
        "include_uncited": include_uncited,
        "at": at,
        "decay": decay,
        "max_hops": max_hops,
        "min_mastery": min_mastery,
    }
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(_CLOSURE_SQL, params)
        return [
            Mastery(
                skill_key=r["skill_key"],
                label=r["label"] or r["skill_key"],
                domain=r["domain"] or "",
                cluster=r["cluster"] or "",
                mastery=float(r["mastery"]),
                nearest_hop=int(r["nearest_hop"]),
            )
            for r in cur.fetchall()
        ]


def snapshot(tenant_id: str, at: datetime, *, label: str = "") -> Snapshot:
    """Everything the profile was on one date. Two queries."""
    skills = mastery_as_of(tenant_id, at)

    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(_COUNTS_SQL, {"tenant": tenant_id, "at": at})
        counts = cur.fetchone() or {}

    return Snapshot(
        at=at,
        label=label,
        skills=skills,
        evidence_total=int(counts.get("evidence_total") or 0),
        tier_counts={
            "a": int(counts.get("tier_a") or 0),
            "b": int(counts.get("tier_b") or 0),
            "c": int(counts.get("tier_c") or 0),
            "d": int(counts.get("tier_d") or 0),
        },
        artifact_total=int(counts.get("artifact_total") or 0),
        first_evidence_at=counts.get("first_evidence_at"),
    )


# A mastery change smaller than this is a rounding artefact of the closure, not
# something that happened to a person.
MATERIAL_DELTA = 0.05


def compare(tenant_id: str, then_at: datetime, *, label: str = "", now: datetime | None = None) -> Diff:
    """Reconstruct a past profile and diff it against the present one.

    The "now" side is deliberately another as-of query rather than the live
    closure. Both sides then come from the same SQL, so a difference between
    them is a difference in the data and never a difference in how the two were
    computed — which is the bug this function would otherwise exist to create.
    """
    now = now or datetime.now(then_at.tzinfo or None)
    then = snapshot(tenant_id, then_at, label=label)
    current = snapshot(tenant_id, now, label="now")

    then_by_key = {m.skill_key: m for m in then.skills}
    now_by_key = {m.skill_key: m for m in current.skills}

    gained = [m for k, m in now_by_key.items() if k not in then_by_key]
    lost = [m for k, m in then_by_key.items() if k not in now_by_key]
    strengthened = [
        (m, m.mastery - then_by_key[k].mastery)
        for k, m in now_by_key.items()
        if k in then_by_key and m.mastery - then_by_key[k].mastery >= MATERIAL_DELTA
    ]

    gained.sort(key=lambda m: -m.mastery)
    lost.sort(key=lambda m: -m.mastery)
    strengthened.sort(key=lambda pair: -pair[1])

    return Diff(
        then=then, now=current,
        gained=gained, lost=lost, strengthened=strengthened,
    )
