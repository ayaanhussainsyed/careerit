"""Ranking a person's own proof, strongest first.

"Do I have evidence for X" and "what is my *strongest* evidence for X" look like
the same query with a sort on the end. They are not. The first is satisfied by
existence; the second has to say what strong means, and be prepared to defend
it, because the answer is what somebody puts in front of an interviewer.

Five things make one piece of evidence stronger than another, and they are not
interchangeable:

  checkability   Who could verify it. A commit in a public repository and a
                 sentence someone typed about themselves are not two grades of
                 the same thing; one is resolvable by a stranger and the other
                 is not. This dominates, and it is the only factor that is about
                 the world rather than about the claim.
  depth          Whether they built it or touched it. `designed` and `taught`
                 outrank `used`, which outranks `exposed` — the gap between
                 importing a library and implementing the algorithm.
  directness     How many inferential hops away the skill is. Everything else is
                 *multiplied* by this rather than added to it, because an
                 inferred link discounts the whole piece of evidence and not one
                 of its components.
  strength       How firmly the extractor tied this claim to this skill.
  resolvability  Whether there is a URL a reader can open. Small, but it is the
                 difference between a citation and a description of one.

The weights are stated as constants and summed in one expression, so the ranking
is arguable rather than emergent. A ranking nobody can argue with is a ranking
nobody can trust.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from packages.graph.closure import MAX_HOPS
from packages.graph.db import connect
from packages.graph.ontology import SYSTEM_TENANT

TIER_SCORE = {"a": 1.0, "b": 0.85, "c": 0.60, "d": 0.20}

WEIGHTS = {
    "tier": 0.40,
    "depth": 0.22,
    "strength": 0.18,
    "confidence": 0.12,
    "resolvable": 0.08,
}

# Per-hop discount applied to the whole score. Matches `closure.HOP_DECAY` on
# purpose: two places disagreeing about what a hop costs is how a profile ends
# up ranking its evidence in one order and scoring its skills in another.
HOP_DECAY = 0.7

TIER_WORD = {
    "a": "anyone can check this independently",
    "b": "someone else wrote it about you",
    "c": "yours, corroborated by platform data you can't fake",
    "d": "your word alone",
}

_SQL = """
with recursive back as (
    select n.id as skill_id, 0 as hop
    from node n
    where n.key = %(skill)s and n.valid_to is null
      and n.tenant_id = any(%(tenants)s)
    union all
    select e.src, b.hop + 1
    from back b
    join edge e on e.dst = b.skill_id and e.rel = 'implies'
               and e.valid_to is null and e.tenant_id = any(%(tenants)s)
    where b.hop < %(max_hops)s
),
-- One row per (evidence, skill-reached-at-hop). A single claim can reach the
-- target skill by more than one route; the shortest is the honest one, so the
-- aggregate below takes the minimum hop rather than listing the claim twice.
linked as (
    select ev.id, ev.key, ev.tier::text as tier, ev.confidence, ev.props,
           ev.valid_from,
           min(b.hop)                                             as via_hops,
           max(ee.weight)                                         as strength,
           max(coalesce((ee.props->>'depth_w')::float8, 0.5))     as depth_w
    from back b
    join edge ee on ee.dst = b.skill_id
                and ee.rel in ('evidences', 'demonstrates')
                and ee.valid_to is null
                and ee.tenant_id = %(tenant)s
    join node ev on ev.id = ee.src
                and ev.valid_to is null
                and ev.kind = 'evidence'
                and ev.tenant_id = %(tenant)s
    group by ev.id, ev.key, ev.tier, ev.confidence, ev.props, ev.valid_from
)
select l.key                      as evidence_key,
       l.props->>'claim'          as claim,
       l.props->>'kind'           as kind,
       l.tier                     as tier,
       l.confidence::float8       as confidence,
       l.via_hops                 as via_hops,
       l.strength::float8         as strength,
       l.depth_w                  as depth_w,
       l.valid_from               as at,
       art.key                    as artifact_key,
       art.props->>'title'        as artifact_title,
       art.props->>'source_kind'  as source_kind,
       art.props->>'external_url' as external_url
from linked l
left join edge fe on fe.src = l.id and fe.rel = 'extracted_from'
                 and fe.valid_to is null
left join node art on art.id = fe.dst and art.valid_to is null
order by l.via_hops, l.tier nulls last
"""


@dataclass
class Proof:
    """One piece of evidence, scored against one skill."""

    evidence_key: str
    claim: str
    kind: str
    tier: str | None
    confidence: float
    via_hops: int
    strength: float
    depth_w: float
    at: datetime | None
    artifact_key: str | None
    artifact_title: str
    source_kind: str
    external_url: str | None

    score: float = 0.0

    @property
    def is_citable(self) -> bool:
        return self.tier in ("a", "b", "c")

    @property
    def is_direct(self) -> bool:
        return self.via_hops == 0

    @property
    def why_strong(self) -> str:
        """One clause a person can read. Names the dominant factor, not all five."""
        bits = [TIER_WORD.get(self.tier or "", "provenance unrecorded")]
        if self.depth_w >= 0.9:
            bits.append("you built it rather than used it")
        elif self.depth_w <= 0.3:
            bits.append("exposure rather than practice")
        if self.via_hops:
            bits.append(f"reached through {self.via_hops} inferential step"
                        f"{'s' if self.via_hops > 1 else ''}")
        if self.external_url:
            bits.append("there is a link to open")
        return "; ".join(bits)

    def to_dict(self) -> dict:
        return {
            "evidence_key": self.evidence_key,
            "claim": self.claim,
            "kind": self.kind,
            "tier": self.tier,
            "via_hops": self.via_hops,
            "citable": self.is_citable,
            "score": round(self.score, 3),
            "why": self.why_strong,
            "artifact_key": self.artifact_key,
            "artifact_title": self.artifact_title,
            "source_kind": self.source_kind,
            "external_url": self.external_url,
            "at": self.at.isoformat() if self.at else None,
        }


def score_proof(p: Proof) -> float:
    """The one expression. Change it here or nowhere."""
    base = (
        WEIGHTS["tier"] * TIER_SCORE.get(p.tier or "", 0.1)
        + WEIGHTS["depth"] * min(max(p.depth_w, 0.0), 1.0)
        + WEIGHTS["strength"] * min(max(p.strength, 0.0), 1.0)
        + WEIGHTS["confidence"] * min(max(p.confidence, 0.0), 1.0)
        + WEIGHTS["resolvable"] * (1.0 if p.external_url else 0.0)
    )
    return base * (HOP_DECAY**p.via_hops)


def strongest_for(
    tenant_id: str, skill_key: str, *, limit: int | None = None
) -> list[Proof]:
    """Every piece of evidence supporting a skill, strongest first.

    Unlimited by default. A person asking for their strongest evidence is asking
    a question about *all* of it, and answering from a page's worth would put a
    ceiling on the answer that nothing in the question implied.
    """
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            _SQL,
            {
                "skill": skill_key,
                "tenant": tenant_id,
                "tenants": [tenant_id, SYSTEM_TENANT],
                "max_hops": MAX_HOPS,
            },
        )
        rows = cur.fetchall()

    proofs: list[Proof] = []
    for r in rows:
        p = Proof(
            evidence_key=r["evidence_key"],
            claim=r["claim"] or "",
            kind=r["kind"] or "",
            tier=r["tier"],
            confidence=float(r["confidence"] or 0.0),
            via_hops=int(r["via_hops"] or 0),
            strength=float(r["strength"] or 0.0),
            depth_w=float(r["depth_w"] or 0.5),
            at=r["at"],
            artifact_key=r["artifact_key"],
            artifact_title=r["artifact_title"] or "",
            source_kind=r["source_kind"] or "",
            external_url=r["external_url"],
        )
        p.score = score_proof(p)
        proofs.append(p)

    proofs.sort(key=lambda p: (-p.score, p.via_hops, p.evidence_key))
    return proofs if limit is None else proofs[:limit]


def has_evidence(tenant_id: str, skill_key: str) -> tuple[bool, list[Proof]]:
    """Answering "do I have evidence for X?" honestly.

    Returns `(citable_exists, all_proofs)` rather than a bare boolean, because
    the three interesting answers are "yes, and here it is", "only your own word
    for it", and "no". A boolean can express one of those.
    """
    proofs = strongest_for(tenant_id, skill_key)
    return any(p.is_citable for p in proofs), proofs
