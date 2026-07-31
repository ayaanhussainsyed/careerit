"""Skill closure — the inference that makes this a graph rather than a list.

Start from the skills a person's evidence directly proves, then walk `implies`
edges outward, decaying at each hop. The result credits skills that appear in no
text anywhere: write a Raft implementation and you are credited with distributed
consensus; design an A/B test and you are credited with statistical inference.

Three bounds keep it honest and terminating:

  hop cap    Without it the closure eventually reaches everything and "mastery"
             becomes noise.
  decay      Distant inferences must be weak. 0.7 per hop by default.
  threshold  Prune below 0.15 so the tail does not accumulate.

The traversal spans the user's tenant (their `evidences` edges) and the system
tenant (the shared `implies` ontology), because a claim about the world and a
claim about a person live in different places.
"""
from __future__ import annotations

from dataclasses import dataclass

from packages.graph.db import connect
from packages.graph.ontology import SYSTEM_TENANT

HOP_DECAY = 0.7
MAX_HOPS = 3
MIN_MASTERY = 0.15

# How much a skill counts by how deeply it was exercised. The gap between
# `used` and `built` is the difference between importing a library and
# implementing the algorithm — or attending a project and leading it.
DEPTH_WEIGHT = {
    "exposed": 0.25,
    "used": 0.5,
    "built": 0.9,
    "designed": 1.0,
    "taught": 1.0,
}

# Only these tiers contribute to measured mastery. Tier D is self-asserted, so
# counting it would let a person raise their own score by typing.
CITABLE_TIERS = ("a", "b", "c")

_CLOSURE_SQL = """
-- Both arms are cast to double precision explicitly. Postgres requires the
-- recursive and non-recursive terms to agree, and the decay parameter arrives
-- from Python as a double while the stored weights are `real` — without the
-- casts that mismatch is a hard error at plan time.
with recursive seed as (
    select
        e.dst                                     as skill_id,
        max(
            e.weight
            * coalesce((e.props->>'depth_w')::real, 0.5)
            * coalesce(n.confidence, 1.0)
        )::double precision                        as m,
        0                                          as hop
    from edge e
    join node n on n.id = e.src and n.valid_to is null
    where e.tenant_id = %(tenant)s
      and e.rel in ('evidences', 'demonstrates')
      and e.valid_to is null
      and n.kind = 'evidence'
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
    n.key                as skill_key,
    n.props->>'label'    as label,
    n.props->>'domain'   as domain,
    n.props->>'cluster'  as cluster,
    max(c.m)             as mastery,
    min(c.hop)           as nearest_hop
from closure c
join node n on n.id = c.skill_id and n.valid_to is null
group by n.key, n.props->>'label', n.props->>'domain', n.props->>'cluster'
order by mastery desc, skill_key
"""


@dataclass
class Mastery:
    skill_key: str
    label: str
    domain: str
    cluster: str
    mastery: float
    nearest_hop: int

    @property
    def is_inferred(self) -> bool:
        """True when no evidence names this skill directly — the whole point."""
        return self.nearest_hop > 0

    def __str__(self) -> str:
        tag = f"inferred +{self.nearest_hop}" if self.is_inferred else "direct"
        return f"{self.label:<34} {self.mastery:.2f}  ({tag})"


def skill_mastery(
    tenant_id: str,
    *,
    include_uncited: bool = False,
    max_hops: int = MAX_HOPS,
    decay: float = HOP_DECAY,
    min_mastery: float = MIN_MASTERY,
) -> list[Mastery]:
    """Derived mastery for a tenant, strongest first.

    `include_uncited=True` counts Tier D evidence too. Useful for showing a
    student "here is what you claim, unproven" beside "here is what you can
    prove" — never for anything that feeds a résumé.
    """
    params = {
        "tenant": tenant_id,
        "tenants": [tenant_id, SYSTEM_TENANT],
        "tiers": list(CITABLE_TIERS),
        "include_uncited": include_uncited,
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


def depth_weight(depth: str) -> float:
    return DEPTH_WEIGHT.get(depth, 0.5)


def explain(tenant_id: str, skill_key: str) -> list[dict]:
    """Which evidence supports a skill, directly or through implication.

    This is what answers "why does my profile say I know this?" — and it is the
    same traversal, run backwards.
    """
    sql = """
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
    )
    select distinct
        ev.key                as evidence_key,
        ev.props->>'claim'    as claim,
        ev.tier               as tier,
        b.hop                 as via_hops,
        art.key               as artifact_key
    from back b
    join edge ee on ee.dst = b.skill_id and ee.rel in ('evidences','demonstrates')
                and ee.tenant_id = %(tenant)s and ee.valid_to is null
    join node ev on ev.id = ee.src and ev.valid_to is null
    left join edge fe on fe.src = ev.id and fe.rel = 'extracted_from' and fe.valid_to is null
    left join node art on art.id = fe.dst
    order by b.hop, ev.key
    """
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(sql, {
            "skill": skill_key,
            "tenant": tenant_id,
            "tenants": [tenant_id, SYSTEM_TENANT],
            "max_hops": MAX_HOPS,
        })
        return [dict(r) for r in cur.fetchall()]
