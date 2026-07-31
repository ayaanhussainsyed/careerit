"""What the graph may credit, and what it must refuse.

The closure in `packages.graph.closure` walks `implies` edges outward from
whatever a person's evidence directly proves, decaying at each hop. That is the
feature: implement Raft, get credited with distributed consensus, quorum logic
and log replication, none of which appear in a single line of anything they
wrote.

It is also the failure mode, and it is a quiet one. Every hop is an inference
about an inference. At one hop, "implemented Raft, therefore understands
consensus" is a claim a reviewer would nod at. At three, the chain has passed
through two intermediate skills nobody checked, the decay has reduced the
mastery to a number that still renders as a bar on a page, and the person is
being told they know something on the strength of a guess about a guess about a
guess. Nothing errors. The page looks the same.

So the closure's bounds are not the product's bounds. The closure computes to
three hops because a wider traversal is cheap and the extra rows are useful to
*show*; this module decides which of them may be **credited**, and it draws that
line at two. Everything past it is refused out loud, with the chain named, which
is the only version of this that a person can argue with.

Three grounds for refusal, in the order they are checked:

  too many hops     more than `MAX_CREDIT_HOPS` inferential steps from anything
                    with evidence behind it.
  too weak          decayed below `MIN_CREDIT_MASTERY`. A hop-2 skill on a
                    single weak edge is not better evidenced than a hop-3 one on
                    strong edges, and hop count alone would say it was.
  nobody can check  the only support is Tier D — the person typing. Recorded,
                    shown, never credited as proof.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from packages.graph.closure import Mastery, skill_mastery
from packages.graph.db import connect
from packages.graph.ontology import SYSTEM_TENANT

# The line. Two inferential steps is "you built Raft, so you understand
# consensus, so you understand quorums" — a chain a reviewer can follow and
# object to. Three is a chain nobody can hold in their head, and a claim nobody
# can hold in their head is a claim nobody can check.
MAX_CREDIT_HOPS = 2

# Below this, an *inferred* skill is noise wearing a progress bar. Deliberately
# above the closure's own 0.15 prune: the closure keeps the tail so the graph
# can show it; crediting it is a different act.
#
# Measured against every profile in the database before it was set. Directly
# evidenced skills run 0.135–0.812 (median 0.595); one-hop inferences run
# 0.154–0.459 (median 0.292). A floor of 0.20 sits above the closure's noise
# prune and cuts the bottom of the inferred band — the ones whose source was
# `exposed`-depth or low-confidence evidence — while leaving the ordinary case
# intact. It is a judgement, not a fitted constant, and the numbers are recorded
# here so the next person can argue with it rather than re-derive it.
#
# It was 0.22, and at that value every inferred skill on the profile it was
# first run against was refused. A threshold that silently disables the feature
# it guards is worse than no threshold.
MIN_CREDIT_MASTERY = 0.20


@dataclass
class Credit:
    """A skill the profile is prepared to stand behind."""

    skill_key: str
    label: str
    domain: str
    cluster: str
    mastery: float
    hops: int
    proven: bool           # survives with Tier D excluded

    @property
    def is_inferred(self) -> bool:
        return self.hops > 0

    @property
    def basis(self) -> str:
        if self.hops == 0:
            return "stated directly in something you gave us"
        if self.hops == 1:
            return "one inferential step from evidence you have"
        return f"{self.hops} inferential steps from evidence you have"

    def to_dict(self) -> dict:
        return {
            "skill_key": self.skill_key,
            "label": self.label,
            "domain": self.domain,
            "cluster": self.cluster,
            "mastery": round(self.mastery, 3),
            "hops": self.hops,
            "inferred": self.is_inferred,
            "proven": self.proven,
            "basis": self.basis,
        }


@dataclass
class Refusal:
    """A skill the graph reached and will not credit, and why."""

    skill_key: str
    label: str
    mastery: float
    hops: int
    ground: str            # 'hops' | 'weak' | 'uncheckable'
    reason: str

    def to_dict(self) -> dict:
        return {
            "skill_key": self.skill_key,
            "label": self.label,
            "mastery": round(self.mastery, 3),
            "hops": self.hops,
            "ground": self.ground,
            "reason": self.reason,
        }


@dataclass
class Adjudication:
    credited: list[Credit] = field(default_factory=list)
    refused: list[Refusal] = field(default_factory=list)

    @property
    def direct(self) -> list[Credit]:
        return [c for c in self.credited if not c.is_inferred]

    @property
    def inferred(self) -> list[Credit]:
        return [c for c in self.credited if c.is_inferred]

    @property
    def unproven(self) -> list[Credit]:
        """Credited, but resting on the person's own word."""
        return [c for c in self.credited if not c.proven]

    def find(self, skill_key: str) -> Credit | None:
        return next((c for c in self.credited if c.skill_key == skill_key), None)

    def refusal_for(self, skill_key: str) -> Refusal | None:
        return next((r for r in self.refused if r.skill_key == skill_key), None)

    def to_dict(self) -> dict:
        return {
            "credited": [c.to_dict() for c in self.credited],
            "refused": [r.to_dict() for r in self.refused],
            "max_hops": MAX_CREDIT_HOPS,
            "min_mastery": MIN_CREDIT_MASTERY,
        }


def _reason(ground: str, label: str, hops: int, mastery: float) -> str:
    if ground == "hops":
        return (
            f"{label} sits {hops} inferential steps from anything you have "
            f"evidence for. That is a guess about a guess — we will show the "
            f"chain, but we will not put it on your profile."
        )
    if ground == "weak":
        step = "step" if hops == 1 else "steps"
        return (
            f"The chain to {label} survives {hops} inferential {step}, but only "
            f"just: it decays to {mastery:.2f} by the time it gets there. Too "
            f"thin to stand behind."
        )
    return (
        f"The only thing supporting {label} is your own word. It stays on "
        f"record; it does not count as proof."
    )


def adjudicate(
    tenant_id: str,
    *,
    max_hops: int = MAX_CREDIT_HOPS,
    min_mastery: float = MIN_CREDIT_MASTERY,
) -> Adjudication:
    """Split what the closure reached into credited and refused.

    Runs the closure twice — once counting Tier D, once not — because the
    difference between those two runs *is* the set of skills that rest on the
    person's own word, and there is no cheaper way to know which those are. Two
    queries against a small result set is the right price for not conflating
    "you can prove this" with "you said this".
    """
    with_claims = skill_mastery(tenant_id, include_uncited=True)
    proven_keys = {m.skill_key for m in skill_mastery(tenant_id, include_uncited=False)}

    out = Adjudication()
    for m in with_claims:
        ground = _ground(m, proven_keys, max_hops=max_hops, min_mastery=min_mastery)
        if ground is None:
            out.credited.append(
                Credit(
                    skill_key=m.skill_key,
                    label=m.label,
                    domain=m.domain,
                    cluster=m.cluster,
                    mastery=m.mastery,
                    hops=m.nearest_hop,
                    proven=m.skill_key in proven_keys,
                )
            )
        else:
            out.refused.append(
                Refusal(
                    skill_key=m.skill_key,
                    label=m.label,
                    mastery=m.mastery,
                    hops=m.nearest_hop,
                    ground=ground,
                    reason=_reason(ground, m.label, m.nearest_hop, m.mastery),
                )
            )

    out.credited.sort(key=lambda c: (-c.mastery, c.hops, c.label))
    out.refused.sort(key=lambda r: (-r.mastery, r.label))
    return out


def _ground(
    m: Mastery, proven_keys: set[str], *, max_hops: int, min_mastery: float
) -> str | None:
    """The ground for refusing `m`, or None to credit it.

    Order matters. A skill that is both four hops away and unproven is refused
    for the hops — that is the more fundamental objection, and reporting the
    weaker one would invite "so if I prove it, will you credit it?", to which
    the answer is no.
    """
    if m.nearest_hop > max_hops:
        return "hops"
    # The floor applies to inference only. At hop 0 the evidence names the skill
    # outright, and a low score there means "weakly exercised" — somebody was
    # exposed to it rather than building with it. That is a real, small fact
    # about a person, and refusing to record it on the grounds that the chain is
    # thin is incoherent: there is no chain. The earlier version applied the
    # floor everywhere and silently dropped seven directly evidenced skills
    # across the database, none of which were guesses about anything.
    if m.nearest_hop > 0 and m.mastery < min_mastery:
        return "weak"
    # A direct, self-asserted claim is still worth crediting *as a claim* — the
    # profile's job includes recording what someone says about themselves. It is
    # only inference stacked on top of an unverifiable base that is refused,
    # because that compounds an unchecked assumption into a derived fact.
    if m.skill_key not in proven_keys and m.nearest_hop > 0:
        return "uncheckable"
    return None


# --- the chain itself ---------------------------------------------------------

_PATHS_SQL = """
with recursive back as (
    select n.id            as skill_id,
           n.key           as skill_key,
           0               as hop,
           array[n.key]    as path,
           1.0::float8     as strength
    from node n
    where n.key = %(skill)s
      and n.valid_to is null
      and n.tenant_id = any(%(tenants)s)
    union all
    select src.id,
           src.key,
           b.hop + 1,
           src.key || b.path,
           (b.strength * e.weight)::float8
    from back b
    join edge e   on e.dst = b.skill_id
                 and e.rel = 'implies'
                 and e.valid_to is null
                 and e.tenant_id = any(%(tenants)s)
    join node src on src.id = e.src and src.valid_to is null
    where b.hop < %(max_hops)s
      -- Without this an ontology cycle walks forever. `detect_cycles` should
      -- have caught it at install time; this is the belt to that's braces.
      and not (src.key = any(b.path))
)
select b.skill_key   as origin_key,
       b.hop         as hops,
       b.path        as path,
       b.strength    as strength,
       count(ee.id)  as evidence_count
from back b
left join edge ee on ee.src in (
        select id from node
        where tenant_id = %(tenant)s and kind = 'evidence' and valid_to is null
     )
     and ee.dst = b.skill_id
     and ee.rel in ('evidences', 'demonstrates')
     and ee.valid_to is null
     and ee.tenant_id = %(tenant)s
group by b.skill_key, b.hop, b.path, b.strength
having count(ee.id) > 0 or b.hop = 0
order by b.hop, b.strength desc
"""


def implication_paths(
    tenant_id: str, skill_key: str, *, max_hops: int = MAX_CREDIT_HOPS + 1
) -> list[dict]:
    """How the graph got to `skill_key`, one row per route.

    Walked *backwards* from the skill to the skills the person has direct
    evidence for. This is what turns "we credited you with distributed
    consensus" into "…because you implemented Raft, and Raft implies consensus"
    — a sentence somebody can disagree with, which is the whole difference
    between an inference and an assertion.

    `max_hops` defaults one past the credit line on purpose: a refusal has to be
    able to show the chain it is refusing.
    """
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            _PATHS_SQL,
            {
                "skill": skill_key,
                "tenant": tenant_id,
                "tenants": [tenant_id, SYSTEM_TENANT],
                "max_hops": max_hops,
            },
        )
        return [
            {
                "origin_key": r["origin_key"],
                "hops": int(r["hops"]),
                # Stored root-first by the recursion; read origin -> target,
                # which is the direction the sentence is spoken in.
                "path": list(r["path"]),
                "strength": float(r["strength"]),
                "evidence_count": int(r["evidence_count"]),
            }
            for r in cur.fetchall()
        ]
