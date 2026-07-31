"""«What kind of engineer am I?» — answered from clusters, not from a list.

The naive version of this question returns the top ten skills by mastery. That
is not an answer, it is the input to one, and it is actively misleading: ten
skills from one cluster and ten skills spread across six describe two completely
different people, and sorted by mastery they look identical.

So the shape is computed instead of listed.

  clusters   Credited skills grouped by the ontology's own clustering, weighted
             by mastery. The clusters are where the answer lives — "you are a
             distributed-systems person who also writes for people" is a
             sentence about two clusters, not about twenty skills.
  breadth    Normalised Shannon entropy over the cluster weights. 0 means every
             credited skill sits in one cluster; 1 means they are spread evenly.
             This is the specialist/generalist axis, and it is a real
             measurement rather than a vibe — which matters, because it is the
             half of the answer people argue with.
  depth      How much of the profile is `built`/`designed`/`taught` rather than
             `used`/`exposed`. Someone with wide exposure and no depth is a
             different engineer from someone with two clusters they own.

Entropy, specifically, and not "number of clusters with anything in it": a
profile with one dominant cluster and four clusters holding a single weak skill
each has five clusters and is not a generalist. Entropy weights by mass, so it
says so.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from packages.graph.ontology import load_files
from packages.inference.hops import Adjudication, Credit

# Below this share of the total credited mass, a cluster is a footnote rather
# than part of who somebody is. Kept out of the headline, kept in the data.
MINOR_CLUSTER_SHARE = 0.06

# Depth values that mean "made the thing" rather than "was near the thing".
DEEP = frozenset({"built", "designed", "taught"})


@dataclass
class ClusterSummary:
    cluster: str
    label: str
    weight: float                       # share of total credited mastery, 0-1
    mass: float                         # raw summed mastery
    skills: list[Credit] = field(default_factory=list)
    evidence_count: int = 0

    @property
    def direct(self) -> int:
        return sum(1 for s in self.skills if not s.is_inferred)

    @property
    def inferred(self) -> int:
        return sum(1 for s in self.skills if s.is_inferred)

    @property
    def proven(self) -> int:
        return sum(1 for s in self.skills if s.proven)

    @property
    def top(self) -> list[Credit]:
        return self.skills[:4]

    def to_dict(self) -> dict:
        return {
            "cluster": self.cluster,
            "label": self.label,
            "weight": round(self.weight, 3),
            "skills": [s.to_dict() for s in self.skills],
            "direct": self.direct,
            "inferred": self.inferred,
            "proven": self.proven,
            "evidence_count": self.evidence_count,
        }


@dataclass
class Shape:
    """The whole profile, in the terms the question was asked in."""

    clusters: list[ClusterSummary] = field(default_factory=list)
    domains: dict[str, float] = field(default_factory=dict)
    depth_counts: dict[str, int] = field(default_factory=dict)
    breadth: float = 0.0
    total_mass: float = 0.0

    @property
    def spine(self) -> list[ClusterSummary]:
        """The clusters that are actually part of the answer."""
        return [c for c in self.clusters if c.weight >= MINOR_CLUSTER_SHARE]

    @property
    def depth_ratio(self) -> float:
        total = sum(self.depth_counts.values())
        if not total:
            return 0.0
        return sum(n for d, n in self.depth_counts.items() if d in DEEP) / total

    @property
    def stance(self) -> str:
        """Specialist, generalist, or the honest middle."""
        if not self.clusters:
            return "unformed"
        if self.breadth < 0.45:
            return "specialist"
        if self.breadth > 0.75:
            return "generalist"
        return "two-sided"

    def headline(self) -> str:
        """A sentence composed from the numbers, with no model involved.

        This is what gets said when there is no API key, and it is also the
        floor the model's version is checked against: if the prose and this
        disagree about which clusters dominate, the prose is wrong.
        """
        spine = self.spine
        if not spine:
            return "There isn't enough credited yet to say what shape you are."

        names = [c.label for c in spine[:3]]
        if len(names) == 1:
            core = f"almost entirely {names[0]}"
        elif len(names) == 2:
            core = f"{names[0]} with {names[1]} alongside it"
        else:
            core = f"{names[0]} first, then {names[1]} and {names[2]}"

        depth = (
            "and you build things rather than touch them"
            if self.depth_ratio >= 0.5
            else "though most of it is use rather than construction"
        )
        stance = {
            "specialist": "You are concentrated",
            "generalist": "You are spread wide",
            "two-sided": "You have two centres of gravity",
            "unformed": "You are still forming",
        }[self.stance]

        return f"{stance}: {core} — {depth}."

    def to_dict(self) -> dict:
        return {
            "clusters": [c.to_dict() for c in self.clusters],
            "domains": {k: round(v, 3) for k, v in self.domains.items()},
            "depth_counts": dict(self.depth_counts),
            "depth_ratio": round(self.depth_ratio, 3),
            "breadth": round(self.breadth, 3),
            "stance": self.stance,
            "headline": self.headline(),
        }


_CLUSTER_LABELS: dict[str, str] | None = None


def cluster_labels() -> dict[str, str]:
    """Human names for cluster keys, from the ontology files."""
    global _CLUSTER_LABELS
    if _CLUSTER_LABELS is None:
        skills, _ = load_files("v1")
        _CLUSTER_LABELS = {
            s["cluster"]: s["cluster"].replace("-", " ")
            for s in skills
            if s.get("cluster")
        }
    return _CLUSTER_LABELS


def normalised_entropy(weights: list[float]) -> float:
    """Shannon entropy over a weight vector, scaled to [0, 1].

    Single-cluster profiles return 0 rather than dividing by log(1) = 0, which
    is the one input this is guaranteed to receive from a new account.
    """
    total = sum(w for w in weights if w > 0)
    if total <= 0 or len(weights) < 2:
        return 0.0
    entropy = 0.0
    for w in weights:
        if w <= 0:
            continue
        p = w / total
        entropy -= p * math.log(p)
    return entropy / math.log(len(weights))


def shape_of(
    adjudication: Adjudication, *, evidence_rows: list[dict] | None = None
) -> Shape:
    """Cluster a person's credited skills into the answer to "what am I?".

    Only *credited* skills count. Including refused ones would let a chain the
    graph itself declined to stand behind decide what somebody is, which is
    precisely backwards.
    """
    credited = adjudication.credited
    if not credited:
        return Shape()

    buckets: dict[str, ClusterSummary] = {}
    labels = cluster_labels()
    domains: dict[str, float] = {}

    for credit in credited:
        key = credit.cluster or "unclustered"
        bucket = buckets.get(key)
        if bucket is None:
            bucket = ClusterSummary(
                cluster=key, label=labels.get(key, key.replace("-", " ")),
                weight=0.0, mass=0.0,
            )
            buckets[key] = bucket
        bucket.mass += credit.mastery
        bucket.skills.append(credit)
        if credit.domain:
            domains[credit.domain] = max(domains.get(credit.domain, 0.0), credit.mastery)

    # Evidence per cluster, derived from the rows the caller already has rather
    # than a fresh query. `assess()` fetches these for every signed-in page, so
    # asking for them again would be a round trip for rows in hand.
    if evidence_rows:
        skill_to_cluster = _skill_cluster_index()
        for row in evidence_rows:
            seen: set[str] = set()
            for skill in row.get("skills") or []:
                cluster = skill_to_cluster.get(skill.get("skill_key", ""))
                if cluster and cluster not in seen and cluster in buckets:
                    buckets[cluster].evidence_count += 1
                    seen.add(cluster)

    total_mass = sum(b.mass for b in buckets.values()) or 1.0
    for bucket in buckets.values():
        bucket.weight = bucket.mass / total_mass
        bucket.skills.sort(key=lambda c: (-c.mastery, c.hops, c.label))

    ordered = sorted(buckets.values(), key=lambda b: (-b.mass, b.label))

    depth_counts: dict[str, int] = {}
    for row in evidence_rows or []:
        for skill in row.get("skills") or []:
            depth = skill.get("depth", "used")
            depth_counts[depth] = depth_counts.get(depth, 0) + 1

    return Shape(
        clusters=ordered,
        domains=domains,
        depth_counts=depth_counts,
        breadth=normalised_entropy([b.mass for b in ordered]),
        total_mass=total_mass,
    )


_SKILL_CLUSTER: dict[str, str] | None = None


def _skill_cluster_index() -> dict[str, str]:
    global _SKILL_CLUSTER
    if _SKILL_CLUSTER is None:
        skills, _ = load_files("v1")
        _SKILL_CLUSTER = {s["key"]: s.get("cluster", "") for s in skills}
    return _SKILL_CLUSTER
