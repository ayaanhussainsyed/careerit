"""The memory graph, shaped for drawing.

A person's subgraph is small enough to send whole — a full profile is tens of
nodes, not thousands — so this is one query and one JSON payload rather than a
paged API.

The shape is chosen for what the picture has to say. Four rings out from the
person:

    you  →  artifact  →  evidence  →  skill  →  cluster

Read left to right that is the whole thesis in one line: a thing you made, a
claim it supports, a skill that proves, and the family that skill belongs to.
Read right to left it answers "why does it say I know this".

Two things are marked rather than merely drawn:

  inferred   A skill reached only through `implies` edges is flagged, because
             the picture's most interesting claim is the part nothing named.
  tier       Carried on evidence so the drawing can show that a claim nobody
             can check is not the same as one anybody can.
"""
from __future__ import annotations

from packages.graph.closure import skill_mastery
from packages.graph.db import SYSTEM_TENANT, connect

# Beyond this the picture stops being readable and starts being a hairball.
# What gets dropped is reported, never silently trimmed.
MAX_NODES = 220

_SQL = """
with mine as (
    select id, kind::text as kind, key, props, tier::text as tier, confidence
    from node
    where tenant_id = %(t)s and valid_to is null
),
-- Skills and clusters live in the system tenant, so the person's own subgraph
-- has to reach across into it or the picture ends at their evidence.
touched_skills as (
    select distinct e.dst as id
    from edge e join mine m on m.id = e.src
    where e.tenant_id = %(t)s and e.rel in ('evidences','demonstrates')
      and e.valid_to is null
),
-- Two hops of implication, not one. One hop draws the skills a person is
-- credited with and almost nothing between them, which is why the picture came
-- out sparse: the interesting structure IS the ontology around their skills,
-- and it only appears once neighbours-of-neighbours are in the set.
hop1 as (
    select e.dst as id from edge e
    where e.tenant_id = %(sys)s and e.valid_to is null
      and e.rel in ('implies','prereq_of','member_of')
      and e.src in (select id from touched_skills)
),
hop2 as (
    select e.dst as id from edge e
    where e.tenant_id = %(sys)s and e.valid_to is null
      and e.rel in ('implies','prereq_of','member_of')
      and e.src in (select id from hop1)
),
-- What points AT their skills matters as much as what they point to: a
-- prerequisite is part of the story of how somebody got there.
inbound as (
    select e.src as id from edge e
    where e.tenant_id = %(sys)s and e.valid_to is null
      and e.rel in ('implies','prereq_of')
      and e.dst in (select id from touched_skills)
),
shared as (
    select n.id, n.kind::text as kind, n.key, n.props, null::text as tier, n.confidence
    from node n
    where n.tenant_id = %(sys)s and n.valid_to is null
      and n.id in (
        select id from touched_skills
        union select id from hop1
        union select id from hop2
        union select id from inbound
      )
),
allnodes as (select * from mine union all select * from shared)
select
  (select coalesce(json_agg(row_to_json(a)), '[]'::json) from allnodes a) as nodes,
  (select coalesce(json_agg(row_to_json(x)), '[]'::json) from (
      select e.src::text, e.dst::text, e.rel::text as rel, e.weight
      from edge e
      where e.valid_to is null
        and e.tenant_id = any(%(tenants)s)
        and e.src in (select id from allnodes)
        and e.dst in (select id from allnodes)
   ) x) as edges
"""

# Which ring each kind sits in. Drives the layout: the drawing is not a random
# force blob, it is a gradient from what you made to what it means.
RING = {
    "person": 0,
    "artifact": 1,
    "evidence": 2,
    "skill": 3,
    "skill_cluster": 4,
}


def graph_for(tenant_id: str, display_name: str | None = None) -> dict:
    """Nodes and links for one person's memory graph."""
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(_SQL, {"t": tenant_id, "sys": SYSTEM_TENANT,
                           "tenants": [tenant_id, SYSTEM_TENANT]})
        row = cur.fetchone() or {}

    raw_nodes = row.get("nodes") or []
    raw_edges = row.get("edges") or []
    if not raw_nodes:
        return {"nodes": [], "links": [], "truncated": 0, "counts": {}}

    inferred = {
        m.skill_key for m in skill_mastery(tenant_id, include_uncited=True)
        if m.is_inferred
    }
    mastery = {
        m.skill_key: m.mastery
        for m in skill_mastery(tenant_id, include_uncited=True)
    }

    nodes: list[dict] = [{
        "id": "you",
        "kind": "person",
        "ring": 0,
        "label": display_name or "You",
        "weight": 1.0,
    }]

    for n in raw_nodes:
        kind, props = n["kind"], (n["props"] or {})
        if kind not in RING:
            continue
        label = (
            props.get("label")
            or props.get("title")
            or _shorten(props.get("claim") or n["key"])
        )
        node = {
            "id": str(n["id"]),
            "key": n["key"],
            "kind": kind,
            "ring": RING[kind],
            "label": label,
            "weight": float(n.get("confidence") or 1.0),
        }
        if kind == "evidence":
            node["tier"] = n.get("tier")
            node["claim"] = props.get("claim", "")
        if kind == "skill":
            node["inferred"] = n["key"] in inferred
            node["weight"] = round(mastery.get(n["key"], 0.2), 3)
            node["domain"] = props.get("domain", "")
        if kind == "artifact":
            node["source"] = props.get("source_kind", "")
            node["url"] = props.get("external_url")
        nodes.append(node)

    truncated = 0
    if len(nodes) > MAX_NODES:
        # Keep the person, then the heaviest — a truncated picture should lose
        # its faintest edges, not an arbitrary tail.
        head = nodes[:1]
        rest = sorted(nodes[1:], key=lambda n: -n["weight"])[: MAX_NODES - 1]
        truncated = len(nodes) - 1 - len(rest)
        nodes = head + rest

    keep = {n["id"] for n in nodes}
    links = [
        {"source": e["src"], "target": e["dst"], "rel": e["rel"],
         "weight": float(e.get("weight") or 1.0)}
        for e in raw_edges
        if e["src"] in keep and e["dst"] in keep
    ]

    # The person is not a row in the graph — they are the thing it is about. So
    # the spokes to their artifacts are synthesised here rather than stored.
    links += [
        {"source": "you", "target": n["id"], "rel": "made", "weight": 1.0}
        for n in nodes if n["kind"] == "artifact"
    ]

    counts: dict[str, int] = {}
    for n in nodes:
        counts[n["kind"]] = counts.get(n["kind"], 0) + 1

    return {"nodes": nodes, "links": links, "truncated": truncated, "counts": counts}


def _shorten(text: str, limit: int = 64) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
