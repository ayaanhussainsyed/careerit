"""The skill ontology: canonical skills, their clusters, and the edges between.

The ontology is **global**, not per-tenant, so it lives under a fixed system
tenant and every traversal spans both the user's rows and the system's. Copying
64 skills per user would be waste; more importantly, an `implies` edge is a claim
about the world, not about a person.

`implies` edges are transitive and therefore dangerous: one wrong edge silently
inflates mastery for every user who touches the source skill, forever, and
produces plausible wrong answers rather than visible errors. Every edge in
`v1/edges.jsonl` carries a `note` justifying it, and weights below ~0.6 are
deliberate hedges on relations that only partly transfer.
"""
from __future__ import annotations

import json
import pathlib

from packages.graph.db import SYSTEM_TENANT  # re-exported: callers import it from here

VERSIONS_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_VERSION = "v1"


def _read_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name}:{lineno} is not valid JSON: {e}") from e
    return rows


def load_files(version: str = DEFAULT_VERSION) -> tuple[list[dict], list[dict]]:
    base = VERSIONS_DIR / version
    if not base.is_dir():
        raise FileNotFoundError(f"No ontology version {version!r} at {base}")
    return _read_jsonl(base / "skills.jsonl"), _read_jsonl(base / "edges.jsonl")


def build_delta(version: str = DEFAULT_VERSION) -> dict:
    """Turn the ontology files into a GraphDelta.

    Cluster nodes and `member_of` edges are **derived** from each skill's
    `cluster` field rather than listed separately, so the two cannot disagree.
    Any `member_of` rows in edges.jsonl are ignored for that reason.
    """
    skills, edges = load_files(version)

    keys = {s["key"] for s in skills}
    nodes: list[dict] = []
    out_edges: list[dict] = []

    for s in skills:
        aliases = s.get("aliases", [])
        # Aliases go into the embedded text so the vector channel matches how
        # people actually name things ("k8s", "a/b test", "charting").
        embed_text = ", ".join([s["label"], *aliases])
        nodes.append({
            "kind": "skill",
            "key": s["key"],
            "props": {
                "text": s["label"],
                "label": s["label"],
                "domain": s.get("domain", ""),
                "cluster": s.get("cluster", ""),
                "aliases": aliases,
                "ontology_version": version,
            },
            "embed_text": embed_text,
        })

    clusters = sorted({s.get("cluster", "") for s in skills} - {""})
    for c in clusters:
        nodes.append({
            "kind": "skill_cluster",
            "key": f"cluster:{c}",
            "props": {"text": c.replace("-", " "), "label": c, "ontology_version": version},
            "embed_text": c.replace("-", " "),
        })
    for s in skills:
        if s.get("cluster"):
            out_edges.append({
                "src": s["key"], "dst": f"cluster:{s['cluster']}",
                "rel": "member_of", "weight": 1.0,
            })

    for e in edges:
        if e["rel"] == "member_of":
            continue           # derived above; the file's rows are redundant
        for endpoint in ("src", "dst"):
            if e[endpoint] not in keys:
                raise ValueError(
                    f"ontology edge {e['src']} -{e['rel']}-> {e['dst']} references "
                    f"unknown skill {e[endpoint]!r}. Add it to skills.jsonl or fix the edge."
                )
        if not e.get("note"):
            raise ValueError(
                f"ontology edge {e['src']} -{e['rel']}-> {e['dst']} has no `note`. "
                "Every edge must justify itself — an unreviewed implies edge "
                "silently corrupts mastery for every user."
            )
        out_edges.append({
            "src": e["src"], "dst": e["dst"], "rel": e["rel"],
            "weight": e.get("weight", 1.0),
            "props": {"note": e["note"], "ontology_version": version},
        })

    return {"actor": f"ontology:{version}", "nodes": nodes, "edges": out_edges}


def detect_cycles(version: str = DEFAULT_VERSION) -> list[list[str]]:
    """Find cycles in `implies`. A cycle makes the closure non-terminating in
    spirit (the hop cap saves us) and always signals a modelling error."""
    _, edges = load_files(version)
    adj: dict[str, list[str]] = {}
    for e in edges:
        if e["rel"] == "implies":
            adj.setdefault(e["src"], []).append(e["dst"])

    cycles: list[list[str]] = []
    WHITE, GREY, BLACK = 0, 1, 2
    colour: dict[str, int] = {}

    def visit(node: str, path: list[str]) -> None:
        colour[node] = GREY
        for nxt in adj.get(node, []):
            c = colour.get(nxt, WHITE)
            if c == GREY:
                cycles.append(path[path.index(nxt):] + [nxt] if nxt in path else [nxt, node, nxt])
            elif c == WHITE:
                visit(nxt, path + [nxt])
        colour[node] = BLACK

    for node in list(adj):
        if colour.get(node, WHITE) == WHITE:
            visit(node, [node])
    return cycles


def install(version: str = DEFAULT_VERSION) -> "object":
    """Write the ontology into the system tenant."""
    from packages.graph.writer import commit_delta

    cycles = detect_cycles(version)
    if cycles:
        raise ValueError(f"ontology {version} has implies-cycles: {cycles}")
    return commit_delta(SYSTEM_TENANT, build_delta(version))
