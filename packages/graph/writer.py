"""`commit_delta()` — the only way anything enters the graph.

Everything upstream (connectors, extraction, the verifier, the ontology loader)
produces a GraphDelta and hands it here. Nothing else writes to `node` or `edge`.
That single choke point is what makes the graph auditable: every row traces to an
actor and a request id, and there is exactly one place where invariants live.

Four properties, each enforced rather than assumed:

  idempotent   A node is skipped when a live row already has its content hash.
               Re-ingesting an unchanged repo writes zero rows.
  atomic       One transaction. A delta that fails partway leaves nothing behind.
  resolvable   Every edge endpoint must resolve to a real node, in this delta or
               already live. An unresolvable key aborts the delta rather than
               silently dropping the edge.
  attributed   Numerals in an evidence claim must appear in the artifact's
               deterministic signals. This is the ingest-time half of the
               anti-fabrication gate; the résumé compiler runs it again at render.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from packages.graph.db import SYSTEM_TENANT, connect
from packages.graph.embeddings import embed, to_pgvector

CONTRACTS = Path(__file__).resolve().parent.parent / "contracts"
_DELTA_SCHEMA = json.loads((CONTRACTS / "graph_delta.json").read_text())
_EVIDENCE_SCHEMA = json.loads((CONTRACTS / "evidence.json").read_text())

# Standalone integers/decimals. Deliberately does not match numerals glued to
# letters (v2, H1, COVID-19, 3D) — those are names, not measurements, and
# flagging them produces noise that trains people to ignore the gate.
_NUMERAL = re.compile(r"(?<![A-Za-z0-9])\d[\d,]*(?:\.\d+)?(?![A-Za-z0-9])")

# Numbers a claim may state without a signal, because they are not measurements.
_ALLOWED_BARE = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}


class DeltaRejected(ValueError):
    """The delta is malformed or violates an invariant. Nothing was written."""


@dataclass
class CommitResult:
    nodes_added: int = 0
    nodes_skipped: int = 0
    edges_added: int = 0
    nodes_closed: int = 0
    embedded: int = 0
    embed_tokens: int = 0
    key_to_id: dict[str, str] = field(default_factory=dict)

    @property
    def is_noop(self) -> bool:
        return not (self.nodes_added or self.edges_added or self.nodes_closed)

    def summary(self) -> str:
        return (
            f"+{self.nodes_added} nodes ({self.nodes_skipped} unchanged), "
            f"+{self.edges_added} edges, {self.nodes_closed} retired, "
            f"{self.embedded} embedded"
        )


def content_hash(kind: str, key: str, props: dict) -> bytes:
    payload = {"kind": kind, "key": key, "props": props}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).digest()


def delta_hash(delta: dict) -> bytes:
    return hashlib.sha256(
        json.dumps(delta, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).digest()


# --- validation ---------------------------------------------------------------


def validate_delta(delta: dict) -> None:
    try:
        jsonschema.validate(delta, _DELTA_SCHEMA)
    except jsonschema.ValidationError as e:
        path = "/".join(str(p) for p in e.absolute_path) or "(root)"
        raise DeltaRejected(f"delta failed schema at {path}: {e.message}") from e


def validate_evidence(props: dict) -> None:
    try:
        jsonschema.validate(props, _EVIDENCE_SCHEMA)
    except jsonschema.ValidationError as e:
        path = "/".join(str(p) for p in e.absolute_path) or "(root)"
        raise DeltaRejected(f"evidence failed schema at {path}: {e.message}") from e


def unsourced_numerals(claim: str, signals: dict[str, Any]) -> list[str]:
    """Numerals in a claim that no signal accounts for.

    The model may describe what happened; it may not introduce a measurement.
    Any figure it states has to be traceable to a deterministic signal produced
    by a tool or a system of record.
    """
    haystack = {str(v) for v in signals.values()}
    # Also allow the digits inside composite signal values, e.g. "412 LOC".
    for v in signals.values():
        haystack.update(_NUMERAL.findall(str(v)))

    unsourced = []
    for raw in _NUMERAL.findall(claim):
        token = raw.replace(",", "")
        if token in _ALLOWED_BARE:
            continue
        if token in haystack or raw in haystack:
            continue
        unsourced.append(raw)
    return unsourced


def artifact_for(evidence_key: str, edges: list[dict]) -> str | None:
    """The artifact this evidence was extracted from, read off the delta's edges.

    The linkage is already stated as an `extracted_from` edge, so carrying it a
    second time inside `props` would be redundant — and the evidence contract
    rightly rejects unknown fields, which is how the first attempt failed.
    """
    for e in edges:
        if e["src"] == evidence_key and e["rel"] == "extracted_from":
            return e["dst"]
    return None


def check_attribution(
    node: dict,
    edges: list[dict],
    signals_by_artifact: dict[str, dict],
) -> None:
    """Ingest-time attribution gate for evidence nodes."""
    if node["kind"] != "evidence":
        return
    props = node["props"]
    validate_evidence(props)

    artifact_key = artifact_for(node["key"], edges)
    if artifact_key is None:
        raise DeltaRejected(
            f"evidence {node['key']!r} has no `extracted_from` edge. Evidence with "
            "no artifact behind it is unsourced by definition, which is exactly "
            "what this graph exists to prevent."
        )
    signals = signals_by_artifact.get(artifact_key, {})

    bad = unsourced_numerals(props["claim"], signals)
    if bad:
        raise DeltaRejected(
            f"evidence {node['key']!r} states figure(s) {bad} that no signal "
            f"supports. Numbers must come from the artifact's measured signals, "
            f"not from the extraction. Claim: {props['claim']!r}"
        )

    for ref in props.get("metric_refs", []):
        if ref == "stated_figures":
            # Those are numbers somebody wrote in a sentence. They may be
            # quoted in a claim; they may not be cited as though a tool had
            # measured them, which is what `metric_refs` means downstream.
            raise DeltaRejected(
                f"evidence {node['key']!r} cites `stated_figures` as a metric. "
                "Figures written in prose are claims, not measurements."
            )
        if not _resolves(ref, signals):
            raise DeltaRejected(
                f"evidence {node['key']!r} references metric {ref!r}, which is "
                f"not among the artifact's signals ({sorted(signals)})."
            )


def _resolves(ref: str, signals: dict[str, Any]) -> bool:
    """Does this reference name a measurement that actually exists?

    One level of `key.subkey` is allowed, because some signals are maps and the
    useful measurement is inside one: `language_bytes` is
    `{"Python": 210000, "HTML": 60000}`, and the byte count for one language is
    a specific number GitHub measured. A model citing
    `language_bytes.Jupyter Notebook` had found a real figure and was refused on
    a technicality, which cost a whole repository its evidence.

    This does not loosen the invariant — the value still has to be there. It
    stops the gate from mistaking a nested measurement for an invented one.
    """
    if ref in signals:
        return True
    head, sep, tail = ref.partition(".")
    if not sep:
        return False
    nested = signals.get(head)
    return isinstance(nested, dict) and tail in nested


# --- commit -------------------------------------------------------------------


def commit_delta(
    tenant_id: str,
    delta: dict,
    *,
    signals_by_artifact: dict[str, dict] | None = None,
    embed_new: bool = True,
) -> CommitResult:
    """Apply a delta atomically. Returns what changed.

    `signals_by_artifact` maps an artifact node key to its deterministic signals,
    so the attribution gate can check evidence against measured facts.
    """
    validate_delta(delta)
    signals_by_artifact = signals_by_artifact or {}
    result = CommitResult()

    nodes: list[dict] = delta.get("nodes", [])
    edges: list[dict] = delta.get("edges", [])
    close_keys: list[str] = delta.get("close_keys", [])
    actor = delta["actor"]

    for node in nodes:
        if node["kind"] != "evidence" and node.get("tier"):
            raise DeltaRejected(
                f"node {node['key']!r} of kind {node['kind']!r} carries a tier; "
                "tiers describe evidence only."
            )
        check_attribution(node, edges, signals_by_artifact)

    # --- pass 1: what already exists ------------------------------------------
    # Read before embedding, in its own short transaction. Two reasons: an HTTP
    # round trip must not happen with locks held, and — more importantly — we
    # must not pay OpenAI to re-embed content that is already stored. An earlier
    # version embedded first and charged for every re-ingest.
    touched = [n["key"] for n in nodes] + [e["src"] for e in edges] + [e["dst"] for e in edges]
    existing: dict[str, dict] = {}      # this tenant's rows: comparable, retirable
    shared: dict[str, str] = {}         # system-tenant rows: reference only
    if touched:
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "select id, key, content_hash, tenant_id from node "
                "where tenant_id = any(%s) and key = any(%s) and valid_to is null",
                ([tenant_id, SYSTEM_TENANT], sorted(set(touched))),
            )
            for row in cur.fetchall():
                if str(row["tenant_id"]) == tenant_id:
                    existing[row["key"]] = {
                        "id": str(row["id"]),
                        "hash": bytes(row["content_hash"]),
                    }
                else:
                    # A user's evidence must be able to point at a global skill.
                    # These are resolvable as edge endpoints but never compared,
                    # updated, or retired by a tenant's delta.
                    shared[row["key"]] = str(row["id"])

    def _unchanged(node: dict) -> bool:
        prior = existing.get(node["key"])
        return bool(
            prior
            and prior["hash"] == content_hash(node["kind"], node["key"], node["props"])
        )

    # --- embed only what will actually be written ------------------------------
    vectors: dict[str, str] = {}
    if embed_new:
        pending = [
            (n["key"], n["embed_text"])
            for n in nodes
            if n.get("embed_text") and not _unchanged(n)
        ]
        if pending:
            res = embed([t for _, t in pending])
            vectors = {k: to_pgvector(v) for (k, _), v in zip(pending, res.vectors)}
            result.embedded = len(pending)
            result.embed_tokens = res.total_tokens

    # --- pass 2: write it all in one transaction ------------------------------
    with connect() as conn, conn.cursor() as cur:
        # Own rows shadow shared ones: a tenant may define a key the ontology
        # also uses, and their own definition should win for their own edges.
        key_to_id: dict[str, str] = {**shared, **{k: v["id"] for k, v in existing.items()}}

        # --- nodes ------------------------------------------------------------
        for node in nodes:
            key, kind, props = node["key"], node["kind"], node["props"]
            digest = content_hash(kind, key, props)

            prior = existing.get(key)
            if prior and prior["hash"] == digest:
                result.nodes_skipped += 1          # unchanged: true no-op
                continue
            if prior:
                # Content changed: retire the old row rather than mutate it, so
                # history stays queryable and an as-of resume stays reproducible.
                cur.execute(
                    "update node set valid_to = now() "
                    "where tenant_id = %s and key = %s and valid_to is null",
                    (tenant_id, key),
                )
                result.nodes_closed += cur.rowcount

            cur.execute(
                """
                insert into node
                  (tenant_id, kind, key, props, embedding, tier, confidence,
                   provenance, content_hash)
                values (%s, %s, %s, %s, %s::halfvec, %s, %s, %s, %s)
                returning id
                """,
                (
                    tenant_id, kind, key, json.dumps(props, sort_keys=True, default=str),
                    vectors.get(key),
                    node.get("tier"),
                    node.get("confidence", 1.0),
                    json.dumps(
                        {"actor": actor, "request_id": delta.get("request_id")},
                        sort_keys=True,
                    ),
                    digest,
                ),
            )
            key_to_id[key] = str(cur.fetchone()["id"])
            result.nodes_added += 1

        # --- edges ------------------------------------------------------------
        for e in edges:
            for endpoint in ("src", "dst"):
                if e[endpoint] not in key_to_id:
                    raise DeltaRejected(
                        f"edge {e['src']!r} -{e['rel']}-> {e['dst']!r} has an "
                        f"unresolvable {endpoint} key. Include the node in this "
                        "delta or ensure it already exists."
                    )
            src, dst = key_to_id[e["src"]], key_to_id[e["dst"]]
            if src == dst:
                raise DeltaRejected(
                    f"edge {e['src']!r} -{e['rel']}-> {e['dst']!r} is a self-loop."
                )
            cur.execute(
                """
                insert into edge (tenant_id, src, dst, rel, weight, props, provenance)
                values (%s, %s, %s, %s, %s, %s, %s)
                on conflict do nothing
                """,
                (
                    tenant_id, src, dst, e["rel"], e.get("weight", 1.0),
                    json.dumps(e.get("props", {}), sort_keys=True, default=str),
                    json.dumps({"actor": actor}, sort_keys=True),
                ),
            )
            result.edges_added += cur.rowcount

        # --- explicit retirements --------------------------------------------
        if close_keys:
            cur.execute(
                "update node set valid_to = now() "
                "where tenant_id = %s and key = any(%s) and valid_to is null",
                (tenant_id, close_keys),
            )
            result.nodes_closed += cur.rowcount

        # --- audit ------------------------------------------------------------
        if not result.is_noop:
            cur.execute(
                """
                insert into graph_audit
                  (tenant_id, actor, delta_hash, nodes_added, edges_added,
                   nodes_closed, request_id, notes)
                values (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    tenant_id, actor, delta_hash(delta), result.nodes_added,
                    result.edges_added, result.nodes_closed,
                    delta.get("request_id"),
                    json.dumps({"nodes_skipped": result.nodes_skipped}),
                ),
            )

        conn.commit()

    result.key_to_id = key_to_id
    return result
