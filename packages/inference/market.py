"""Market Intelligence: what the field is asking for, against what you hold.

    question + graph
        │
        ├─ field ────────  who you are, read off the closure — never asked
        ├─ search ───────  queries in market vocabulary, several providers
        ├─ read ─────────  the pages themselves, not the snippets
        ├─ extract ──────  skills, trend, pay, must-have vs nice-to-have
        ├─ join ─────────  every finding matched back against your graph
        └─ verify ───────  a claim with no source is dropped, not softened

**The join is the product.** A list of in-demand skills is a blog post; anyone
can search for one. What nothing else can do is put that list next to the
closure and say *you already have four of these with evidence, two more are
one inferential hop away, and the remaining three are genuinely absent*. That
is why this module lives in `packages.inference` and not in `packages.market`:
it is an inference about a person, and the web is one of its two inputs.

**Two citation namespaces, never mixed.** Graph facts cite `[[skill:x]]` and
resolve to nodes; web facts cite `[[source:3]]` and resolve to URLs. The
separation is the same one `attachments` draws and it is load-bearing for the
same reason: a skill a hiring page mentions is not a skill anybody holds, and a
single namespace would let the model imply that it is.

Degrades in both directions. No search provider reachable → the graph half still
answers, and says the market half is missing. No model → the deterministic
composer reports what was found without interpreting it.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field as dc_field
from datetime import datetime, timezone

from packages.agents import client as agents
from packages.inference import field as field_mod
from packages.inference import hops, identity, tree
from packages.inference.modes import Mode
from packages.ingest import store as ingest_store
from packages.market import fetch as fetch_mod
from packages.market import search as search_mod
from packages.retrieval import rewrite as rewrite_mod

logger = logging.getLogger(__name__)

#: How many findings reach the reader. Past this it stops being intelligence and
#: becomes the same listicle the sources were scraped from.
MAX_SIGNALS = 12

#: Sources that reach the extractor and the citation list.
#:
#: `search_all` gathers up to twelve so the fetch has something to fall back on
#: when half of them are paywalls, but all twelve reaching the prompt was a
#: mistake: measured at 12 sources × 6,000 characters it sent ~20k tokens and
#: the extraction stage took two minutes on its own. Eight sources that agree is
#: a market signal; twelve is the same signal and a longer wait.
MAX_SOURCES = 8

#: Characters of each page handed to the extractor. Cut from 6,000 after that
#: measurement. An article states its thesis in the first few paragraphs and
#: then repeats it around the affiliate links.
PAGE_BUDGET = 3_500

#: Trend values, ordered strongest-first. The UI colours by these, so they are a
#: closed set rather than free text.
TRENDS = ("rising", "steady", "declining")
WEIGHTS = ("must_have", "nice_to_have", "context")

_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {
            "type": "string",
            "description": "One sentence on what the market is doing in this "
                           "field right now. No preamble, no 'based on the "
                           "sources'.",
        },
        "signals": {
            "type": "array",
            "description": "The skills the market is asking for, strongest "
                           "signal first. Only skills the sources actually "
                           "name.",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {
                        "type": "string",
                        "description": "The skill, as the market names it. Two "
                                       "to four words. A name, not a description "
                                       "— 'Kubernetes', not 'Cloud-native "
                                       "architecture and container orchestration "
                                       "with Kubernetes'.",
                    },
                    "trend": {"type": "string", "enum": list(TRENDS)},
                    "weight": {
                        "type": "string",
                        "enum": list(WEIGHTS),
                        "description": "must_have = postings treat it as a "
                                       "requirement. nice_to_have = listed as a "
                                       "plus. context = discussed but not asked for.",
                    },
                    "demand": {
                        "type": "number",
                        "description": "0-1. How consistently the sources ask for it.",
                    },
                    "pay_signal": {
                        "type": "string",
                        "enum": ["high", "medium", "low", "unknown"],
                        "description": "Only 'high' or 'low' when a source says "
                                       "something about money. 'unknown' otherwise.",
                    },
                    "why": {
                        "type": "string",
                        "description": "One clause. What the sources actually said.",
                    },
                    "sources": {
                        "type": "array",
                        "description": "The source numbers this came from. Never empty.",
                        "items": {"type": "integer"},
                    },
                },
            },
        },
    },
}


@dataclass
class Signal:
    """One thing the market wants, and whether this person has it."""

    skill: str
    trend: str = "steady"
    weight: str = "context"
    demand: float = 0.0
    pay_signal: str = "unknown"
    why: str = ""
    sources: list[int] = dc_field(default_factory=list)

    # --- filled in by the join, from the graph ---
    #: 'held' | 'refused' | 'absent'. The whole reason this is not a blog post.
    standing: str = "absent"
    graph_key: str = ""
    graph_label: str = ""
    mastery: float = 0.0
    hops: int = 0
    proven: bool = False
    refusal_reason: str = ""

    @property
    def is_gap(self) -> bool:
        return self.standing != "held"

    def to_dict(self) -> dict:
        return {
            "skill": self.skill,
            "trend": self.trend,
            "weight": self.weight,
            "demand": round(self.demand, 2),
            "pay_signal": self.pay_signal,
            "why": self.why,
            "sources": list(self.sources),
            "standing": self.standing,
            "graph_key": self.graph_key,
            "graph_label": self.graph_label,
            "mastery": round(self.mastery, 2),
            "hops": self.hops,
            "proven": self.proven,
            "refusal_reason": self.refusal_reason,
        }


@dataclass
class MarketReport:
    """Everything one market question produced."""

    question: str
    field: field_mod.Field
    headline: str = ""
    signals: list[Signal] = dc_field(default_factory=list)
    sources: list[search_mod.Result] = dc_field(default_factory=list)
    search: search_mod.SearchReport = dc_field(default_factory=search_mod.SearchReport)
    usage: agents.Usage = dc_field(default_factory=agents.Usage)
    model_used: bool = False
    ms: int = 0

    @property
    def held(self) -> list[Signal]:
        return [s for s in self.signals if s.standing == "held"]

    @property
    def gaps(self) -> list[Signal]:
        return [s for s in self.signals if s.is_gap]

    @property
    def rising(self) -> list[Signal]:
        return [s for s in self.signals if s.trend == "rising"]

    @property
    def is_empty(self) -> bool:
        return not self.signals

    def source(self, n: int) -> search_mod.Result | None:
        return self.sources[n - 1] if 1 <= n <= len(self.sources) else None

    def allowed_keys(self) -> set[str]:
        """Citable keys: web sources by number, graph skills by key."""
        keys = {f"source:{i}" for i in range(1, len(self.sources) + 1)}
        keys |= {s.graph_key for s in self.signals if s.graph_key}
        keys |= {f"cluster:{k}" for k in self.field.cluster_keys}
        return keys

    def to_dict(self) -> dict:
        return {
            "field": self.field.to_dict(),
            "headline": self.headline,
            "signals": [s.to_dict() for s in self.signals],
            "sources": [
                {"n": i, **r.to_dict()} for i, r in enumerate(self.sources, start=1)
            ],
            "counts": {
                "held": len(self.held),
                "gaps": len(self.gaps),
                "rising": len(self.rising),
            },
            "search": self.search.to_trace(),
            "model_used": self.model_used,
            "ms": self.ms,
        }


# --- the pipeline -------------------------------------------------------------


def run(
    tenant_id: str,
    question: str,
    *,
    history: list[dict] | None = None,
    bundle: dict | None = None,
    adjudication: hops.Adjudication | None = None,
    shape: identity.Shape | None = None,
    now: datetime | None = None,
    on_stage=None,
) -> MarketReport:
    """Search the market and join it to the graph. Never raises for an outage."""
    started = time.monotonic()

    def stage(name: str, detail: dict | None = None) -> None:
        if on_stage is None:
            return
        try:
            on_stage(name, detail or {})
        except Exception:  # noqa: BLE001
            pass

    # --- who are they -------------------------------------------------------
    stage("field", {})
    adjudication = adjudication if adjudication is not None else hops.adjudicate(tenant_id)
    if shape is None and adjudication.credited:
        shape = identity.shape_of(
            adjudication, evidence_rows=ingest_store.evidence_rows(tenant_id, limit=None)
        )
    profile = (bundle or {}).get("profile") or {}
    who = field_mod.detect(adjudication, shape=shape, profile=profile)
    stage("field_known", who.to_dict())

    # --- what to ask the web ------------------------------------------------
    year = str((now or datetime.now(timezone.utc)).year)
    queries = field_mod.queries(who, _with_history(question, history), year=year)
    stage("searching", {"queries": queries, "provider": search_mod.provider_name()})

    results, search_report = search_mod.search_all(queries)
    stage("searched_web", search_report.to_trace())

    if results:
        stage("reading_web", {"pages": len(results)})
        results = fetch_mod.enrich(results)[:MAX_SOURCES]
        stage("read_web", {"usable": len(results)})

    report = MarketReport(
        question=question, field=who, sources=results, search=search_report
    )

    # --- what the sources say -----------------------------------------------
    if results and agents.is_available():
        stage("extracting", {})
        try:
            report.headline, signals, usage = _extract(question, who, results)
            report.signals = signals
            report.usage = usage
            report.model_used = True
        except (agents.ModelUnavailable, agents.ModelRefused, agents.ModelError) as exc:
            logger.warning("market extraction fell back: %s", exc)
            stage("degraded", {"reason": str(exc)[:200]})

    if not report.signals:
        report.headline, report.signals = _deterministic(who, results)

    # --- against their graph ------------------------------------------------
    stage("joining", {"signals": len(report.signals)})
    _join(report, adjudication)
    report.signals = _order(report.signals)[:MAX_SIGNALS]
    report.ms = int((time.monotonic() - started) * 1000)
    stage(
        "joined",
        {"held": len(report.held), "gaps": len(report.gaps), "rising": len(report.rising)},
    )
    return report


def _with_history(question: str, history: list[dict] | None) -> str:
    """Fold the last user turn in when the question cannot stand alone.

    "and what about the pay?" names no topic. The previous turn does, and
    without it the search is for the word "pay". Cheap, deterministic, and it is
    what makes a market conversation possible rather than a series of unrelated
    lookups.
    """
    text = (question or "").strip()
    if len(text.split()) > 5 or not history:
        return text
    previous = next(
        (m["body"] for m in reversed(history) if m.get("role") == "user" and m.get("body")),
        "",
    )
    return f"{previous} {text}".strip() if previous else text


def _extract(
    question: str, who: field_mod.Field, results: list[search_mod.Result]
) -> tuple[str, list[Signal], agents.Usage]:
    """One model pass over the pages. Sources are numbered and must be cited."""
    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(
            f"[{i}] {r.title} — {r.host}\n{r.text[:PAGE_BUDGET]}\n"
        )
    user = (
        f"THEIR QUESTION:\n{question or 'What is happening in my field?'}\n\n"
        f"THEIR FIELD (read from their own graph, not guessed):\n"
        f"  role: {who.role or 'unknown'}\n"
        f"  areas: {', '.join(who.topics) or 'unknown'}\n"
        f"  they are already credited with: {', '.join(who.skills[:14]) or 'nothing yet'}\n\n"
        f"SOURCES — cite these by number:\n\n" + "\n".join(blocks)
    )
    completion = agents.complete_json(agents.Stage.MARKET, "market", user, _SCHEMA)
    data = completion.data or {}

    signals: list[Signal] = []
    for row in (data.get("signals") or []):
        name = (row.get("skill") or "").strip()
        cited = [
            n for n in (row.get("sources") or [])
            if isinstance(n, int) and 1 <= n <= len(results)
        ]
        # A market claim with no source is exactly the thing this mode exists to
        # not do. Dropped rather than shown unsourced — the deterministic path
        # below is what fills an empty list.
        if not name or not cited:
            continue
        signals.append(
            Signal(
                # Clipped on a word boundary. A schema description asking for
                # two to four words is a request, not a constraint, and a hard
                # slice produced labels like "Production automation, CI/CD, and
                # observability (DevOps/SRE practices absorbed b".
                skill=clip_words(name, 52),
                trend=_one_of(row.get("trend"), TRENDS, "steady"),
                weight=_one_of(row.get("weight"), WEIGHTS, "context"),
                demand=_clamp(row.get("demand")),
                pay_signal=_one_of(
                    row.get("pay_signal"), ("high", "medium", "low", "unknown"), "unknown"
                ),
                why=clip_words(row.get("why") or "", 180),
                sources=cited[:4],
            )
        )
    return (data.get("headline") or "").strip(), signals, completion.usage


def clip_words(text: str, limit: int) -> str:
    """Clip to `limit` characters without cutting a word in half."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:(–-")
    return (cut or text[:limit]) + "…"


def _one_of(value, allowed: tuple[str, ...], fallback: str) -> str:
    text = (value or "").strip().lower()
    return text if text in allowed else fallback


def _clamp(value) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return 0.0


# --- the join -----------------------------------------------------------------


def _join(report: MarketReport, adjudication: hops.Adjudication) -> None:
    """Match every market signal back against the graph.

    Matched through the ontology's alias index rather than by string equality,
    which is the only thing that makes it work: the market says "PyTorch", the
    graph says "Deep learning", and a naive comparison reports a gap in
    something the person has evidence for.
    """
    by_key = {c.skill_key: c for c in adjudication.credited}
    refusals = {r.skill_key: r for r in adjudication.refused}
    held_labels = {c.label.lower(): c for c in adjudication.credited}

    for signal in report.signals:
        matched = rewrite_mod.match_skills(signal.skill, limit=1)
        key = matched[0][0] if matched else ""

        credit = by_key.get(key) or held_labels.get(signal.skill.strip().lower())
        if credit is not None:
            signal.standing = "held"
            signal.graph_key = credit.skill_key
            signal.graph_label = credit.label
            signal.mastery = credit.mastery
            signal.hops = credit.hops
            signal.proven = credit.proven
            continue

        refusal = refusals.get(key)
        if refusal is not None:
            # Reached and declined is not the same as absent, and the difference
            # matters enormously here: "the market wants this and you nearly
            # have it" is a different instruction from "you have never touched
            # this".
            signal.standing = "refused"
            signal.graph_key = refusal.skill_key
            signal.graph_label = refusal.label
            signal.mastery = refusal.mastery
            signal.hops = refusal.hops
            signal.refusal_reason = refusal.reason
            continue

        signal.standing = "absent"
        if key:
            signal.graph_key = key
            signal.graph_label = rewrite_mod.skill_label(key)


_TREND_RANK = {"rising": 0, "steady": 1, "declining": 2}
_WEIGHT_RANK = {"must_have": 0, "nice_to_have": 1, "context": 2}


def _order(signals: list[Signal]) -> list[Signal]:
    """Must-haves before nice-to-haves, rising before steady, then by demand.

    Deliberately not "gaps first". This mode reports the market; deciding what
    to do about it is Gap Analysis's job, and an ordering that buries what
    somebody already has under what they lack is an ordering with an opinion.
    """
    return sorted(
        signals,
        key=lambda s: (
            _WEIGHT_RANK.get(s.weight, 2),
            _TREND_RANK.get(s.trend, 1),
            -s.demand,
            s.skill.lower(),
        ),
    )


# --- the deterministic floor --------------------------------------------------


def _deterministic(
    who: field_mod.Field, results: list[search_mod.Result]
) -> tuple[str, list[Signal]]:
    """What can be said with no model: which known skills the sources mention.

    Counting ontology terms across the fetched pages is a crude demand proxy and
    it is an honest one — every count is a real occurrence in a real page, and
    the source numbers are exact. It cannot tell rising from common, so it never
    claims to: everything it produces is `steady`.
    """
    if not results:
        return "", []

    corpus = [(i, r.text.lower()) for i, r in enumerate(results, start=1)]
    counts: dict[str, tuple[int, set[int]]] = {}
    for key, label in _ontology_terms():
        hits, where = 0, set()
        needle = label.lower()
        if len(needle) < 3:
            continue
        for n, text in corpus:
            found = text.count(needle)
            if found:
                hits += found
                where.add(n)
        # Two independent sources, not two mentions in one blog post.
        if len(where) >= 2:
            counts[label] = (hits, where)

    top = sorted(counts.items(), key=lambda kv: (-len(kv[1][1]), -kv[1][0]))[:MAX_SIGNALS]
    signals = [
        Signal(
            skill=label,
            trend="steady",
            weight="context",
            demand=min(len(where) / max(len(results), 1), 1.0),
            why=f"named by {len(where)} of the {len(results)} sources read",
            sources=sorted(where)[:4],
        )
        for label, (_, where) in top
    ]
    headline = (
        f"Read {len(results)} sources on {who.role or 'your field'}. "
        f"Counting only what they name outright — no interpretation."
    )
    return headline, signals


_TERMS: list[tuple[str, str]] | None = None


def _ontology_terms() -> list[tuple[str, str]]:
    global _TERMS
    if _TERMS is None:
        from packages.graph.ontology import load_files

        skills, _ = load_files("v1")
        _TERMS = [(s["key"], s["label"]) for s in skills]
    return _TERMS


# --- prose --------------------------------------------------------------------


def compose(report: MarketReport) -> str:
    """The answer, written from the report with no model involved.

    The floor, and the thing shown whenever the writer's prose fails its checks.
    Cites both namespaces exactly as the model is required to.
    """
    if not search_mod.is_available():
        return (
            "Web search is switched off (`SEARCH_PROVIDER=none`), so there is no "
            "market half to this answer. Everything I can tell you comes from "
            "your own graph — ask in **Skill Inference** instead."
        )
    if report.is_empty:
        # The two failures look identical in an empty list and are completely
        # different things to be told. One is about the question; the other is a
        # property of the deployment with a one-line fix.
        problem = report.search.error or ""
        if "throttl" in problem or "rate" in problem.lower():
            return (
                f"**The search provider is throttling us**, so there is no market "
                f"half to this answer — nothing here is a finding about "
                f"{report.field.role or 'your field'}.\n\n{problem}"
            )
        return (
            f"I searched for {report.field.role or 'your field'} and got nothing "
            f"usable back. That is a search failure, not a finding about the "
            f"market — try naming the role or the technology you mean."
            + (f"\n\n{problem}" if problem else "")
        )

    who = report.field
    out = [report.headline or f"What the market is asking of a {who.role}."]

    if who.basis == "graph":
        out.append(
            f"\nRead against your graph: you are credited with "
            f"{len(who.skills)} skills, centred on {', '.join(who.topics[:2]) or 'no clear area'}."
        )

    must = [s for s in report.signals if s.weight == "must_have"]
    if must:
        out.append("\n**Treated as requirements**\n")
        for s in must[:6]:
            out.append(_line(s))

    nice = [s for s in report.signals if s.weight == "nice_to_have"]
    if nice:
        out.append("\n**Listed as a plus**\n")
        for s in nice[:4]:
            out.append(_line(s))

    rising = [s for s in report.rising if s.weight == "context"]
    if rising:
        out.append("\n**Rising, but not yet a requirement**\n")
        for s in rising[:4]:
            out.append(_line(s))

    held, gaps = len(report.held), len(report.gaps)
    out.append(
        f"\nOf {len(report.signals)} things the market named, you can already "
        f"prove {held} and {gaps} are not in your graph."
    )
    out.append(
        f"\nRead from {len(report.sources)} sources: "
        + ", ".join(f"[[source:{i}]]" for i in range(1, len(report.sources) + 1))
        + "."
    )
    return "\n".join(out)


def _line(s: Signal) -> str:
    cites = " ".join(f"[[source:{n}]]" for n in s.sources[:3])
    if s.standing == "held":
        standing = f"— you have this ({_cite(s.graph_key)} mastery {s.mastery:.2f})"
    elif s.standing == "refused":
        standing = f"— reached but not credited ({_cite(s.graph_key)})"
    else:
        standing = "— not in your graph"
    trend = {"rising": "rising", "declining": "declining", "steady": ""}[s.trend]
    bits = [b for b in (trend, s.why) if b]
    return f"- **{s.skill}** {standing}. {' · '.join(bits)} {cites}".rstrip()


def _cite(key: str) -> str:
    return f"[[{key}]]" if key else ""


# --- the picture --------------------------------------------------------------


def build_tree(report: MarketReport) -> dict:
    """The market as a tree: the field, then what it wants, grouped by standing.

    Grouped by standing rather than by trend because that is the axis the reader
    is actually scanning for — "what of this do I already have" — and the trend
    is carried on each leaf anyway.
    """
    if report.is_empty:
        return tree.empty("no market signal found")

    root = tree.Node(
        id="market",
        label=report.field.role or "your field",
        kind="root",
        detail=f"{len(report.signals)} signals from {len(report.sources)} sources",
    )

    groups = (
        ("held", "you can prove", [s for s in report.signals if s.standing == "held"]),
        ("near", "reached, not credited", [s for s in report.signals if s.standing == "refused"]),
        ("absent", "not in your graph", [s for s in report.signals if s.standing == "absent"]),
    )
    for gid, label, members in groups:
        if not members:
            continue
        group = root.add(
            tree.Node(
                id=f"g:{gid}", label=label, kind="cluster",
                detail=f"{len(members)} of {len(report.signals)}",
                score=len(members) / max(len(report.signals), 1),
            )
        )
        for i, s in enumerate(tree.fold(members, noun="more")):
            # `fold` appends its own `Node` sentinel for the overflow. Added
            # as-is; rebuilding it would duplicate the one place that decides
            # what "+3 more" looks like.
            if isinstance(s, tree.Node):
                group.add(s)
                continue
            group.add(
                tree.Node(
                    id=f"g:{gid}:{i}",
                    label=s.skill,
                    kind="skill" if s.standing == "held" else "evidence",
                    key=s.graph_key,
                    detail=f"{s.trend} · {s.weight.replace('_', ' ')} · {s.why}"[:160],
                    score=s.demand,
                    hops=s.hops,
                    inferred=s.trend == "rising",
                    refused=s.standing == "refused",
                )
            )
    return tree.binarise(root)
