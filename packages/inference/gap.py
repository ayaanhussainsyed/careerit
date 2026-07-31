"""Gap Analysis: the distance between what you can prove and what is wanted.

    question
       │
       ├─ market ────────  what the field is asking for, right now, with sources
       ├─ graph ─────────  what you are credited for, and what was refused
       ├─ subtract ──────  the join is already done; this reads it
       ├─ weight ────────  demand × pay × provability × prerequisites held
       └─ rank ──────────  what to do first, and what cannot be proven at all

**It runs Market Intelligence first, and that ordering is the whole design.** A
gap is not a property of a person. "You do not know Rust" is not a gap; it is a
fact, and an uninteresting one unless somebody is asking for Rust. The gap only
exists relative to a demand, so the demand has to be established before the
subtraction means anything — which is why this module imports `market` and not
the other way round.

Four weightings, and the third is the one nothing else does:

  demand        how consistently the market asks for it. From the sources.
  pay           whether a source said money about it. Usually unknown.
  provability   whether 48 hours could produce evidence a stranger could check.
                A gap you cannot close in a way that lands in the graph is a gap
                worth *knowing about* and not worth *starting on this weekend*,
                and saying so is more useful than inventing a project for it.
  prerequisites what you already hold that this sits on top of. A gap two
                inferential hops from your existing evidence is cheap; the same
                gap with nothing under it is a career change.

**Nothing already implied is ever recommended.** The join in `market` marks
every signal `held` / `refused` / `absent`, and `held` never reaches this
module's output. That is the rule the whole mode is judged on: being told to
learn something you have shipped is the fastest way to lose a reader's trust.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field as dc_field
from datetime import datetime

from packages.agents import client as agents
from packages.inference import field as field_mod
from packages.inference import hops, identity, market as market_mod, tree
from packages.ingest import store as ingest_store

logger = logging.getLogger(__name__)

MAX_GAPS = 8

#: How provable a gap is inside two days, as a multiplier on its priority.
#: These are the only numbers in the file that are a judgement rather than a
#: measurement, so they are named and in one place.
PROVABILITY = {"weekend": 1.0, "weeks": 0.6, "months": 0.25, "unprovable": 0.0}

EFFORTS = tuple(PROVABILITY)

_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "description": "One sentence: how far off they are, and from what. "
                           "Concrete. No encouragement.",
        },
        "gaps": {
            "type": "array",
            "description": "Only skills marked absent or refused. Never one they hold.",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string"},
                    "effort": {
                        "type": "string",
                        "enum": list(EFFORTS),
                        "description": "How long until there is evidence a "
                                       "stranger could check. 'unprovable' when "
                                       "no personal project could demonstrate it "
                                       "— things needing scale, a team, "
                                       "production traffic or years.",
                    },
                    "proof": {
                        "type": "string",
                        "description": "The specific artefact that would close "
                                       "it — what would exist afterwards that "
                                       "does not now. Empty when unprovable.",
                    },
                    "builds_on": {
                        "type": "array",
                        "description": "Graph skill keys they already hold that "
                                       "this sits on top of. Only keys given to you.",
                        "items": {"type": "string"},
                    },
                    "why_now": {
                        "type": "string",
                        "description": "One clause tying it to the market signal.",
                    },
                },
            },
        },
    },
}


@dataclass
class Gap:
    """One thing missing, and what it would take."""

    skill: str
    signal: market_mod.Signal
    effort: str = "weeks"
    proof: str = ""
    builds_on: list[str] = dc_field(default_factory=list)
    why_now: str = ""
    priority: float = 0.0

    @property
    def unprovable(self) -> bool:
        return self.effort == "unprovable"

    @property
    def nearly_there(self) -> bool:
        """Reached by the graph and declined — the cheapest gaps there are."""
        return self.signal.standing == "refused"

    def to_dict(self) -> dict:
        return {
            "skill": self.skill,
            "effort": self.effort,
            "proof": self.proof,
            "builds_on": list(self.builds_on),
            "why_now": self.why_now,
            "priority": round(self.priority, 3),
            "unprovable": self.unprovable,
            "nearly_there": self.nearly_there,
            "trend": self.signal.trend,
            "weight": self.signal.weight,
            "demand": round(self.signal.demand, 2),
            "pay_signal": self.signal.pay_signal,
            "sources": list(self.signal.sources),
            "graph_key": self.signal.graph_key,
            "refusal_reason": self.signal.refusal_reason,
        }


@dataclass
class GapReport:
    question: str
    market: market_mod.MarketReport
    verdict: str = ""
    gaps: list[Gap] = dc_field(default_factory=list)
    usage: agents.Usage = dc_field(default_factory=agents.Usage)
    model_used: bool = False
    ms: int = 0

    @property
    def field(self) -> field_mod.Field:
        return self.market.field

    @property
    def actionable(self) -> list[Gap]:
        return [g for g in self.gaps if not g.unprovable]

    @property
    def unprovable(self) -> list[Gap]:
        return [g for g in self.gaps if g.unprovable]

    @property
    def is_empty(self) -> bool:
        return not self.gaps

    def allowed_keys(self) -> set[str]:
        keys = self.market.allowed_keys()
        keys |= {g.signal.graph_key for g in self.gaps if g.signal.graph_key}
        for g in self.gaps:
            keys |= set(g.builds_on)
        return {k for k in keys if k}

    def to_dict(self) -> dict:
        return {
            "field": self.field.to_dict(),
            "verdict": self.verdict,
            "gaps": [g.to_dict() for g in self.gaps],
            "held": [s.to_dict() for s in self.market.held],
            "sources": [
                {"n": i, **r.to_dict()}
                for i, r in enumerate(self.market.sources, start=1)
            ],
            "counts": {
                "gaps": len(self.gaps),
                "actionable": len(self.actionable),
                "unprovable": len(self.unprovable),
                "held": len(self.market.held),
            },
            "search": self.market.search.to_trace(),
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
    now: datetime | None = None,
    on_stage=None,
) -> GapReport:
    """Market first, then subtract the graph, then rank what is left."""
    started = time.monotonic()

    def stage(name: str, detail: dict | None = None) -> None:
        if on_stage is None:
            return
        try:
            on_stage(name, detail or {})
        except Exception:  # noqa: BLE001
            pass

    # The graph reads happen once, here, and are handed down. `market.run` would
    # otherwise adjudicate again, and the closure is the most expensive read in
    # the system.
    adjudication = hops.adjudicate(tenant_id)
    shape = None
    if adjudication.credited:
        shape = identity.shape_of(
            adjudication, evidence_rows=ingest_store.evidence_rows(tenant_id, limit=None)
        )

    report = GapReport(
        question=question,
        market=market_mod.run(
            tenant_id, question,
            history=history, bundle=bundle,
            adjudication=adjudication, shape=shape, now=now,
            on_stage=on_stage,
        ),
    )

    candidates = report.market.gaps
    stage("subtracting", {
        "wanted": len(report.market.signals),
        "held": len(report.market.held),
        "missing": len(candidates),
    })

    if not candidates:
        report.verdict = _nothing_missing(report)
        report.ms = int((time.monotonic() - started) * 1000)
        return report

    if agents.is_available():
        stage("ranking", {})
        try:
            report.verdict, report.gaps, report.usage = _rank(
                question, report.market, adjudication, candidates
            )
            report.model_used = True
        except (agents.ModelUnavailable, agents.ModelRefused, agents.ModelError) as exc:
            logger.warning("gap ranking fell back: %s", exc)
            stage("degraded", {"reason": str(exc)[:200]})

    if not report.gaps:
        report.verdict, report.gaps = _deterministic(report.market, candidates)

    for g in report.gaps:
        g.priority = _priority(g)
    report.gaps.sort(key=lambda g: -g.priority)
    report.gaps = report.gaps[:MAX_GAPS]
    report.ms = int((time.monotonic() - started) * 1000)
    stage("ranked", {
        "gaps": len(report.gaps),
        "actionable": len(report.actionable),
        "unprovable": len(report.unprovable),
    })
    return report


def _priority(g: Gap) -> float:
    """What to do first.

    Demand is what makes a gap matter; provability is what makes it actionable
    this week; prerequisites make it cheap; and a `must_have` outranks a
    `nice_to_have` at equal demand because one screens you out and the other
    does not.

    An unprovable gap scores 0 on the provability term and is therefore always
    below anything actionable — but it is not dropped. "This is wanted and you
    cannot demonstrate it in a personal project" is a real finding, and hiding
    it would leave the reader thinking the list was complete.
    """
    s = g.signal
    demand = 0.35 * s.demand
    trend = 0.15 * (1.0 if s.trend == "rising" else 0.4 if s.trend == "steady" else 0.0)
    weight = 0.20 * (1.0 if s.weight == "must_have" else 0.5 if s.weight == "nice_to_have" else 0.15)
    pay = 0.10 * {"high": 1.0, "medium": 0.5, "low": 0.1, "unknown": 0.3}[s.pay_signal]
    provable = 0.15 * PROVABILITY.get(g.effort, 0.5)
    # Already reached by the closure and declined: the shortest distance in the
    # whole list, because the surrounding evidence exists and only the proof is
    # missing.
    near = 0.05 * (1.0 if g.nearly_there else min(len(g.builds_on) / 3.0, 1.0))
    return demand + trend + weight + pay + provable + near


def _rank(
    question: str,
    report: market_mod.MarketReport,
    adjudication: hops.Adjudication,
    candidates: list[market_mod.Signal],
) -> tuple[str, list[Gap], agents.Usage]:
    """One model pass. It weighs; it does not decide what is missing."""
    held = "\n".join(
        f"  [[{c.skill_key}]] {c.label} · mastery {c.mastery:.2f} · "
        f"{'checkable' if c.proven else 'their word only'}"
        for c in adjudication.credited[:20]
    ) or "  nothing credited yet"

    missing = "\n".join(
        f"  {s.skill} · {s.trend} · {s.weight.replace('_', ' ')} · "
        f"demand {s.demand:.2f} · pay {s.pay_signal}"
        + (f" · REACHED AND REFUSED: {s.refusal_reason}" if s.standing == "refused" else "")
        + f" · sources {s.sources}"
        for s in candidates
    )

    user = (
        f"THEIR QUESTION:\n{question or 'What am I missing?'}\n\n"
        f"THEIR FIELD: {report.field.role or 'unknown'} "
        f"({', '.join(report.field.topics) or 'no clear area'})\n\n"
        f"WHAT THEY CAN ALREADY PROVE — never list any of these as a gap, and "
        f"use their keys in `builds_on`:\n{held}\n\n"
        f"WHAT THE MARKET ASKED FOR THAT THEY DO NOT HOLD — rank exactly these, "
        f"add nothing:\n{missing}\n"
    )
    completion = agents.complete_json(agents.Stage.GAP, "gap", user, _SCHEMA)
    data = completion.data or {}

    by_name = {s.skill.strip().lower(): s for s in candidates}
    held_keys = {c.skill_key for c in adjudication.credited}
    gaps: list[Gap] = []
    seen: set[str] = set()

    for row in (data.get("gaps") or []):
        name = (row.get("skill") or "").strip()
        signal = by_name.get(name.lower())
        # A "gap" that was not in the candidate list is one the model invented,
        # and inventing gaps is exactly what this mode must not do. There is no
        # softer handling: it is dropped.
        if signal is None or name.lower() in seen:
            continue
        seen.add(name.lower())
        gaps.append(
            Gap(
                skill=signal.skill,
                signal=signal,
                effort=(row.get("effort") or "weeks").strip().lower()
                if (row.get("effort") or "").strip().lower() in EFFORTS else "weeks",
                proof=market_mod.clip_words(row.get("proof") or "", 260),
                # Prerequisites are only real if they are things the person
                # actually holds. A hallucinated key here would claim they have
                # a skill, through the back door of a recommendation.
                builds_on=[k for k in (row.get("builds_on") or []) if k in held_keys][:4],
                why_now=market_mod.clip_words(row.get("why_now") or "", 180),
            )
        )
    return (data.get("verdict") or "").strip(), gaps, completion.usage


def _deterministic(
    report: market_mod.MarketReport, candidates: list[market_mod.Signal]
) -> tuple[str, list[Gap]]:
    """The floor. Ranks by market signal alone and claims nothing about effort.

    Deliberately leaves `proof` empty rather than guessing at a project. The
    model's contribution to this mode is precisely the judgement about what
    could be demonstrated and how; without it, saying nothing is correct and
    inventing "build a small project" is not.
    """
    gaps = [
        Gap(
            skill=s.skill,
            signal=s,
            effort="weeks",
            proof="",
            why_now=s.why,
        )
        for s in candidates
    ]
    verdict = (
        f"{len(gaps)} of the {len(report.signals)} things the market named are "
        f"not in your graph. Ranked by how consistently the sources asked for "
        f"them — how long each would take to prove is a judgement I can't make "
        f"without a model."
    )
    return verdict, gaps


def _nothing_missing(report: GapReport) -> str:
    m = report.market
    if m.is_empty:
        # A gap only exists relative to a demand. With no market read, there is
        # nothing to subtract from, and saying "no gaps" would be the most
        # misleading possible answer.
        return market_mod.compose(m)
    return (
        f"Nothing. Every one of the {len(m.signals)} things these sources asked "
        f"for is already in your graph — which is worth treating with suspicion "
        f"as much as satisfaction: it usually means the sources were generic. "
        f"Name a specific role or paste a posting and I'll compare against that "
        f"instead."
    )


# --- prose --------------------------------------------------------------------


def compose(report: GapReport) -> str:
    """The answer, written from the report with no model involved."""
    if report.is_empty:
        return report.verdict or _nothing_missing(report)

    who = report.field
    out = [
        report.verdict
        or f"Measured against what {len(report.market.sources)} sources say a "
           f"{who.role} is asked for."
    ]

    held = report.market.held
    if held:
        names = ", ".join(f"[[{s.graph_key}]] {s.skill}" for s in held[:5] if s.graph_key)
        out.append(
            f"\nYou already cover {len(held)} of what was asked for"
            + (f" — {names}." if names else ".")
        )

    actionable = report.actionable
    if actionable:
        out.append("\n**Worth closing, hardest signal first**\n")
        for i, g in enumerate(actionable[:6], start=1):
            out.append(_gap_line(i, g))

    unprovable = report.unprovable
    if unprovable:
        out.append("\n**Wanted, but not provable on your own**\n")
        for g in unprovable[:3]:
            cites = " ".join(f"[[source:{n}]]" for n in g.signal.sources[:2])
            out.append(
                f"- **{g.skill}** — {g.why_now or 'asked for by the market'}. "
                f"Nothing you could build alone would demonstrate this; it needs "
                f"scale, a team, or production traffic. Knowing that is the "
                f"finding. {cites}"
            )

    out.append(
        f"\nRead from {len(report.market.sources)} sources: "
        + ", ".join(f"[[source:{i}]]" for i in range(1, len(report.market.sources) + 1))
        + "."
    )
    return "\n".join(out)


_EFFORT_WORD = {
    "weekend": "a weekend could produce proof",
    "weeks": "a few weeks of real work",
    "months": "months, realistically",
    "unprovable": "not provable alone",
}


def _gap_line(i: int, g: Gap) -> str:
    cites = " ".join(f"[[source:{n}]]" for n in g.signal.sources[:2])
    bits = [_EFFORT_WORD.get(g.effort, g.effort)]
    if g.signal.trend == "rising":
        bits.append("rising")
    if g.signal.weight == "must_have":
        bits.append("treated as a requirement")
    if g.nearly_there:
        bits.append(f"your graph already reached this and declined it — {g.signal.refusal_reason}")
    elif g.builds_on:
        bits.append("builds on " + ", ".join(f"[[{k}]]" for k in g.builds_on[:2]))

    line = f"{i}. **{g.skill}** — {' · '.join(bits)}. {cites}"
    if g.proof:
        line += f"\n   {g.proof}"
    return line


# --- the picture --------------------------------------------------------------


def build_tree(report: GapReport) -> dict:
    """The route the analysis took, as a tree.

    Drawn as the *pipeline* rather than as a flat list, because the ordering is
    the part worth showing: the market established what is wanted, the graph
    said what is held, and the gaps are what is left. A reader who can see that
    the demand came first can tell this apart from a generic learning plan.
    """
    if report.is_empty and not report.market.signals:
        return tree.empty("nothing to compare against yet")

    who = report.field
    root = tree.Node(
        id="gap",
        label=who.role or "your target",
        kind="root",
        detail=f"{len(report.market.sources)} sources · {len(report.gaps)} gaps",
    )

    market_node = root.add(
        tree.Node(
            id="n:market",
            label=f"market wants {len(report.market.signals)}",
            kind="cluster",
            detail="read from the web, not from your graph",
            score=1.0,
        )
    )
    for i, s in enumerate(tree.fold(report.market.signals, limit=4, noun="signals")):
        if isinstance(s, tree.Node):
            market_node.add(s)
            continue
        market_node.add(
            tree.Node(
                id=f"n:market:{i}", label=s.skill, kind="artifact",
                detail=f"{s.trend} · {s.weight.replace('_', ' ')}",
                score=s.demand, inferred=s.trend == "rising",
            )
        )

    held = report.market.held
    if held:
        held_node = root.add(
            tree.Node(
                id="n:held", label=f"you can prove {len(held)}", kind="cluster",
                detail="already in your graph — never listed as a gap",
                score=len(held) / max(len(report.market.signals), 1),
            )
        )
        for i, s in enumerate(tree.fold(held, limit=4, noun="held")):
            if isinstance(s, tree.Node):
                held_node.add(s)
                continue
            held_node.add(
                tree.Node(
                    id=f"n:held:{i}", label=s.graph_label or s.skill, kind="skill",
                    key=s.graph_key, detail=f"mastery {s.mastery:.2f}",
                    score=s.mastery, hops=s.hops, inferred=s.hops > 0,
                )
            )

    if report.gaps:
        gap_node = root.add(
            tree.Node(
                id="n:gaps", label=f"missing {len(report.gaps)}", kind="cluster",
                detail="wanted, and not in your graph", score=1.0,
            )
        )
        for i, g in enumerate(tree.fold(report.gaps, limit=5, noun="gaps")):
            if isinstance(g, tree.Node):
                gap_node.add(g)
                continue
            node = gap_node.add(
                tree.Node(
                    id=f"n:gap:{i}", label=g.skill, kind="evidence",
                    key=g.signal.graph_key,
                    detail=f"{_EFFORT_WORD.get(g.effort, g.effort)} · "
                           f"priority {g.priority:.2f}",
                    score=g.priority,
                    inferred=g.signal.trend == "rising",
                    refused=g.unprovable,
                )
            )
            if g.proof and not g.unprovable:
                node.add(
                    tree.Node(
                        id=f"n:gap:{i}:proof", label=tree._clip(g.proof, 40),
                        kind="artifact", detail=g.proof,
                    )
                )
    return tree.binarise(root)
