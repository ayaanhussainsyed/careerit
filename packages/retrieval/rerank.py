"""Reranking: the only stage that can tell "mentions X" from "is evidence of X".

Fusion ranks by how *findable* something was. That is a question about strings.
The question a person asked is about meaning, and the two come apart constantly
in this corpus:

    question   "do I have evidence I can design a distributed system?"
    hit A      "Reviewed a colleague's Raft PR and left three comments."
    hit B      "Implemented Raft leader election, including the randomised
                election timeout that prevents split votes."

Both are drowning in the same terms, so both fuse high. Only one of them is
evidence of designing anything. No amount of channel-mixing separates them,
because the separation is not lexical.

Two implementations, same interface. The model reads the candidates against the
question; the deterministic fallback scores overlap, tier and channel agreement.
The fallback is not a stub — it runs whenever there is no API key, it is what
the tests exercise, and it is deliberately biased toward *provenance* over
wording, since that is the one signal a keyword scorer can read that actually
correlates with "this is proof".

The reranked score is **blended** with the fused score rather than replacing it.
A reranker looking at a 200-character claim in isolation has lost the evidence
that three independent phrasings of the question all found it, and that evidence
is real. 0.7/0.3 in favour of the reranker.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from packages.agents import client as agents
from packages.retrieval.search import Hit

logger = logging.getLogger(__name__)

# How many candidates the model reads. Beyond this the tail is fused noise and
# the prompt cost stops paying for itself.
RERANK_WINDOW = 20

# Below this many candidates, the deterministic scorer does it alone.
#
# Reranking exists to separate "mentions X" from "is evidence of X" among
# candidates that fused indistinguishably — that is a problem about a *crowd*.
# With two or three rows there is no crowd: they are all going to be shown, in
# an order the overlap-and-provenance scorer gets right, and the model is being
# paid to sort a list it cannot shorten.
#
# Measured before this existed: 30.4 seconds and 3,887 completion tokens to
# order a handful of rows, inside a 116-second answer to `is that so?`. That is
# a quarter of the wait for a reordering nobody could have noticed.
RERANK_FLOOR = 4

# Reranker's share of the final score. See the module docstring.
RERANK_WEIGHT = 0.7

# What a tier is worth as a prior in the deterministic path. This is a claim
# about provenance, not about relevance, and it is kept small for that reason —
# it breaks ties between comparable matches; it does not float an irrelevant
# Tier A above a relevant Tier C.
TIER_PRIOR = {"a": 1.0, "b": 0.85, "c": 0.6, "d": 0.25}

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and any are as at be by can do does did for from had has have how i "
    "if in is it its me my of on or that the their them there they this to was "
    "were what when where which who why will with you your".split()
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "ranked": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer", "description": "The candidate number."},
                    "relevance": {
                        "type": "number",
                        "description": "0 = unrelated. 0.5 = mentions the topic. "
                                       "1 = directly demonstrates it.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "One short clause. Why this score.",
                    },
                },
            },
        }
    },
}


@dataclass
class RerankReport:
    model_used: bool
    scored: int
    usage: agents.Usage
    #: Why the model did not run, when it did not. Recorded rather than inferred
    #: from `model_used`, because "no API key", "the provider failed" and "too
    #: few candidates to be worth it" are three different facts and only the
    #: last one is a decision this code made.
    skipped: str = ""

    def to_trace(self) -> dict:
        return {
            "model_used": self.model_used,
            "scored": self.scored,
            "weight": RERANK_WEIGHT,
            "skipped": self.skipped,
        }


def _tokens(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP and len(w) > 2}


def deterministic_score(question: str, hit: Hit) -> tuple[float, str]:
    """Relevance without a model. Overlap, provenance, and channel agreement.

    Weighted so that overlap dominates — it is the only term that is about the
    question at all — but cannot win alone: a claim that repeats the question's
    words and nobody can check is exactly the thing this product refuses to
    treat as proof.
    """
    q = _tokens(question)
    d = _tokens(hit.text)
    if not q:
        overlap = 0.0
    else:
        shared = q & d
        # Recall against the question, not Jaccard: a long, rich claim should
        # not be penalised for containing words the question did not use.
        overlap = len(shared) / len(q)

    tier = TIER_PRIOR.get(hit.tier or "", 0.5 if hit.kind != "evidence" else 0.25)
    breadth = len(hit.ranks) / 3.0
    score = 0.55 * overlap + 0.2 * tier + 0.15 * breadth + 0.10 * hit.confidence

    if overlap >= 0.5:
        reason = "covers most of what was asked"
    elif overlap > 0:
        reason = "touches part of the question"
    else:
        reason = "no shared terms; retrieved by meaning alone"
    return min(score, 1.0), reason


def _candidate_block(hits: list[Hit]) -> str:
    lines = []
    for i, hit in enumerate(hits):
        tier = f"tier {hit.tier.upper()}" if hit.tier else hit.kind
        lines.append(f"[{i}] ({tier}) {_clip(hit.text)}")
    return "\n".join(lines)


def _clip(text: str, limit: int = 320) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def rerank(
    question: str,
    hits: list[Hit],
    *,
    limit: int = 12,
    window: int = RERANK_WINDOW,
    reads_hits: bool = True,
) -> tuple[list[Hit], RerankReport]:
    """Score candidates against the question and re-order. Mutates and returns `hits`.

    Only the window is rescored. Everything past it keeps its fused position and
    sorts below — a candidate ranked 30th by three fused channels is not a
    silent drop, it is simply not in contention.

    `reads_hits=False` says the caller's answer is built from graph traversals
    rather than from these rows, so their order reaches the reader only as
    context. The deterministic scorer still runs — everything is still scored
    and ordered — and the 30-50 second model call does not. See
    `Intent.reads_hits`.
    """
    if not hits:
        return [], RerankReport(model_used=False, scored=0, usage=agents.Usage())

    head, tail = hits[:window], hits[window:]
    best_fused = max((h.fused for h in hits), default=0.0) or 1.0

    model_used = False
    usage = agents.Usage()
    skipped = ""

    if not agents.is_available():
        skipped = "no model configured"
    elif not reads_hits:
        skipped = "this answer is not decided by how these rows are ordered"
    elif len(head) < RERANK_FLOOR:
        skipped = f"only {len(head)} candidate{'' if len(head) == 1 else 's'}"

    if not skipped:
        try:
            completion = agents.complete_json(
                agents.Stage.RERANK,
                "rerank",
                f"Question:\n{question}\n\nCandidates:\n{_candidate_block(head)}\n",
                _SCHEMA,
            )
            usage = completion.usage
            for row in (completion.data or {}).get("ranked") or []:
                index = row.get("id")
                if not isinstance(index, int) or not 0 <= index < len(head):
                    continue      # a hallucinated index points at nothing; skip it
                head[index].rerank = max(0.0, min(float(row.get("relevance", 0.0)), 1.0))
                head[index].rerank_reason = (row.get("reason") or "").strip()
            model_used = True
        except (agents.ModelUnavailable, agents.ModelRefused, agents.ModelError) as exc:
            # Same contract as rewriting: a reranker outage degrades ordering,
            # it does not fail the answer.
            logger.warning("rerank fell back to the deterministic scorer: %s", exc)
            skipped = f"model unavailable: {str(exc)[:80]}"

    for hit in head:
        if hit.rerank is None:
            hit.rerank, hit.rerank_reason = deterministic_score(question, hit)
        hit.score = (
            RERANK_WEIGHT * hit.rerank
            + (1 - RERANK_WEIGHT) * (hit.fused / best_fused)
        )

    for hit in tail:
        # Never allowed to outrank a scored candidate, however well it fused.
        hit.score = (1 - RERANK_WEIGHT) * (hit.fused / best_fused)

    ranked = sorted(head, key=lambda h: (-h.score, h.key)) + tail
    return ranked[:limit], RerankReport(
        model_used=model_used, scored=len(head), usage=usage, skipped=skipped
    )
