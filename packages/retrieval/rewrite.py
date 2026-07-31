"""Rewriting the query before it ever hits the index.

The gap this closes is not spelling. It is that people ask about themselves in
the vocabulary of *ambition* — "am I any good at distributed systems yet" — and
their graph is written in the vocabulary of *evidence* — "implemented Raft
leader election with randomised election timeouts". Those two strings have
almost no lexical overlap and only moderate vector similarity. Ranking cannot
repair that later; nothing downstream ever sees the row.

So one question becomes several queries:

  the canonical form      the question with the conversation folded in, so
                          "what about that one" is resolvable at all.
  the stripped form       interrogative scaffolding removed. "do I have any
                          evidence for kubernetes" carries four words of
                          grammar and one word of signal, and the grammar is
                          the part that dominates a short-text similarity.
  ontology expansions     every skill the question names, plus its aliases and
                          its label. This is where "k8s" reaches "Kubernetes"
                          and "a/b test" reaches "experimental design".

Model-assisted, deterministic-capable. With no API key the rules below still
produce a usable set — narrower, not broken — which is the same contract every
other model-touching stage in this codebase holds itself to.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime

from packages.agents import client as agents
from packages.graph.ontology import load_files
from packages.inference import when as when_mod
from packages.inference.intent import Intent, classify, reconcile

logger = logging.getLogger(__name__)

# How many queries actually reach the index. Each one costs an embedding call
# and three SQL channels, and past four the marginal query is a paraphrase of
# one already in the set — measured on the question bank in tests.
MAX_QUERIES = 4

# Interrogative scaffolding. Stripped to expose the signal, never used to
# *classify* — `packages.inference.intent` owns that and reads the original.
_SCAFFOLD = re.compile(
    r"\b(?:do|does|did|have|has|had|am|are|is|was|were|can|could|would|should|will)\s+i\b"
    r"|\b(?:what|which|who|whose|when|where|why|how)\b"
    r"|\b(?:show|tell|give|find|list|get)\s+me\b"
    r"|\b(?:any|some|my|mine|me|i|the|a|an|of|for|about|with|to|in|on|at|is|are|was)\b"
    r"|\b(?:evidence|proof|skills?|profile)\b\s+(?:for|of|about)\b"
    r"|\?",
    re.I,
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "canonical": {
            "type": "string",
            "description": "The question restated as a standalone sentence, with "
                           "anything the conversation implied made explicit.",
        },
        "intent": {
            "type": "string",
            "enum": [i.value for i in Intent],
        },
        "subject": {
            "type": "string",
            "description": "The one skill or topic the question is about, in the "
                           "person's own words. Empty if the question is about the "
                           "whole profile.",
        },
        "queries": {
            "type": "array",
            "description": "2-4 search strings phrased the way EVIDENCE is written "
                           "(what someone did), not the way questions are asked.",
            "items": {"type": "string"},
        },
        "skill_hints": {
            "type": "array",
            "description": "Ontology skill keys the question is about. Only keys "
                           "from the provided list.",
            "items": {"type": "string"},
        },
    },
}


@dataclass
class RewrittenQuery:
    """One question, expanded into everything the index should be asked."""

    original: str
    canonical: str
    intent: Intent
    subject: str = ""
    queries: list[str] = field(default_factory=list)
    skill_hints: list[str] = field(default_factory=list)
    as_of: when_mod.When | None = None
    model_used: bool = False
    usage: agents.Usage = field(default_factory=agents.Usage)

    def to_trace(self) -> dict:
        return {
            "original": self.original,
            "canonical": self.canonical,
            "intent": self.intent.value,
            "subject": self.subject,
            "queries": list(self.queries),
            "skill_hints": list(self.skill_hints),
            "as_of": self.as_of.iso if self.as_of else None,
            "as_of_label": self.as_of.label if self.as_of else None,
            "model_used": self.model_used,
        }


# --- the ontology, indexed for matching ---------------------------------------

_ALIAS_INDEX: list[tuple[str, str, str]] | None = None      # (needle, key, label)
_SKILL_KEYS: frozenset[str] = frozenset()
_SKILL_LABELS: dict[str, str] = {}


def _normalise(text: str) -> str:
    """Lowercase, punctuation to spaces, whitespace collapsed.

    Doing this to both sides is what lets "a/b testing" match "A/B tests" and
    "k8s," match "k8s" without a regex per alias.
    """
    return " " + re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip() + " "


def _index() -> list[tuple[str, str, str]]:
    global _ALIAS_INDEX, _SKILL_KEYS, _SKILL_LABELS
    if _ALIAS_INDEX is not None:
        return _ALIAS_INDEX
    skills, _ = load_files("v1")
    out: list[tuple[str, str, str]] = []
    labels: dict[str, str] = {}
    for s in skills:
        labels[s["key"]] = s["label"]
        for name in [s["label"], *s.get("aliases", [])]:
            needle = _normalise(name)
            # One- and two-character aliases match everything and mean nothing.
            if len(needle.strip()) < 3:
                continue
            out.append((needle, s["key"], s["label"]))
    # Longest needle first: "machine learning" must win over "learning".
    out.sort(key=lambda t: -len(t[0]))
    _ALIAS_INDEX = out
    _SKILL_KEYS = frozenset(labels)
    _SKILL_LABELS = labels
    return out


def known_skill_keys() -> frozenset[str]:
    _index()
    return _SKILL_KEYS


def skill_label(key: str) -> str:
    _index()
    return _SKILL_LABELS.get(key, key)


def match_skills(text: str, *, limit: int = 6) -> list[tuple[str, str]]:
    """Skills the text names outright, by label or alias. `[(key, label)]`."""
    hay = _normalise(text)
    seen: dict[str, str] = {}
    for needle, key, label in _index():
        if key in seen:
            continue
        if needle in hay:
            seen[key] = label
        if len(seen) >= limit:
            break
    return list(seen.items())


# --- the deterministic path ---------------------------------------------------


def _strip(question: str) -> str:
    stripped = _SCAFFOLD.sub(" ", question or "")
    stripped = re.sub(r"\s+", " ", stripped).strip()
    # If scaffolding was the whole sentence ("what do I know?") there is nothing
    # left, and an empty query is worse than the original.
    return stripped or (question or "").strip()


def deterministic(
    question: str, *, history: list[dict] | None = None, now: datetime | None = None
) -> RewrittenQuery:
    """Rules only. What runs when there is no API key, and the floor under the model."""
    question = (question or "").strip()
    intent = classify(question)
    matched = match_skills(question)

    queries: list[str] = [question]
    stripped = _strip(question)
    if stripped and stripped.lower() != question.lower():
        queries.append(stripped)

    # The ontology expansion. Label plus aliases, because the evidence text was
    # written by a person and may use any of them.
    _index()
    skills_file, _ = load_files("v1")
    by_key = {s["key"]: s for s in skills_file}
    for key, label in matched:
        aliases = by_key.get(key, {}).get("aliases", [])
        queries.append(" ".join([label, *aliases[:4]]))

    # Nothing named a skill, and stripping left something. Widen with the
    # previous user turn so a follow-up ("and that one?") retrieves at all.
    if not matched and history:
        previous = next(
            (m["body"] for m in reversed(history) if m.get("role") == "user"), ""
        )
        if previous:
            queries.append(f"{previous} {stripped}".strip())

    return RewrittenQuery(
        original=question,
        canonical=question,
        intent=intent,
        subject=matched[0][1] if matched else stripped,
        queries=_dedupe(queries)[:MAX_QUERIES],
        skill_hints=[k for k, _ in matched],
        as_of=when_mod.clamp(when_mod.parse(question, now=now), now=now),
        model_used=False,
    )


def _dedupe(queries: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for q in queries:
        q = (q or "").strip()
        norm = _normalise(q)
        if not q or norm in seen or len(q) < 2:
            continue
        seen.add(norm)
        out.append(q)
    return out


# --- the model path -----------------------------------------------------------


def rewrite(
    question: str,
    *,
    history: list[dict] | None = None,
    now: datetime | None = None,
) -> RewrittenQuery:
    """Expand a question into the set of queries the index should see.

    The deterministic result is computed first and always. When the model is
    available its output is *merged into* that rather than replacing it: the
    rules found exact ontology matches, which the model can miss, and the model
    found paraphrases, which the rules cannot produce. Losing either half made
    retrieval measurably worse in both directions.
    """
    base = deterministic(question, history=history, now=now)
    if not agents.is_available():
        return base

    # Whole-profile questions do not spend 45 seconds on a paraphrase nobody
    # reads. `Intent.reads_hits` documents why: for `infer_skills`, `identity`
    # and `time_travel` the answer is assembled from graph traversals, and the
    # queries this stage exists to improve only ever reach the reader as
    # `ALSO RETRIEVED` context. The deterministic expansion is more than enough
    # to populate that.
    #
    # Keyed off the deterministic intent, which is available before the call
    # rather than after it. That is the only reason this is decidable at all —
    # `intent.classify` is a regex over the question, and the rules that fire on
    # "what am I credited with" are exactly the certain ones.
    if not base.intent.reads_hits:
        logger.debug("skipping the rewrite model for %s", base.intent.value)
        return base

    context = _history_block(history)
    user = (
        f"Question:\n{question}\n\n"
        f"{context}"
        f"Ontology skill keys you may cite:\n{_skill_menu()}\n"
    )

    try:
        completion = agents.complete_json(
            agents.Stage.REWRITE, "rewrite", user, _SCHEMA
        )
    except (agents.ModelUnavailable, agents.ModelRefused, agents.ModelError) as exc:
        # Rewriting is an optimisation, not a gate. A failure here narrows
        # recall; raising would take the whole answer down with it.
        logger.warning("rewrite fell back to rules: %s", exc)
        return base

    data = completion.data or {}
    known = known_skill_keys()

    # Unknown keys are dropped rather than trusted. A hallucinated skill key
    # would sail through the SQL as an empty result set and turn "you have no
    # evidence for that" into a lie about a skill that does not exist.
    hints = _dedupe([*base.skill_hints, *(data.get("skill_hints") or [])])
    hints = [h for h in hints if h in known]

    queries = _dedupe([*base.queries, *(data.get("queries") or [])])

    canonical = (data.get("canonical") or "").strip() or base.canonical
    # The as-of is parsed from the canonical form too: the model is what
    # resolves "and what about before that?" into a sentence containing a month.
    as_of = base.as_of or when_mod.clamp(when_mod.parse(canonical, now=now), now=now)

    return RewrittenQuery(
        original=question,
        canonical=canonical,
        intent=reconcile(base.intent, data.get("intent")),
        subject=(data.get("subject") or "").strip() or base.subject,
        queries=queries[:MAX_QUERIES],
        skill_hints=hints,
        as_of=as_of,
        model_used=True,
        usage=completion.usage,
    )


def _history_block(history: list[dict] | None, *, turns: int = 4) -> str:
    if not history:
        return ""
    recent = [m for m in history if m.get("role") in ("user", "assistant")][-turns:]
    if not recent:
        return ""
    lines = [f"{m['role']}: {_clip(m.get('body') or '')}" for m in recent]
    return "Conversation so far (oldest first):\n" + "\n".join(lines) + "\n\n"


def _clip(text: str, limit: int = 400) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _skill_menu() -> str:
    """The ontology, one line per skill. Volatile per release, not per request,
    but it goes in the user message anyway: the system prefix is hashed and
    frozen, and a menu in it would make every prompt change a prompt-hash change."""
    skills, _ = load_files("v1")
    return "\n".join(f"{s['key']}  {s['label']}  [{s['domain']}]" for s in skills)
