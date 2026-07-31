"""Does this belong to this person at all?

A distinct question from triage. Triage asks "is a full read worth it" — a
quality judgement about work we already accept is theirs. This asks whether it
is theirs, and it runs first, because a beautifully written account of somebody
else's career should not be scored on its merits and then filed under yours.

Two layers, cheapest first:

  rules   Ownership is unusually legible in grammar. "My grandmother's
          portfolio" and "she completed her dissertation" both give themselves
          away without a model, and so does keyboard mashing. Free, instant,
          and catches the obvious cases.
  model   Everything the rules cannot settle.

The asymmetry that governs both: wrongly rejecting something erases a real piece
of a person's history and they never find out why. Wrongly keeping something
adds one weak item, which the tier system marks unproven anyway. So both layers
resolve genuine doubt by keeping.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from packages.agents import client as agents

BATCH_SIZE = 20
HEAD_CHARS = 700

# Possessives pointing away from the writer, at a named relation or role. The
# `\b...'s\b` shape is what makes "my grandmother's portfolio" legible without
# understanding a word of it.
_SOMEONE_ELSE = re.compile(
    r"\b(?:my|our)\s+(?:grand(?:mother|father|ma|pa|son|daughter)|mother|father|mum|mom|dad|"
    r"sister|brother|wife|husband|partner|son|daughter|aunt|uncle|cousin|niece|nephew|"
    r"friend|colleague|neighbour|neighbor|boss|manager|teacher|student|client)\b",
    re.IGNORECASE,
)
# Third-person narration throughout is a strong signal, but only when first
# person is absent — plenty of real writing says "she asked me to".
_THIRD_PERSON = re.compile(r"\b(?:he|she|they|his|her|their|him)\b", re.IGNORECASE)
_FIRST_PERSON = re.compile(r"\b(?:i|me|my|mine|we|our|us)\b", re.IGNORECASE)

# The writer as the actor: "I coordinate", "we rebuilt". This is what stops the
# possessive rule from throwing away real work — "I coordinate my father's care"
# is the writer's job, and rejecting it would erase the unpaid caring work that
# a career product is least likely to hear about and most likely to undervalue.
_I_DID = re.compile(
    r"\b(?:i|we)\s+(?:\w+ly\s+)?"
    r"(?:am|was|have|had|do|did|built|build|wrote|write|ran|run|led|lead|made|make|"
    r"designed|design|created|create|taught|teach|managed|manage|coordinate|"
    r"coordinated|organised|organized|planned|plan|set|rewrote|rewrite|revised|"
    r"revise|handled|handle|fixed|fix|shipped|ship|analysed|analyzed|delivered|"
    r"deliver|maintain|maintained|support|supported|helped|help|started|start|"
    r"spent|spend|keep|kept|own|owned)\b",
    re.IGNORECASE,
)

_LOREM = re.compile(r"\blorem ipsum\b|\bdolor sit amet\b", re.IGNORECASE)
_MASH = re.compile(r"\b(?:asdf|qwerty|zxcv|test{2,}|aaa+|xxx+|123456)\b", re.IGNORECASE)
_WORD = re.compile(r"\b[\w'-]+\b")

MIN_REAL_WORDS = 12
# Below this share of distinct words, it is a repeated token rather than prose.
MIN_DISTINCT_RATIO = 0.25


# Where an item came from. The model is told this because it usually settles the
# question before a word is read: a page on somebody's own domain is theirs, and
# so is a note they typed thirty seconds ago. Only `bulk` — a listed drive or
# account nobody hand-picked from — needs real judgement.
PROVENANCE = {
    "notes": "typed",
    "resume_upload": "uploaded",
    "document_upload": "uploaded",
    "archive_upload": "uploaded",
    "linkedin_export": "own-account",
    "social_export": "own-account",
    "github": "own-account",
    "personal_site": "own-website",
}
# Everything not listed is treated as bulk, which is the cautious default.
DEFAULT_PROVENANCE = "bulk"

# Sources where ownership is structural rather than a judgement call. Nothing
# from these reaches the model at all: the person typed it, chose it, or gave us
# the address. The rules still run — they are what catches a pasted description
# of somebody else's portfolio.
OWNERSHIP_IS_GIVEN = frozenset({"notes", "resume_upload", "document_upload",
                                "personal_site", "github"})


@dataclass
class Verdict:
    artifact_id: str
    belongs: bool
    whose: str = "unclear"          # 'self' | 'other' | 'unclear'
    reason: str = ""
    by: str = "rules"               # 'rules' | 'model'


@dataclass
class RelevanceResult:
    kept: list = field(default_factory=list)
    rejected: list[Verdict] = field(default_factory=list)
    verdicts: dict[str, Verdict] = field(default_factory=dict)
    escalated: int = 0
    trace: agents.Trace | None = None


# --- the free layer -----------------------------------------------------------


def inspect(title: str, body: str | None, *, body_pending: bool = False) -> Verdict | None:
    """A rules verdict, or None when the rules cannot tell.

    Returning None is the common case and the intended one — this layer exists
    to remove the obvious, not to adjudicate.

    `body_pending` means the content has not been fetched yet, so `title` is all
    there is *so far* — not all there is. The distinction is the whole reason
    this flag exists. A GitHub repository is enumerated as a name and its README
    is read two stages later, so without the flag every repository was measured
    against MIN_REAL_WORDS as if a name were a document, and "careerit" was
    rejected as "too short to describe anything" before a line of it was ever
    read. That silently deleted every repository anyone ever connected.
    """
    text = f"{title}\n{body or ''}".strip()
    words = _WORD.findall(text)

    if _LOREM.search(text) or _MASH.search(text):
        return Verdict("", False, "unclear", "looks like test input")

    # Volume rules judge how much was written. They can only run against the
    # finished text; against a placeholder they measure our own fetch order.
    if not body_pending:
        if len(words) < MIN_REAL_WORDS:
            return Verdict("", False, "unclear", "too short to describe anything")

        lowered = [w.lower() for w in words]
        if len(set(lowered)) / len(lowered) < MIN_DISTINCT_RATIO:
            return Verdict("", False, "unclear", "the same few words repeated")

    # A possessive pointing at a relation only settles it when the writer never
    # says they did anything. Otherwise the sentence is about their work and the
    # relation is just who it was for.
    if _SOMEONE_ELSE.search(text) and not _I_DID.search(text):
        match = _SOMEONE_ELSE.search(text).group(0)
        return Verdict("", False, "other", f"describes your {match.split()[-1]}'s work")

    # Sustained third person with no first person at all. Length-gated because a
    # short note can legitimately be written that way.
    third = len(_THIRD_PERSON.findall(text))
    first = len(_FIRST_PERSON.findall(text))
    if len(words) > 30 and third >= 4 and first == 0:
        return Verdict("", False, "other", "written about someone else throughout")

    return None


_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["items"],
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "belongs", "whose", "reason"],
                "properties": {
                    "id": {"type": "string"},
                    "belongs": {"type": "boolean"},
                    "whose": {"type": "string", "enum": ["self", "other", "unclear"]},
                    "reason": {"type": "string"},
                },
            },
        }
    },
}


def check(
    items: list[tuple[str, str, str | None]],
    *,
    use_model: bool = True,
    source_kind: str = "",
    body_pending: bool = False,
) -> RelevanceResult:
    """Decide ownership for `(artifact_id, title, body)` triples.

    `body_pending` says the caller has not fetched the content yet — true for
    any source that is re-read on demand rather than captured up front. It stops
    both layers from mistaking our fetch order for an absence of substance.
    """
    result = RelevanceResult(trace=agents.Trace(stage=agents.Stage.RELEVANCE))
    if not items:
        return result

    provenance = PROVENANCE.get(source_kind, DEFAULT_PROVENANCE)
    ownership_given = source_kind in OWNERSHIP_IS_GIVEN

    undecided: list[tuple[str, str, str | None]] = []
    for artifact_id, title, body in items:
        verdict = inspect(title, body, body_pending=body_pending)
        if verdict is None:
            undecided.append((artifact_id, title, body))
            continue
        verdict.artifact_id = artifact_id
        result.verdicts[artifact_id] = verdict

    # When the person gave us the thing itself, the rules are the whole check.
    # Asking a model "is this their work" about a page on their own website
    # produced answers like "describes a product, not your personal work" — a
    # founder's own product page, thrown away.
    #
    # An item whose body is still pending is excluded for a different reason:
    # there is nothing to show the model but a filename, and a model asked to
    # judge a filename will invent a rationale for whichever way it guesses.
    askable = [i for i in undecided if not (body_pending and not i[2])]
    if askable and use_model and not ownership_given and agents.is_available():
        result.escalated = len(askable)
        result.verdicts.update(_ask(askable, provenance, result.trace))

    # Anything still unjudged is kept. Silence is not a rejection.
    by_id = {i: (t, b) for i, t, b in items}
    for artifact_id in by_id:
        result.verdicts.setdefault(
            artifact_id, Verdict(artifact_id, True, "unclear", "")
        )

    for artifact_id, verdict in result.verdicts.items():
        if verdict.belongs:
            result.kept.append(artifact_id)
        else:
            result.rejected.append(verdict)
    return result


def _ask(
    items: list[tuple[str, str, str | None]],
    provenance: str,
    trace: agents.Trace,
) -> dict[str, Verdict]:
    """Batched ownership check. A failed batch keeps its items rather than
    losing them — an outage must not silently prune somebody's profile."""
    out: dict[str, Verdict] = {}
    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start : start + BATCH_SIZE]
        payload = [
            {
                "id": artifact_id,
                "came_from": provenance,
                "title": title[:160],
                "text": " ".join((body or "").split())[:HEAD_CHARS],
            }
            for artifact_id, title, body in batch
        ]
        try:
            completion = agents.complete_json(
                agents.Stage.RELEVANCE, "relevance",
                json.dumps(payload, ensure_ascii=False, indent=1), _SCHEMA,
            )
        except agents.ModelRefused:
            trace.refusals += 1
            continue
        except (agents.ModelError, agents.ModelUnavailable):
            trace.errors += 1
            continue

        trace.record(completion)
        known = {i for i, _, _ in batch}
        for item in completion.data.get("items", []):
            if item["id"] not in known:
                continue                       # ignore ids the model invented
            out[item["id"]] = Verdict(
                artifact_id=item["id"],
                belongs=bool(item["belongs"]),
                whose=item.get("whose") or "unclear",
                reason=(item.get("reason") or "").strip()[:120],
                by="model",
            )
    return out
