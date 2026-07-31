"""What is this person actually asking?

Seven questions, and they want seven different traversals — not seven different
phrasings of one answer. "Do I have evidence for Kubernetes" is a lookup with a
yes/no at the end of it; "what kind of engineer am I" is a clustering over the
whole profile; "what did this look like in March" reads the bitemporal history
instead of the live rows. Running the same generic retrieval for all of them and
letting the model sort it out produces an answer that is fluent about the wrong
data, which is the failure mode that is hardest to notice.

Classification is deterministic first and model-assisted second, in that order
and not the other way round. The rules below are unambiguous where they fire —
"strongest evidence for X" is not a borderline case — and a rule that fires costs
nothing and cannot drift between releases. The rewriter (`packages.retrieval.
rewrite`) may *override* the deterministic guess, but only when the rules
abstained: a model is better at "so what am I, really?" than a keyword list will
ever be, and worse at being reproducible.
"""
from __future__ import annotations

import re
from enum import Enum


class Intent(str, Enum):
    """The seven things the tab can do. `GENERAL` is the honest catch-all."""

    #: "what am I credited with", "what do I know" — the closure, including the
    #: skills that appear in no source anywhere.
    INFER_SKILLS = "infer_skills"
    #: "do I have evidence for X" — a lookup against real rows, with a real no.
    EVIDENCE_FOR = "evidence_for"
    #: "what's my strongest evidence for X" — ranking a person's own proof.
    RANK_EVIDENCE = "rank_evidence"
    #: "what kind of engineer am I" — clustered summary of the whole profile.
    IDENTITY = "identity"
    #: "show me the graph" / "drill from this skill to what proves it".
    GRAPH = "graph"
    #: "what did my profile look like in March" — bitemporal reconstruction.
    TIME_TRAVEL = "time_travel"
    #: Anything else about skills.
    GENERAL = "general"

    @property
    def label(self) -> str:
        return {
            Intent.INFER_SKILLS: "inferring skills",
            Intent.EVIDENCE_FOR: "checking evidence",
            Intent.RANK_EVIDENCE: "ranking proof",
            Intent.IDENTITY: "clustering your profile",
            Intent.GRAPH: "walking the graph",
            Intent.TIME_TRAVEL: "rewinding the graph",
            Intent.GENERAL: "reading your graph",
        }[self]

    @property
    def reads_hits(self) -> bool:
        """Whether the ANSWER is built from search results, or from the graph.

        Not a performance flag — a description of where each answer comes from,
        which happens to have a large performance consequence.

        `answer.ground` reads three different things depending on intent. For
        `evidence_for`, `rank_evidence`, `graph` and `general`, retrieval is
        load-bearing: it is what resolves which skill the question is about
        (`_resolve_subject` reads `retrieval.hits`) and what the proof list is
        drawn from. For `infer_skills`, `identity` and `time_travel` it is not:
        those answers come out of `hops.adjudicate`, `identity.shape_of` and
        `asof.compare` — graph traversals that never look at a search result —
        and the hits appear only under the `ALSO RETRIEVED` heading as context.

        The consequence, measured: the model rewrite and the model rerank
        together cost 75-95 seconds on this deployment, and on a whole-profile
        question the entirety of what they buy is the ordering of a few context
        lines. `packages.retrieval` skips both for these three, which takes
        "what am I credited with?" from four sequential model calls to two.
        """
        return self not in WHOLE_PROFILE

    @property
    def ranks_hits(self) -> bool:
        """Whether the ORDER of retrieved rows is itself part of the answer.

        Narrower than `reads_hits`, and worth separating because the model
        reranker is the most expensive stage per unit of visible effect in the
        pipeline — 5,420 completion tokens and 42 seconds, measured, to order
        six rows.

        Tracing what that ordering actually reaches: for every intent, the
        evidence a person is shown comes from `evidence.strongest_for`, which is
        a graph query with its own scoring and never sees a search result. What
        the reranked order decides is (a) which skill node wins subject
        resolution in `answer._resolve_subject`, a job the overlap scorer does
        decisively because the question names the skill, and (b) the order of
        the `ALSO RETRIEVED` context lines.

        The exception is the pair below, where separating "mentions X" from "is
        evidence of X" is the question rather than a step toward it — that
        distinction is what `packages.retrieval.rerank` was built for, and it is
        worth paying for exactly there.
        """
        return self in RANKS_HITS


#: The three intents whose answers are graph traversals rather than searches.
#: Defined after the class because it names its own members.
WHOLE_PROFILE: frozenset[Intent] = frozenset({
    Intent.INFER_SKILLS,
    Intent.IDENTITY,
    Intent.TIME_TRAVEL,
})

#: The intents where how the rows are ordered IS the answer.
RANKS_HITS: frozenset[Intent] = frozenset({
    Intent.RANK_EVIDENCE,
    Intent.EVIDENCE_FOR,
})


# Ordered. The first pattern that matches wins, so the specific ones come first:
# "what is my strongest evidence for Raft" contains "evidence for", and ranking
# is the more precise reading of it.
_RULES: tuple[tuple[Intent, re.Pattern[str]], ...] = (
    (
        Intent.TIME_TRAVEL,
        re.compile(
            r"\b(as of|back (?:in|on|then)|used to|"
            r"look(?:ed)? like (?:in|on|back)|"
            r"(?:what|how) (?:did|was) .{0,40}\b(?:in|on|before|last)\b|"
            r"reconstruct|rewind|time travel|six months ago|\d+ (?:months?|years?|weeks?) ago)\b",
            re.I,
        ),
    ),
    (
        Intent.RANK_EVIDENCE,
        re.compile(
            r"\b(strongest|best|rank|ranked|ranking|top|weakest|"
            r"most convincing|strongest case)\b.{0,40}\b(evidence|proof|support)"
            r"|\b(evidence|proof)\b.{0,20}\b(rank|ranked|strongest|best|order)",
            re.I,
        ),
    ),
    # Whole-profile phrasings, ABOVE `evidence_for` on purpose. "What skills am
    # I credited with" contains "am I credited", which is otherwise a textbook
    # evidence lookup — and answering it as one returns the proof for a single
    # skill when the person asked for the list.
    (
        Intent.INFER_SKILLS,
        re.compile(
            r"\b(?:what|which|list|show|tell me)\b.{0,20}\b(?:skills?|abilities|"
            r"competenc(?:y|ies)|strengths)\b|"
            r"\bwhat (?:do|can) i (?:know|do)\b|"
            r"\bwhat did you (?:work out|infer|figure out)\b|"
            r"\bskills? i never named\b",
            re.I,
        ),
    ),
    (
        Intent.EVIDENCE_FOR,
        re.compile(
            r"\b(do|have) i (?:have|got)\b|\bany (?:evidence|proof)\b|"
            r"\bevidence (?:for|of|that)\b|\bproof (?:of|for|that)\b|"
            r"\bcan i (?:claim|say|prove)\b|\b(?:any )?good at\b|"
            r"\b(?:am i|would i be) (?:credited|able to claim)\b|\bback(?:ed)? up\b",
            re.I,
        ),
    ),
    (
        Intent.IDENTITY,
        re.compile(
            r"\bwhat kind of\b|\bwhat sort of\b|\bwhat type of\b|"
            r"\bwho am i\b|\bwhat am i\b|\bdescribe me\b|\bsum(?:marise|marize) me\b|"
            r"\bmy (?:profile|shape|identity) (?:overall|in general)\b|"
            r"\bam i (?:more of )?an? \w+ (?:engineer|developer|designer|analyst|nurse|marketer)\b",
            re.I,
        ),
    ),
    (
        Intent.GRAPH,
        re.compile(
            r"\b(graph|map|tree|diagram|visuali[sz]e|draw|chart|picture)\b|"
            r"\bdrill (?:down|into)\b|\bshow me how\b.{0,30}\bconnect",
            re.I,
        ),
    ),
    (
        Intent.INFER_SKILLS,
        re.compile(
            r"\bwhat (?:skills?|can i do|do i know|am i credited)\b|"
            r"\b(?:my|list my|show my) skills?\b|\bcredited with\b|"
            r"\binferred?\b|\bnever named\b|\bwhat did you work out\b",
            re.I,
        ),
    ),
)


def classify(question: str) -> Intent:
    """The deterministic guess. `GENERAL` means "the rules abstained"."""
    text = (question or "").strip()
    if not text:
        return Intent.GENERAL
    for intent, pattern in _RULES:
        if pattern.search(text):
            return intent
    return Intent.GENERAL


def reconcile(deterministic: Intent, model_says: str | None) -> Intent:
    """Combine the rules with what the rewriter proposed.

    The rules win when they fired. This is not deference to regexes for its own
    sake — it is that a rule firing on "strongest evidence for X" is *certain*,
    and a model that disagrees with a certainty is a model having a bad day, not
    a model knowing better. Where the rules abstained the model is strictly more
    informed, so it is taken as-is.
    """
    if deterministic is not Intent.GENERAL:
        return deterministic
    if not model_says:
        return deterministic
    try:
        return Intent(model_says.strip().lower())
    except ValueError:
        return deterministic
