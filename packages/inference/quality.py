"""The check that runs before an answer is allowed out.

This product's entire claim is that it will not say something about a person
that it cannot back up. A language model writing prose over retrieved rows
breaks that claim by default and does it fluently, which is the dangerous
version: the failure is a well-formed paragraph, not an error.

So nothing reaches the user unchecked. Two layers, and the order matters.

**Deterministic gates first.** They are cheap, they cannot be talked out of it,
and they catch the failures that actually happen:

  unknown citation   A key the answer cites that retrieval never returned. This
                     is the signature of a fabricated reference and it is the
                     single most important check here, because a citation is the
                     one part of an answer a reader will not verify — it looks
                     like verification already happened.
  hop violation      Crediting a skill that `packages.inference.hops` refused.
                     The refusal is what makes the credits mean anything; an
                     answer that quietly reinstates it has removed the only
                     thing keeping the closure honest.
  tier overclaim     Words like "verified" or "anyone can check" over evidence
                     that is nothing but the person's own word. The tiers are
                     the product; this is the sentence that sells them out.
  ungrounded         Assertions with no citation at all while grounding existed.

**Then the critic.** A model reading the answer against the facts it was given,
asked to find the overclaim a regex cannot see — "led the migration" written
over evidence that says "took part in the migration". It runs on the same tier
of model as the writer, deliberately: a critic weaker than the writer it audits
approves exactly the confident, well-formed overclaim it exists to catch.

A blocking issue is not a warning. `answer.py` takes one repair pass with the
issues fed back, and if the second attempt still fails, it throws the prose away
and composes the answer deterministically from the graph. Being terse is a cost;
being wrong about somebody's career is not a cost this is allowed to pay.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from packages.agents import client as agents

logger = logging.getLogger(__name__)

#: Citations are written `[[evidence:github:a1b2c3:0]]` — a double bracket round
#: a graph key. Chosen because every key in this system is already
#: `kind:something`, so the pattern cannot collide with ordinary prose, and the
#: renderer turns it into a chip the reader can click through to the source.
CITE = re.compile(r"\[\[([a-z_]+:[^\]\s][^\]]*?)\]\]")

# Language that asserts independent verifiability. Only legitimate over Tier A,
# B or C evidence — Tier D is the person typing.
_PROOF_WORDS = re.compile(
    r"\b(verified|verifiable|independently|proven|proof that|"
    r"anyone can check|a stranger could|corroborated|confirmed by)\b",
    re.I,
)

# Hedges. Their presence turns an assertion into a proposal, which changes what
# counts as an overclaim — "this suggests you could claim X" is not "you have X".
_HEDGES = re.compile(
    r"\b(might|may|could|possibly|appears?|seems?|suggests?|likely|"
    r"not enough|no evidence|nothing (?:here|yet)|unproven|only your own word)\b",
    re.I,
)

# Text addressed to the writer, appearing in text addressed to the person. The
# answer is written to somebody about their own career; a heading out of the
# fact block or an instruction aimed at the model is always a defect, and it is
# the failure mode a model falls into when a prompt tells it what not to do —
# it repeats the prohibition rather than acting on it. Observed in the first
# end-to-end run as "Do not credit the following: SQL — …", which reads as the
# app telling the user off for something the graph decided.
#
# Two patterns, and the case-sensitivity is the point. A heading is only a
# heading when it is shouted — "Evidence for machine learning:" is an ordinary
# thing to write and must not be flagged, while a line beginning `EVIDENCE —`
# is the fact block bleeding through.
_LEAKED_HEADING = re.compile(
    r"^\s*(?:REFUSED|CREDITED|EVIDENCE|FACTS|INTENT|SUBJECT|AS OF|"
    r"ALSO RETRIEVED|PROFILE SHAPE|HOW THE INFERENCE|NOTHING IN THE PROFILE)\b",
    re.M,
)
_LEAKED_PHRASE = re.compile(
    r"\byou must not credit\b|\bdo not credit\b|\bdo not claim\b"
    r"|\bthe facts (?:block|you were given|i was given)\b"
    r"|\brefused items\b|\bas (?:instructed|per the facts)\b",
    re.I,
)


def _leak(prose: str):
    return _LEAKED_HEADING.search(prose) or _LEAKED_PHRASE.search(prose)

BLOCKING = frozenset({
    "unknown_citation", "hop_violation", "tier_overclaim", "ungrounded",
    "leaked_instruction",
})

_SCHEMA = {
    "type": "object",
    "properties": {
        "grounded": {
            "type": "boolean",
            "description": "Is every factual statement traceable to a supplied fact?",
        },
        "answers_question": {
            "type": "boolean",
            "description": "Does it answer what was actually asked?",
        },
        "overclaims": {
            "type": "boolean",
            "description": "Does it state anything more strongly than the evidence allows?",
        },
        "verdict": {"type": "string", "enum": ["pass", "revise", "fail"]},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "enum": ["overclaim", "off_question", "unsupported",
                                 "contradicts_facts", "missing_refusal"],
                    },
                    "detail": {
                        "type": "string",
                        "description": "Quote the phrase at fault and say what is wrong "
                                       "with it, in one sentence.",
                    },
                },
            },
        },
    },
}


@dataclass
class Issue:
    code: str
    detail: str
    severity: str = "blocking"       # blocking | advisory

    def to_dict(self) -> dict:
        return {"code": self.code, "detail": self.detail, "severity": self.severity}


@dataclass
class QualityReport:
    verdict: str = "answered"        # answered | insufficient | refused
    issues: list[Issue] = field(default_factory=list)
    model_used: bool = False
    citations: list[str] = field(default_factory=list)
    usage: agents.Usage = field(default_factory=agents.Usage)
    #: The critic was not run because the pipeline was over its time budget.
    #: Distinct from `model_used=False`, which also covers "no key" and "the
    #: critic errored" — this one is a decision, and it is surfaced in the UI.
    critic_skipped: bool = False

    @property
    def blocking(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "blocking"]

    @property
    def ok(self) -> bool:
        return not self.blocking

    def instructions(self) -> str:
        """The issues, phrased as corrections to hand back for a repair pass."""
        return "\n".join(f"- {i.code}: {i.detail}" for i in self.issues)

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "ok": self.ok,
            "issues": [i.to_dict() for i in self.issues],
            "model_used": self.model_used,
            "citations": list(self.citations),
            "critic_skipped": self.critic_skipped,
        }


def citations_in(text: str) -> list[str]:
    """Every key the answer cites, in order, deduplicated."""
    out: list[str] = []
    for match in CITE.findall(text or ""):
        key = match.strip()
        if key and key not in out:
            out.append(key)
    return out


def strip_citations(text: str) -> str:
    """The prose without the markers — for length checks and for the critic."""
    return CITE.sub("", text or "")


# --- the deterministic gates --------------------------------------------------


def check_structure(
    text: str,
    *,
    allowed_keys: set[str],
    refused_keys: set[str],
    claimed_skills: list[str],
    citable_keys: set[str],
) -> list[Issue]:
    """The four gates. No model, no network, no opinions."""
    issues: list[Issue] = []
    cited = citations_in(text)
    prose = strip_citations(text).strip()

    unknown = [k for k in cited if k not in allowed_keys]
    if unknown:
        issues.append(
            Issue(
                "unknown_citation",
                f"These citations point at nothing retrieval returned: "
                f"{', '.join(unknown[:5])}. Cite only keys from the facts you "
                f"were given, or make the statement without a citation.",
            )
        )

    reinstated = [k for k in claimed_skills if k in refused_keys]
    if reinstated:
        issues.append(
            Issue(
                "hop_violation",
                f"You credited {', '.join(reinstated[:5])}, which the graph "
                f"refused as too many inferential hops from any evidence. Say it "
                f"was refused and why; do not credit it.",
            )
        )

    # A proof word is only earned when at least one cited piece of evidence is
    # checkable. Hedged prose is exempt: "this could be verified if you connect
    # GitHub" is advice, not a claim that it has been.
    if _PROOF_WORDS.search(prose) and not _HEDGES.search(prose):
        evidence_cited = [k for k in cited if k.startswith("evidence:")]
        if evidence_cited and not any(k in citable_keys for k in evidence_cited):
            issues.append(
                Issue(
                    "tier_overclaim",
                    "You used the language of independent verification over "
                    "evidence that is Tier D — the person's own word. Say it "
                    "rests on their word alone.",
                )
            )

    leak = _leak(prose)
    if leak:
        issues.append(
            Issue(
                "leaked_instruction",
                f"“{leak.group(0).strip()}” is text from your instructions, not "
                f"something to say to the person. Report the outcome in your own "
                f"words — they are reading about their own career, and a refusal "
                f"is the graph's decision, not an order to them.",
            )
        )

    if allowed_keys and not cited and len(prose) > 160 and not _HEDGES.search(prose):
        issues.append(
            Issue(
                "ungrounded",
                "You were given facts and cited none of them. Every claim about "
                "this person must carry the key it came from.",
            )
        )

    return issues


# --- the critic ---------------------------------------------------------------


def critique(question: str, answer: str, facts: str) -> tuple[list[Issue], agents.Usage, bool]:
    """A second model reading the answer against the facts. Advisory unless it fails.

    Its findings are advisory by default and blocking only on `fail`, because a
    critic that can veto on taste turns every borderline phrasing into a repair
    round-trip the user waits for. `fail` means it found a statement the facts
    contradict, which is a different thing from a statement it would have
    phrased differently.
    """
    if not agents.is_available():
        return [], agents.Usage(), False

    user = (
        f"The question:\n{question}\n\n"
        f"The facts the writer was given:\n{facts}\n\n"
        f"The answer they wrote:\n{strip_citations(answer)}\n"
    )
    try:
        completion = agents.complete_json(agents.Stage.CRITIC, "critic", user, _SCHEMA)
    except (agents.ModelUnavailable, agents.ModelRefused, agents.ModelError) as exc:
        # The deterministic gates have already run and passed. Losing the critic
        # narrows what is caught; it does not let anything through those gates.
        logger.warning("critic unavailable, deterministic gates only: %s", exc)
        return [], agents.Usage(), False

    data = completion.data or {}
    verdict = (data.get("verdict") or "pass").lower()
    severity = "blocking" if verdict == "fail" else "advisory"

    issues = [
        Issue(
            code=(row.get("code") or "unsupported"),
            detail=(row.get("detail") or "").strip(),
            severity=severity,
        )
        for row in (data.get("issues") or [])
        if (row.get("detail") or "").strip()
    ]
    if verdict != "pass" and not issues:
        issues.append(
            Issue("unsupported", "The critic flagged the answer without naming a "
                                 "phrase. Tighten anything not directly supported.",
                  severity=severity)
        )
    return issues, completion.usage, True


def review(
    question: str,
    text: str,
    facts: str,
    *,
    allowed_keys: set[str],
    refused_keys: set[str],
    claimed_skills: list[str],
    citable_keys: set[str],
    had_grounding: bool,
    use_critic: bool = True,
) -> QualityReport:
    """Both layers. The report is what decides whether this answer is shown.

    `use_critic=False` drops the second layer and keeps the first. The caller
    passes it when the pipeline is already over its wall-clock budget — see
    `answer.BUDGET_SECONDS`. What is lost is the subtler overclaim a regex
    cannot see; what is kept is every gate that actually blocks an answer, all
    of which are deterministic and free. That is a real reduction in scrutiny
    and it is recorded on the report rather than hidden, so an answer nobody
    second-guessed can be told apart from one that passed.
    """
    issues = check_structure(
        text,
        allowed_keys=allowed_keys,
        refused_keys=refused_keys,
        claimed_skills=claimed_skills,
        citable_keys=citable_keys,
    )

    critic_issues, usage, model_used = ([], agents.Usage(), False)
    # No point paying for a critic on an answer the gates already rejected — it
    # is going to be rewritten regardless, and the gates say why.
    if not issues and use_critic:
        critic_issues, usage, model_used = critique(question, text, facts)

    report = QualityReport(
        verdict="answered" if had_grounding else "insufficient",
        issues=[*issues, *critic_issues],
        model_used=model_used,
        citations=citations_in(text),
        usage=usage,
        critic_skipped=not use_critic,
    )
    return report
