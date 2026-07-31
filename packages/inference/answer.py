"""One question in, one checked answer out.

    question
       │
       ├─ retrieve ──── rewrite, hybrid search, fuse, rerank
       ├─ ground ────── the graph reads that this intent actually needs
       ├─ adjudicate ── what may be credited, what is refused
       ├─ write ─────── prose over the facts, citing keys
       ├─ check ─────── deterministic gates, then a critic
       ├─ repair ────── one pass, with the issues fed back
       └─ compose ───── if it still fails: throw the prose away

The last step is the one that makes the rest safe. Every stage that touches a
model has a deterministic counterpart, and the deterministic path is not a
degraded mode bolted on for the no-API-key case — it is the *floor*. If the
model cannot produce an answer that survives the gates in two attempts, the
answer is written from the graph directly: shorter, flatter, and correct.

That is also why this module is testable without a network. `compose_*` are pure
functions of a `Grounding`, and a `Grounding` is a dataclass.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

from packages.agents import client as agents
from packages.ingest import store as ingest_store
from packages.inference import (
    asof,
    attachments as attach_mod,
    evidence as evidence_mod,
    hops,
    identity,
    quality,
    tree,
)
from packages.inference.intent import Intent
from packages.inference.modes import Mode, Routing
from packages.retrieval import rewrite as rewrite_mod
from packages.retrieval.engine import Retrieval, retrieve

logger = logging.getLogger(__name__)

# How many skills a whole-profile answer talks about. Past this the answer stops
# being an answer and becomes the list the person could already see on `/you`.
PROFILE_SKILL_LIMIT = 8

# How many pieces of evidence a single-skill answer ranks in prose. The tree
# shows more; prose that lists twelve claims is not prose.
PROOF_LIMIT = 6

# When the pipeline stops spending time on optional model work.
#
# Every model stage in this file already degrades to a deterministic path on
# failure. This makes it degrade on *slowness* too, which is the failure that
# actually happens: the provider does not error, it answers at eleven tokens a
# second, and the person watches a spinner for five minutes.
#
# The budget is checked before the critic and only before the critic, because
# the critic is the one model stage whose absence costs nothing that is
# load-bearing. The deterministic gates in `packages.inference.quality` —
# unknown citation, hop violation, tier overclaim, leaked instruction — are what
# actually block an answer, they are blocking regardless, and they cost
# microseconds. The critic catches the subtler overclaim on top of that, and an
# answer that has passed every hard gate and waited two minutes is better
# delivered than held for a second opinion.
#
# Overridable because the right number depends on the deployment, and this one
# is unusually slow.
BUDGET_SECONDS = float(os.environ.get("INFERENCE_BUDGET_S", "70") or 70)

_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "The answer in markdown. Cite graph keys inline as "
                           "[[key]]. Second person. No preamble.",
        },
        "credited_skills": {
            "type": "array",
            "description": "Skill keys you asserted the person holds. Must all "
                           "appear in the credited list you were given.",
            "items": {"type": "string"},
        },
        "insufficient": {
            "type": "boolean",
            "description": "True when the facts do not answer the question.",
        },
    },
}


# --- grounding ----------------------------------------------------------------


@dataclass
class Grounding:
    """Everything the answer is allowed to know. Nothing else reaches the model."""

    tenant_id: str
    question: str
    intent: Intent
    retrieval: Retrieval
    adjudication: hops.Adjudication

    subject_key: str = ""
    subject_label: str = ""

    proofs: list[evidence_mod.Proof] = field(default_factory=list)
    proofs_by_skill: dict[str, list[evidence_mod.Proof]] = field(default_factory=dict)
    shape: identity.Shape | None = None
    diff: asof.Diff | None = None
    paths: list[dict] = field(default_factory=list)
    evidence_rows: list[dict] = field(default_factory=list)
    #: Documents handed over in this conversation. Context, never evidence — see
    #: `packages.inference.attachments` for why that line is drawn in the schema
    #: as well as in the prompt.
    attachments: list[attach_mod.Attachment] = field(default_factory=list)

    @property
    def as_of_label(self) -> str:
        rw = self.retrieval.rewrite
        return rw.as_of.label if rw.as_of else ""

    @property
    def is_empty(self) -> bool:
        """Nothing in the PROFILE to answer from.

        Deliberately not widened to count attachments. A document does not make
        a profile non-empty — it is not evidence — and letting it flip this flag
        would turn "there is nothing here yet" into an answer that credits a
        person for a file they uploaded thirty seconds ago, which is the single
        failure this module is arranged to prevent. What attachments do change is
        whether the answer has anything to *say*, which is `has_context`.
        """
        return not self.adjudication.credited and not self.evidence_rows

    @property
    def has_context(self) -> bool:
        """Whether there is anything at all to write about, graph or document."""
        return not self.is_empty or bool(self.attachments)

    def allowed_keys(self) -> set[str]:
        """Every key an answer may cite. The citation gate is exactly this set."""
        keys = self.retrieval.keys()
        keys |= attach_mod.keys(self.attachments)
        keys |= {c.skill_key for c in self.adjudication.credited}
        keys |= {r.skill_key for r in self.adjudication.refused}
        keys |= {p.evidence_key for p in self.proofs}
        keys |= {p.artifact_key for p in self.proofs if p.artifact_key}
        for proofs in self.proofs_by_skill.values():
            keys |= {p.evidence_key for p in proofs}
            keys |= {p.artifact_key for p in proofs if p.artifact_key}
        keys |= {row["evidence_key"] for row in self.evidence_rows}
        if self.shape:
            keys |= {f"cluster:{c.cluster}" for c in self.shape.clusters}
        if self.diff:
            keys |= {m.skill_key for m in self.diff.then.skills}
            keys |= {m.skill_key for m in self.diff.now.skills}
        return {k for k in keys if k}

    def citable_keys(self) -> set[str]:
        """Evidence keys a stranger could check. Tier D is deliberately absent."""
        out = {p.evidence_key for p in self.all_proofs() if p.is_citable}
        out |= {
            row["evidence_key"] for row in self.evidence_rows
            if row.get("tier") in ("a", "b", "c")
        }
        out |= {h.key for h in self.retrieval.citable}
        return out

    def refused_keys(self) -> set[str]:
        return {r.skill_key for r in self.adjudication.refused}

    def all_proofs(self) -> list[evidence_mod.Proof]:
        seen: dict[str, evidence_mod.Proof] = {p.evidence_key: p for p in self.proofs}
        for proofs in self.proofs_by_skill.values():
            for p in proofs:
                seen.setdefault(p.evidence_key, p)
        return list(seen.values())

    # --- the fact block ------------------------------------------------------

    def as_prompt(self) -> str:
        """The facts, formatted for a model. The only thing it is given.

        Written as an explicit menu of what may and may not be said rather than
        as free text, because the two failure modes worth designing against —
        citing something that was not retrieved, and crediting something that
        was refused — are both failures to notice a boundary. A boundary stated
        as a heading is harder to miss than one implied by absence.
        """
        lines: list[str] = [f"INTENT: {self.intent.value}"]
        if self.subject_key:
            lines.append(f"SUBJECT: {self.subject_key} ({self.subject_label})")
        lines.append("")

        # Attached documents go first, and above the time-travel framing rather
        # than between it and CREDITED. The two blocks below are one argument —
        # "here is the past, here is today, do not confuse them" — and anything
        # inserted between them breaks the adjacency that makes it readable.
        # A fenced document is self-contained and survives being hoisted.
        if self.attachments:
            lines.append(attach_mod.as_prompt(self.attachments))
            lines.append("")

        # Time travel puts the past first, and says so.
        #
        # The current credited list has to be in this block — "gained since" is
        # defined against it — and the first version simply left it under its
        # usual CREDITED heading, above a short AS OF summary. The model read
        # the two as one list and reported today's sixteen skills, with today's
        # mastery figures, as the state of the profile in March. Every line was
        # individually true; the ordering made them misreadable as a set.
        #
        # A fact block that can be misread that way is a defect in the block,
        # not in the writer, and no amount of prompt wording fixes an ambiguity
        # that the structure creates. So the past is hoisted to the top, the
        # present is explicitly demoted to contrast, and the two can no longer
        # be confused for one another.
        #
        # Gated on the intent as well as the data. "A diff was computed" and
        # "the question was about a date" happen to coincide today because
        # `ground()` only computes one for `TIME_TRAVEL` — but keying the
        # framing off the data alone means any future caller that populates a
        # diff silently reframes an undated question as a historical one.
        time_travel = self.diff is not None and self.intent is Intent.TIME_TRAVEL
        if time_travel:
            d = self.diff
            label = d.then.label or str(d.then.at.date())
            lines.append(f"THE ANSWER IS ABOUT {label.upper()}, NOT TODAY.")
            lines.append("")
            lines.append(f"AS OF {label} — what they had THEN:")
            if d.then.is_empty:
                lines.append("  nothing at all. No evidence, no credited skills.")
            else:
                lines.append(
                    f"  {d.then.evidence_total} pieces of evidence "
                    f"({d.then.citable_count} checkable), "
                    f"{len(d.then.skills)} credited skills"
                )
                for m in d.then.skills[:PROFILE_SKILL_LIMIT]:
                    how = "direct" if not m.is_inferred else f"inferred, {m.nearest_hop} hop"
                    lines.append(
                        f"  [[{m.skill_key}]] {m.label} · mastery {m.mastery:.2f} · {how}"
                    )
            lines.append("")

        credited = self.adjudication.credited[:PROFILE_SKILL_LIMIT * 2]
        if credited:
            lines.append(
                "CREDITED TODAY — contrast only. Never describe these as the "
                "state back then:"
                if time_travel
                else "CREDITED — you may say they have these:"
            )
            for c in credited:
                proven = "checkable" if c.proven else "their word only"
                lines.append(
                    f"  [[{c.skill_key}]] {c.label} · mastery {c.mastery:.2f} · "
                    f"{c.basis} · {proven}"
                )
            lines.append("")

        if self.adjudication.refused:
            # Phrased as a report rather than a command. The earlier wording —
            # "you must NOT credit these" — came back verbatim in the answers,
            # addressed to the user as "Do not credit the following", which
            # reads as leaked instructions and blames the reader for a decision
            # the graph made. Four, not six: the model mentioned every one it
            # was given, and a wall of refusals buries the answer.
            lines.append(
                "REFUSED (the graph reached these and declined to stand behind "
                "them). Never state one as held. Mention at most two, in your "
                "own words, and only if they bear on the question:"
            )
            for r in self.adjudication.refused[:4]:
                lines.append(f"  [[{r.skill_key}]] {r.label} · {r.reason}")
            lines.append("")

        proofs = self.proofs or self.all_proofs()
        if proofs:
            lines.append("EVIDENCE — cite these by key:")
            for p in sorted(proofs, key=lambda p: -p.score)[:12]:
                tier = f"tier {p.tier.upper()}" if p.tier else "untiered"
                where = f" · from “{p.artifact_title}” ({p.source_kind})" if p.artifact_title else ""
                hop = f" · reached at {p.via_hops} hop{'' if p.via_hops == 1 else 's'}" if p.via_hops else ""
                lines.append(f"  [[{p.evidence_key}]] {tier}{hop} · “{p.claim}”{where}")
            lines.append("")

        context = [h for h in self.retrieval.hits if h.key not in {p.evidence_key for p in proofs}]
        if context:
            lines.append("ALSO RETRIEVED — relevant, ranked, cite by key:")
            for h in context[:8]:
                tier = f"tier {h.tier.upper()}" if h.tier else h.kind
                lines.append(f"  [[{h.key}]] {tier} · {h.text[:180]}")
            lines.append("")

        if self.shape:
            lines.append("PROFILE SHAPE:")
            lines.append(f"  {self.shape.headline()}")
            for c in self.shape.spine:
                names = ", ".join(s.label for s in c.top)
                lines.append(
                    f"  [[cluster:{c.cluster}]] {c.label} · {c.weight:.0%} of the "
                    f"credited mass · {names}"
                )
            lines.append(
                f"  breadth {self.shape.breadth:.2f} ({self.shape.stance}), "
                f"depth ratio {self.shape.depth_ratio:.2f}"
            )
            lines.append("")

        if time_travel:
            d = self.diff
            lines.append("WHAT CHANGED BETWEEN THEN AND NOW:")
            lines.append(
                f"  evidence {d.then.evidence_total} → {d.now.evidence_total}, "
                f"checkable {d.then.citable_count} → {d.now.citable_count}"
            )
            if d.gained:
                lines.append(
                    "  credited only since then: "
                    + ", ".join(m.label for m in d.gained[:8])
                )
            if d.lost:
                lines.append("  no longer credited: " + ", ".join(m.label for m in d.lost[:5]))
            if not d.gained and not d.lost:
                lines.append("  nothing gained or lost.")
            lines.append("")

        if self.paths:
            lines.append("HOW THE INFERENCE GOT THERE:")
            for p in self.paths[:5]:
                lines.append("  " + " → ".join(p["path"]) + f"  ({p['hops']} hops)")
            lines.append("")

        if self.is_empty:
            lines.append("NOTHING IN THE PROFILE. Say so plainly; invent nothing.")
            if self.attachments:
                # The dangerous shape: an empty graph and a document full of
                # accomplishments. Without this line the only material in the
                # prompt is the document, and a model writing about a person
                # from the only text it has been given will write about the
                # document as though it were them.
                lines.append(
                    "The attached document is the only text here. Discuss it, "
                    "quote it, answer questions about it — but their profile is "
                    "still empty, and nothing in that file has been credited to "
                    "them. Do not describe them as having any of it."
                )

        return "\n".join(lines).strip()

    def summary(self) -> dict:
        return {
            "intent": self.intent.value,
            "subject_key": self.subject_key,
            "subject_label": self.subject_label,
            "as_of": self.as_of_label,
            "credited": len(self.adjudication.credited),
            "refused": len(self.adjudication.refused),
            "proofs": len(self.all_proofs()),
            "hits": len(self.retrieval.hits),
            "attachments": len(self.attachments),
            "empty": self.is_empty,
        }


def _resolve_subject(retrieval: Retrieval, adjudication: hops.Adjudication) -> tuple[str, str]:
    """Which skill the question is about, if it is about one.

    Three sources in falling order of confidence: a skill key the rewriter
    matched outright, the top-ranked skill node retrieval returned, and nothing.
    Guessing a subject the person did not name turns a general question into a
    confidently specific wrong answer, so the third case stays empty.
    """
    for key in retrieval.rewrite.skill_hints:
        return key, rewrite_mod.skill_label(key)
    skill_hits = [h for h in retrieval.hits if h.kind == "skill"]
    if skill_hits:
        top = skill_hits[0]
        return top.key, (top.props or {}).get("label") or top.key
    return "", ""


def ground(
    tenant_id: str,
    retrieval: Retrieval,
    *,
    bundle: dict | None = None,
    now: datetime | None = None,
    attachments: list[attach_mod.Attachment] | None = None,
) -> Grounding:
    """Read exactly what this intent needs. Not everything, every time.

    A whole-profile question needs the closure and the evidence rows; a
    single-skill question needs that skill's proof chain and does not need the
    cluster arithmetic. Fetching both for every question would cost four extra
    round trips against a database where a round trip is the dominant cost.
    """
    intent = retrieval.rewrite.intent
    adjudication = hops.adjudicate(tenant_id)
    subject_key, subject_label = _resolve_subject(retrieval, adjudication)

    g = Grounding(
        tenant_id=tenant_id,
        question=retrieval.question,
        intent=intent,
        retrieval=retrieval,
        adjudication=adjudication,
        subject_key=subject_key,
        subject_label=subject_label,
        attachments=list(attachments or []),
    )

    wants_subject = intent in (
        Intent.EVIDENCE_FOR, Intent.RANK_EVIDENCE, Intent.GRAPH, Intent.GENERAL
    )
    if subject_key and wants_subject:
        g.proofs = evidence_mod.strongest_for(tenant_id, subject_key)
        g.paths = hops.implication_paths(tenant_id, subject_key)

    if intent in (Intent.INFER_SKILLS, Intent.IDENTITY, Intent.GRAPH):
        for credit in adjudication.credited[:PROFILE_SKILL_LIMIT]:
            g.proofs_by_skill[credit.skill_key] = evidence_mod.strongest_for(
                tenant_id, credit.skill_key, limit=3
            )

    if intent in (Intent.IDENTITY, Intent.INFER_SKILLS):
        g.evidence_rows = ingest_store.evidence_rows(tenant_id, limit=None)
        g.shape = identity.shape_of(adjudication, evidence_rows=g.evidence_rows)

    if intent is Intent.TIME_TRAVEL and retrieval.rewrite.as_of:
        when = retrieval.rewrite.as_of
        g.diff = asof.compare(tenant_id, when.at, label=when.label, now=now)

    if not g.evidence_rows and not g.proofs and not adjudication.credited:
        # Cheap existence check so `is_empty` distinguishes "profile is empty"
        # from "this question matched nothing", which are different answers.
        g.evidence_rows = ingest_store.evidence_rows(tenant_id, limit=5)

    return g


# --- deterministic composition ------------------------------------------------
#
# The floor. Every one of these is a pure function of a `Grounding`, cites only
# keys that are in it by construction, and cannot overclaim because it has no
# vocabulary for it.


def _cite(key: str) -> str:
    return f"[[{key}]]"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def compose_infer_skills(g: Grounding) -> str:
    a = g.adjudication
    if not a.credited:
        return _nothing_yet(g)

    direct, inferred = a.direct, a.inferred
    out = [
        f"You are credited with {_plural(len(a.credited), 'skill')} — "
        f"{len(direct)} stated in something you gave us, {len(inferred)} that "
        f"no source of yours ever named."
    ]

    if inferred:
        out.append("\n**Worked out rather than stated**\n")
        for c in inferred[:5]:
            proofs = g.proofs_by_skill.get(c.skill_key) or []
            because = ""
            if proofs:
                because = f" — because {_cite(proofs[0].evidence_key)} “{_clip(proofs[0].claim, 90)}”"
            out.append(f"- {_cite(c.skill_key)} **{c.label}** · {c.basis}{because}")

    if direct:
        out.append("\n**Stated outright**\n")
        for c in direct[:5]:
            out.append(f"- {_cite(c.skill_key)} **{c.label}** · mastery {c.mastery:.2f}")

    if a.refused:
        out.append("\n**Not credited**\n")
        for r in a.refused[:3]:
            out.append(f"- {_cite(r.skill_key)} **{r.label}** — {r.reason}")

    if a.unproven:
        names = ", ".join(c.label for c in a.unproven[:4])
        out.append(
            f"\n{_plural(len(a.unproven), 'of these rests')} on your word alone "
            f"({names}). Recorded, not proof."
        )
    return "\n".join(out)


def compose_evidence_for(g: Grounding) -> str:
    if not g.subject_key:
        return (
            "I couldn't tell which skill you meant. Name it and I'll check it "
            "against your graph — or ask what you're credited with overall."
        )
    label = g.subject_label
    citable = [p for p in g.proofs if p.is_citable]
    refusal = g.adjudication.refusal_for(g.subject_key)
    credit = g.adjudication.find(g.subject_key)

    if not g.proofs:
        line = f"**No.** Nothing in your profile supports {label}."
        if refusal:
            line += f" {refusal.reason}"
        else:
            line += (
                " Not a judgement about you — it means nothing you've connected "
                "has said so yet."
            )
        return line

    head = (
        f"**Yes** — {_plural(len(citable), 'piece')} of checkable evidence"
        if citable
        else f"**Only on your own word.** {_plural(len(g.proofs), 'claim')}, "
             f"none of it checkable by anyone else"
    )
    out = [f"{head} for {label}."]
    if credit:
        out.append(f"It sits at mastery {credit.mastery:.2f}, {credit.basis}.")
    elif refusal:
        out.append(refusal.reason)

    out.append("")
    for p in g.proofs[:PROOF_LIMIT]:
        where = f" — {p.artifact_title}" if p.artifact_title else ""
        out.append(
            f"- {_cite(p.evidence_key)} “{_clip(p.claim, 120)}”{where} · {p.why_strong}"
        )
    if len(g.proofs) > PROOF_LIMIT:
        out.append(f"- …and {len(g.proofs) - PROOF_LIMIT} more.")
    return "\n".join(out)


def compose_rank_evidence(g: Grounding) -> str:
    if not g.subject_key or not g.proofs:
        return compose_evidence_for(g)

    out = [
        f"Your evidence for **{g.subject_label}**, strongest first. Ranked on "
        f"who could check it, how deeply you did it, and how directly it points "
        f"at the skill."
    ]
    out.append("")
    for i, p in enumerate(g.proofs[:PROOF_LIMIT], start=1):
        where = f" — {p.artifact_title}" if p.artifact_title else ""
        out.append(
            f"{i}. {_cite(p.evidence_key)} “{_clip(p.claim, 130)}”{where}\n"
            f"   {p.why_strong} · score {p.score:.2f}"
        )
    weakest = g.proofs[-1]
    if len(g.proofs) > 1:
        out.append(
            f"\nThe weakest is {_cite(weakest.evidence_key)} at {weakest.score:.2f} "
            f"— {weakest.why_strong}."
        )
    return "\n".join(out)


def compose_identity(g: Grounding) -> str:
    shape = g.shape
    if shape is None or not shape.clusters:
        return _nothing_yet(g)

    out = [shape.headline(), ""]
    for c in shape.spine[:4]:
        names = ", ".join(s.label for s in c.top)
        out.append(
            f"- {_cite('cluster:' + c.cluster)} **{c.label}** — {c.weight:.0%} of "
            f"what you're credited with. {names}."
        )
    out.append("")
    out.append(
        f"Breadth {shape.breadth:.2f} across {_plural(len(shape.clusters), 'cluster')}; "
        f"{shape.depth_ratio:.0%} of what you've been credited for is building or "
        f"designing rather than using."
    )
    if g.adjudication.refused:
        out.append(
            f"\n{_plural(len(g.adjudication.refused), 'skill')} the graph reached "
            f"and refused to credit — they'd have widened this picture, and none "
            f"of them earned it."
        )
    return "\n".join(out)


def compose_graph(g: Grounding) -> str:
    """The prose beside the picture. Still cites — the tree is the *other* half
    of the answer, not a substitute for one, and a reader who cannot see it
    (or is reading this back in a thread on a narrow screen) still gets keys."""
    if g.subject_key and g.proofs:
        chain = ""
        if g.paths and g.paths[0]["hops"]:
            chain = " The chain is " + " → ".join(g.paths[0]["path"]) + "."
        checkable = len([p for p in g.proofs if p.is_citable])
        strongest = g.proofs[0]
        return (
            f"{_cite(g.subject_key)} **{g.subject_label}** is at the root, and "
            f"everything under it is what proves it: "
            f"{_plural(len(g.proofs), 'piece')} of evidence, {checkable} of it "
            f"checkable by someone else.{chain} The strongest branch is "
            f"{_cite(strongest.evidence_key)} “{_clip(strongest.claim, 90)}”. "
            f"Solid lines descend into what proves something; dotted lines are "
            f"siblings at the same level. Click any node to open its source."
        )

    if g.adjudication.credited:
        top = g.adjudication.credited[:3]
        names = ", ".join(f"{_cite(c.skill_key)} {c.label}" for c in top)
        return (
            f"Your profile as a tree — skills on the first level, the evidence "
            f"that proves each one beneath it. The heaviest branches are {names}. "
            f"Solid lines descend; dotted lines are siblings at the same level. "
            f"Click through to the source."
        )

    return (
        "There is nothing to draw yet. Once a source has been read, this becomes "
        "your skills on the first level and the evidence proving each one beneath."
    )


def compose_time_travel(g: Grounding) -> str:
    d = g.diff
    if d is None:
        return (
            "Tell me a date and I'll rebuild your profile as it stood then — "
            "\"what did I look like in March?\", or a plain 2026-03-01."
        )
    then = d.then
    label = then.label or str(then.at.date())
    if then.is_empty:
        return (
            f"As of **{label}** there was nothing here yet. "
            f"Everything in your profile arrived after that: "
            f"{_plural(d.now.evidence_total, 'piece')} of evidence and "
            f"{_plural(len(d.now.skills), 'skill')}."
        )

    out = [
        f"As of **{label}** you had {_plural(then.evidence_total, 'piece')} of "
        f"evidence, {then.citable_count} of it checkable, and "
        f"{_plural(len(then.skills), 'credited skill')} "
        f"({len(then.inferred)} inferred).",
        "",
        d.headline(),
    ]
    if d.gained:
        out.append("")
        out.append("**Credited since**")
        for m in d.gained[:6]:
            out.append(f"- {_cite(m.skill_key)} {m.label}")
    if d.lost:
        out.append("")
        out.append("**No longer credited**")
        for m in d.lost[:4]:
            out.append(f"- {_cite(m.skill_key)} {m.label} — the evidence behind it was retired.")
    return "\n".join(out)


def compose_general(g: Grounding) -> str:
    if g.subject_key and g.proofs:
        return compose_evidence_for(g)
    if g.adjudication.credited:
        return compose_infer_skills(g)
    return _nothing_yet(g)


def _nothing_yet(g: Grounding) -> str:
    if g.evidence_rows:
        return (
            f"There are {_plural(len(g.evidence_rows), 'claim')} in your profile, "
            f"but nothing the graph is prepared to credit as a skill yet — the "
            f"chains are either too weak or rest on your word alone. Connecting "
            f"a source someone else can check is what changes that."
        )
    # The deterministic floor has to handle the attached-document case too, or
    # the one path that cannot overclaim becomes the one path that ignores what
    # the person just handed over.
    if g.attachments:
        names = ", ".join(a.filename for a in g.attachments[:3])
        return (
            f"I can read {names}, but nothing has been read into your profile yet "
            f"— so there is nothing of yours to weigh it against. A document you "
            f"hand me here is context for this conversation; it is not evidence "
            f"about you, and it is not credited. Connect a source, or upload it "
            f"under **Sources** where it gets read properly and tiered, and this "
            f"question becomes answerable."
        )
    return (
        "Nothing has been read into your profile yet, so there is nothing to "
        "infer from. Connect a source and this fills in."
    )


COMPOSERS = {
    Intent.INFER_SKILLS: compose_infer_skills,
    Intent.EVIDENCE_FOR: compose_evidence_for,
    Intent.RANK_EVIDENCE: compose_rank_evidence,
    Intent.IDENTITY: compose_identity,
    Intent.GRAPH: compose_graph,
    Intent.TIME_TRAVEL: compose_time_travel,
    Intent.GENERAL: compose_general,
}


def compose(g: Grounding) -> str:
    return COMPOSERS.get(g.intent, compose_general)(g)


# --- the tree -----------------------------------------------------------------


def build_tree(g: Grounding, *, display_name: str = "You") -> dict:
    """The derivation for this answer, binarised. Always produced."""
    intent = g.intent

    if intent is Intent.TIME_TRAVEL and g.diff:
        return tree.binarise(tree.for_snapshot(g.diff, label=g.diff.then.label))

    if intent is Intent.IDENTITY and g.shape and g.shape.clusters:
        return tree.binarise(tree.for_shape(g.shape, title=display_name))

    if g.subject_key and g.proofs:
        return tree.binarise(
            tree.for_skill(
                g.subject_label or g.subject_key,
                g.subject_key,
                g.proofs,
                refusal=g.adjudication.refusal_for(g.subject_key),
            )
        )

    if g.adjudication.credited:
        return tree.binarise(
            tree.for_credits(
                g.adjudication.credited[:PROFILE_SKILL_LIMIT],
                g.proofs_by_skill,
                refused=g.adjudication.refused,
                title=display_name,
            )
        )

    if g.subject_key:
        refusal = g.adjudication.refusal_for(g.subject_key)
        return tree.binarise(
            tree.for_skill(g.subject_label or g.subject_key, g.subject_key, [],
                           refusal=refusal)
        )

    return tree.empty("nothing to draw yet")


# --- the answer ---------------------------------------------------------------


@dataclass
class Answer:
    question: str
    text: str
    intent: Intent
    tree: dict = field(default_factory=dict)
    verdict: str = "answered"
    quality: quality.QualityReport = field(default_factory=quality.QualityReport)
    grounding: dict = field(default_factory=dict)
    trace: dict = field(default_factory=dict)
    usage: agents.Usage = field(default_factory=agents.Usage)
    model_used: bool = False
    #: The pipeline that produced this. Always `SKILL` from this module — it is
    #: carried on the Answer rather than assumed by the caller so that when the
    #: other modes land, one shape comes back from all of them.
    mode: Mode = Mode.SKILL
    routing: Routing | None = None
    #: Structured output for modes that have one. Skill Inference answers are
    #: prose plus a tree and leave this empty; Market and Gap produce a table of
    #: findings that would be unreadable as a paragraph — trend, weight, demand,
    #: whether you hold it, which sources said so. Sent alongside the prose
    #: rather than instead of it, because the prose is what survives being
    #: copied into an email.
    board: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "text": self.text,
            "intent": self.intent.value,
            "intent_label": self.intent.label,
            "tree": self.tree,
            "verdict": self.verdict,
            "quality": self.quality.to_dict(),
            "grounding": self.grounding,
            "model_used": self.model_used,
            "mode": self.mode.value,
            "mode_label": self.mode.spec.label,
            "routing": self.routing.to_trace() if self.routing else None,
            "board": self.board,
        }


def _write(g: Grounding, *, corrections: str = "") -> tuple[str, list[str], agents.Usage]:
    """One model pass over the facts. Raises nothing the caller must handle."""
    facts = g.as_prompt()
    user = f"QUESTION:\n{g.question}\n\nFACTS:\n{facts}\n"
    if corrections:
        user += (
            "\nYOUR PREVIOUS ANSWER WAS REJECTED. Fix exactly these and keep "
            f"everything else:\n{corrections}\n"
        )
    completion = agents.complete_json(agents.Stage.INFER, "infer", user, _SCHEMA)
    data = completion.data or {}
    return (
        (data.get("answer") or "").strip(),
        [k for k in (data.get("credited_skills") or []) if isinstance(k, str)],
        completion.usage,
    )


def respond(
    tenant_id: str,
    question: str,
    *,
    routing: Routing,
    history: list[dict] | None = None,
    display_name: str = "You",
    bundle: dict | None = None,
    now: datetime | None = None,
    on_stage=None,
    attachments: list[attach_mod.Attachment] | None = None,
) -> Answer:
    """The one dispatch point. Every mode returns the same `Answer` shape.

    Here rather than in the route so the HTTP layer never learns which pipeline
    is which — it captures a request, starts a thread, and streams whatever
    comes back. Adding a mode is a branch in this function and a flag in
    `modes.SPECS`, and nothing in `app/` changes.
    """
    if routing.mode is Mode.MARKET:
        return _market_answer(
            tenant_id, question, routing=routing, history=history,
            bundle=bundle, now=now, on_stage=on_stage, attachments=attachments,
        )
    if routing.mode is Mode.GAP:
        return _gap_answer(
            tenant_id, question, routing=routing, history=history,
            bundle=bundle, now=now, on_stage=on_stage, attachments=attachments,
        )
    return ask(
        tenant_id, question, history=history, display_name=display_name,
        bundle=bundle, now=now, on_stage=on_stage, attachments=attachments,
        routing=routing,
    )


def ask(
    tenant_id: str,
    question: str,
    *,
    history: list[dict] | None = None,
    display_name: str = "You",
    bundle: dict | None = None,
    now: datetime | None = None,
    on_stage=None,
    attachments: list[attach_mod.Attachment] | None = None,
    routing: Routing | None = None,
) -> Answer:
    """Skill Inference. Never raises for a model problem; degrades instead."""
    started = time.monotonic()
    attachments = list(attachments or [])

    def stage(name: str, detail: dict | None = None) -> None:
        if on_stage is None:
            return
        try:
            on_stage(name, detail or {})
        except Exception:  # noqa: BLE001 - progress reporting cannot fail an answer
            pass

    if attachments:
        stage("reading", {"files": [a.filename for a in attachments]})

    retrieval = retrieve(tenant_id, question, history=history, now=now, on_stage=on_stage)

    stage("grounding", {"intent": retrieval.rewrite.intent.value})
    g = ground(tenant_id, retrieval, bundle=bundle, now=now, attachments=attachments)
    stage("grounded", g.summary())

    usage = retrieval.usage
    text = ""
    claimed: list[str] = []
    model_used = False
    attempts: list[dict] = []

    # `has_context` rather than `is_available` alone. An empty profile with
    # nothing attached has exactly one correct answer — "nothing has been read in
    # yet" — and `compose` already writes it. Calling a reasoning model to
    # rephrase a fixed sentence costs the person ten seconds and is the single
    # situation in which the model has no facts and is asked to produce prose
    # about somebody, which is the shape invention comes in.
    if agents.is_available() and g.has_context:
        stage("writing", {})
        try:
            text, claimed, u = _write(g)
            usage = usage + u
            model_used = True
        except (agents.ModelUnavailable, agents.ModelRefused, agents.ModelError) as exc:
            logger.warning("inference fell back to composition: %s", exc)
            stage("degraded", {"reason": str(exc)[:200]})

    report = quality.QualityReport(verdict="answered" if not g.is_empty else "insufficient")

    if model_used and text:
        # Past the budget, the critic is dropped and the deterministic gates
        # run alone. Decided here rather than inside `quality` so the whole
        # pipeline's elapsed time is what is measured, not one stage's.
        spent = time.monotonic() - started
        over_budget = spent > BUDGET_SECONDS
        if over_budget:
            logger.warning(
                "skipping the critic: %.0fs spent, budget is %.0fs",
                spent, BUDGET_SECONDS,
            )
        stage("checking", {"critic": not over_budget, "spent_s": round(spent)})
        report = quality.review(
            question,
            text,
            g.as_prompt(),
            allowed_keys=g.allowed_keys(),
            refused_keys=g.refused_keys(),
            claimed_skills=claimed,
            citable_keys=g.citable_keys(),
            had_grounding=not g.is_empty,
            use_critic=not over_budget,
        )
        usage = usage + report.usage
        attempts.append({"pass": 1, "ok": report.ok, "issues": [i.to_dict() for i in report.issues]})

        if not report.ok:
            stage("repairing", {"issues": [i.code for i in report.blocking]})
            try:
                repaired, claimed, u = _write(g, corrections=report.instructions())
                usage = usage + u
                if repaired:
                    text = repaired
                    report = quality.review(
                        question,
                        text,
                        g.as_prompt(),
                        allowed_keys=g.allowed_keys(),
                        refused_keys=g.refused_keys(),
                        claimed_skills=claimed,
                        citable_keys=g.citable_keys(),
                        had_grounding=not g.is_empty,
                    )
                    usage = usage + report.usage
                    attempts.append(
                        {"pass": 2, "ok": report.ok,
                         "issues": [i.to_dict() for i in report.issues]}
                    )
            except (agents.ModelUnavailable, agents.ModelRefused, agents.ModelError) as exc:
                logger.warning("repair pass failed: %s", exc)

        if not report.ok:
            # Two attempts, still unsupported. The prose goes in the bin. This is
            # the branch the whole module is arranged around, and it is silent to
            # the user by design — they get a correct answer, and the trace
            # records that the model's did not survive.
            logger.warning(
                "discarding model answer after %d attempts: %s",
                len(attempts), [i.code for i in report.blocking],
            )
            stage("discarded", {"issues": [i.code for i in report.blocking]})
            text = compose(g)
            model_used = False
            report.verdict = "answered" if not g.is_empty else "insufficient"

    if not text:
        text = compose(g)

    verdict = report.verdict
    if g.is_empty:
        verdict = "insufficient"
    elif g.subject_key and g.adjudication.refusal_for(g.subject_key):
        verdict = "refused"

    # The router's note, when it has one, is prepended AFTER every gate has run.
    # It is our sentence, not the model's — it states which pipeline answered and
    # which one the question looked like — so putting it through a check designed
    # to catch a model overclaiming about a person would be checking the wrong
    # thing, and its markdown emphasis would read to the citation gate as prose
    # with no citations.
    if routing is not None and routing.note:
        text = f"{routing.note}\n\n{text}"

    stage("done", {"verdict": verdict})

    return Answer(
        question=question,
        text=text,
        intent=g.intent,
        tree=build_tree(g, display_name=display_name),
        verdict=verdict,
        quality=report,
        grounding=g.summary(),
        mode=Mode.SKILL,
        routing=routing,
        trace={
            "retrieval": retrieval.trace,
            "grounding": g.summary(),
            "quality": report.to_dict(),
            "attempts": attempts,
            "model_used": model_used,
            "routing": routing.to_trace() if routing else None,
            "attachments": [
                {"filename": a.filename, "kind": a.kind, "chars": a.chars}
                for a in attachments
            ],
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_read_tokens": usage.cache_read_tokens,
            },
            "ms": int((time.monotonic() - started) * 1000),
        },
        usage=usage,
        model_used=model_used,
    )


def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# --- the market-facing modes --------------------------------------------------
#
# Both are thin. The pipelines live in `market.py` and `gap.py`; these adapt
# their reports into the one `Answer` shape the route and the browser know, and
# apply the same two rules every mode obeys: the prose is checked before it is
# shown, and the router's note is prepended after the checks rather than before.


def _attachment_context(attachments: list[attach_mod.Attachment] | None) -> str:
    """A pasted job description, folded into the question.

    The strongest possible input to both of these modes and it arrives as a
    file, not as a sentence. Appended to the question rather than handled
    separately so the search queries, the extraction and the ranking all see it
    without three separate code paths.
    """
    docs = [a for a in (attachments or []) if a.kind == "job_description"]
    if not docs:
        return ""
    return "\n\nThe posting they are aiming at:\n" + "\n".join(
        a.body[:3_000] for a in docs[:2]
    )


def _finish(
    *,
    question: str,
    text: str,
    routing: Routing,
    mode: Mode,
    tree_payload: dict,
    allowed_keys: set[str],
    trace: dict,
    usage: agents.Usage,
    model_used: bool,
    verdict: str,
    grounding: dict,
    board: dict,
) -> Answer:
    """Shared tail: gate the prose, then prepend the router's note.

    The citation gate runs here too. It is the same rule as Skill Inference —
    an answer may only cite what it was given — with a wider set of legal keys,
    because these modes have two namespaces: `[[skill:x]]` from the graph and
    `[[source:3]]` from the web. What it protects against is the specific
    failure of this mode, which is a market claim attributed to a source that
    never said it.
    """
    issues = quality.check_structure(
        text,
        allowed_keys=allowed_keys,
        refused_keys=set(),
        # Nothing here credits a skill — that is Skill Inference's job and these
        # modes have no vocabulary for it — so there is nothing to reinstate.
        claimed_skills=[],
        # Deliberately empty. A web page is never checkable evidence about a
        # person, so proof-language over one is always an overclaim.
        citable_keys=set(),
    )
    report = quality.QualityReport(
        verdict=verdict, issues=issues, citations=quality.citations_in(text)
    )
    if routing.note:
        text = f"{routing.note}\n\n{text}"

    return Answer(
        question=question,
        text=text,
        intent=Intent.GENERAL,
        tree=tree_payload,
        verdict=verdict,
        quality=report,
        grounding=grounding,
        mode=mode,
        routing=routing,
        usage=usage,
        model_used=model_used,
        board=board,
        # The board goes into the trace as well as onto the Answer, and that is
        # not redundancy. The Answer is what the browser gets live; the trace is
        # what is persisted on the message, and it is what a reopened thread
        # rebuilds the board from months later. One shape, both paths.
        trace={**trace, "board": board, "routing": routing.to_trace(),
               "quality": report.to_dict()},
    )


def _market_answer(
    tenant_id: str,
    question: str,
    *,
    routing: Routing,
    history: list[dict] | None,
    bundle: dict | None,
    now: datetime | None,
    on_stage,
    attachments: list[attach_mod.Attachment] | None,
) -> Answer:
    from packages.inference import market as market_mod

    report = market_mod.run(
        tenant_id,
        question + _attachment_context(attachments),
        history=history, bundle=bundle, now=now, on_stage=on_stage,
    )
    text = market_mod.compose(report)
    return _finish(
        question=question,
        text=text,
        routing=routing,
        mode=Mode.MARKET,
        tree_payload=market_mod.build_tree(report),
        allowed_keys=report.allowed_keys(),
        board={"kind": "market", **report.to_dict()},
        trace={"market": report.to_dict()},
        usage=report.usage,
        model_used=report.model_used,
        verdict="answered" if not report.is_empty else "insufficient",
        grounding={
            "field": report.field.label(),
            "signals": len(report.signals),
            "sources": len(report.sources),
            "held": len(report.held),
            "gaps": len(report.gaps),
        },
    )


def _gap_answer(
    tenant_id: str,
    question: str,
    *,
    routing: Routing,
    history: list[dict] | None,
    bundle: dict | None,
    now: datetime | None,
    on_stage,
    attachments: list[attach_mod.Attachment] | None,
) -> Answer:
    from packages.inference import gap as gap_mod

    report = gap_mod.run(
        tenant_id,
        question + _attachment_context(attachments),
        history=history, bundle=bundle, now=now, on_stage=on_stage,
    )
    text = gap_mod.compose(report)
    return _finish(
        question=question,
        text=text,
        routing=routing,
        mode=Mode.GAP,
        tree_payload=gap_mod.build_tree(report),
        allowed_keys=report.allowed_keys(),
        board={"kind": "gap", **report.to_dict()},
        trace={"gap": report.to_dict()},
        usage=report.usage,
        model_used=report.model_used,
        verdict="answered" if not report.is_empty else "insufficient",
        grounding={
            "field": report.field.label(),
            "gaps": len(report.gaps),
            "actionable": len(report.actionable),
            "unprovable": len(report.unprovable),
            "sources": len(report.market.sources),
        },
    )
