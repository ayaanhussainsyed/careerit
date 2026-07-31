"""Which machine answers this question.

The tab began as one pipeline because it had one job: read this person's graph
and say what it will stand behind. That pipeline is still the centre of the
product, and it is the wrong instrument for three of the four questions people
ask once they trust it —

    "what does the market actually want right now?"      a different corpus
    "what is between me and that job?"                   a different traversal
    "turn this into a résumé"                            a different output

— and the way that failure presents is not an error. It is a fluent, confident,
graph-shaped answer to a question the graph cannot see. `packages.inference.
intent` exists because seven questions wanted seven traversals; this module
exists for the same reason one level up. Intent picks the traversal *within*
Skill Inference. Mode picks which pipeline runs at all.

**Deterministic first, model second, in that order.** Same doctrine as `intent`,
and for the same reason: "generate a résumé for this role" is not a borderline
case, and a rule that fires on it costs nothing, cannot drift between releases
and cannot be talked out of it. The model is consulted only where the rules
abstained — and, today, only when consulting it could change the outcome, which
is a deliberate economy explained at `_should_ask_model`.

**A mode that is not built is not routed to.** `AVAILABLE` is the whole of that
enforcement. Routing to an unimplemented pipeline would either crash or, worse,
silently answer a market question out of the graph — so an unavailable mode is
detected, reported, and then not used. The person is told what their question
looked like and which pipeline actually ran, which is a true statement about a
half-built product and strictly better than a dead end.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum

from packages.agents import client as agents
from packages.inference.intent import Intent, classify

logger = logging.getLogger(__name__)


class Mode(str, Enum):
    """The pipelines. `AUTO` is not one — it is the absence of a choice."""

    #: Decide per question. The default, because a person who has just arrived
    #: does not yet know that these are different machines.
    AUTO = "auto"
    #: The original: this person's own graph, questioned, with every claim
    #: carrying the evidence key it came from.
    SKILL = "skill"
    #: The live market: what is being asked for, what it pays, what is rising.
    #: Reads the web, not the graph.
    MARKET = "market"
    #: Evidence against a target. Ranks what is missing, and says plainly when
    #: something cannot be proven rather than inventing a project for it.
    GAP = "gap"
    #: A document, compiled from the graph, in which no figure exists that the
    #: database did not supply.
    RESUME = "resume"

    @property
    def spec(self) -> "ModeSpec":
        return SPECS[self]


@dataclass(frozen=True)
class ModeSpec:
    """Everything the UI and the router need to know about one mode."""

    mode: Mode
    label: str
    #: Two or three words under the label in the picker.
    tagline: str
    #: One sentence, shown when the mode is selected. Says what corpus it reads,
    #: because that is the difference that matters and the one a person cannot
    #: guess from a name.
    blurb: str
    #: Composer placeholder. Mode-specific because the *kind* of thing you type
    #: changes completely between them.
    placeholder: str
    #: False means: detect it, report it, do not run it.
    available: bool = False

    @property
    def value(self) -> str:
        return self.mode.value


SPECS: dict[Mode, ModeSpec] = {
    Mode.AUTO: ModeSpec(
        mode=Mode.AUTO,
        label="Auto",
        tagline="picks for you",
        blurb="Reads what you asked and routes it to whichever mode answers it. "
              "It will tell you which one it picked and why.",
        placeholder="Ask anything about your skills, the market, or a role…",
        available=True,
    ),
    Mode.SKILL: ModeSpec(
        mode=Mode.SKILL,
        label="Skill Inference",
        tagline="your graph, questioned",
        blurb="Reads only your own graph. Every claim carries the evidence key it "
              "came from, and anything sitting too many inferences from something "
              "real is refused rather than credited.",
        placeholder="Ask what you can prove…  (⏎ to send, ⇧⏎ for a new line)",
        available=True,
    ),
    Mode.MARKET: ModeSpec(
        mode=Mode.MARKET,
        label="Market Intelligence",
        tagline="what the market wants",
        blurb="Reads live postings and public sources rather than your graph. "
              "Separates must-haves from nice-to-haves, tracks pay and volume by "
              "skill and geography, and reports what is rising — not just what is "
              "common.",
        placeholder="Paste a job description, or ask what your field is paying for…",
        available=True,
    ),
    Mode.GAP: ModeSpec(
        mode=Mode.GAP,
        label="Gap Analysis",
        tagline="you against a target",
        blurb="Ranks the exact distance between your evidence and a target role. "
              "Never tells you to learn something your evidence already implies, "
              "and says plainly when a gap cannot be proven instead of inventing a "
              "project for it.",
        placeholder="Name a target role, or paste the job you're aiming at…",
        available=True,
    ),
    Mode.RESUME: ModeSpec(
        mode=Mode.RESUME,
        label="Résumé",
        tagline="compiled, not written",
        blurb="Compiles a document from your graph for one target. Every figure is "
              "substituted from the database, so no metric can be invented, and a "
              "bullet naming anything absent from the graph is rejected rather than "
              "softened.",
        placeholder="Name the role to compile against…",
    ),
}

#: The modes that will actually RUN. Everything else is detected and reported.
#: Flipping `available` in the spec above is the whole of shipping one, provided
#: a pipeline exists to dispatch to.
#:
#: `AUTO` is excluded, and not as tidiness. It is marked available because the
#: picker offers it, but it is the *absence* of a choice rather than a pipeline —
#: nothing can be routed to it. Leaving it in made `_should_ask_model` see a
#: second available mode and call the router on every question that reached the
#: default, which in the offline test suite is a network call the suite exists to
#: forbid, and in production would have been a few seconds and a request spent to
#: choose between one option.
AVAILABLE: frozenset[Mode] = frozenset(
    m for m, s in SPECS.items() if s.available and m is not Mode.AUTO
)

#: Order shown in the picker. Auto first because it is the default; the rest in
#: the order a person meets them — what can I prove, what does the market want,
#: what is missing, now write it down.
ORDER: tuple[Mode, ...] = (Mode.AUTO, Mode.SKILL, Mode.MARKET, Mode.GAP, Mode.RESUME)


def parse(value: str | None) -> Mode:
    """A mode from an untrusted string. Anything unrecognised is `AUTO`.

    Untrusted because it arrives from a form field, and a bad value here should
    behave like no choice at all rather than raise on the request path.
    """
    try:
        return Mode((value or "").strip().lower())
    except ValueError:
        return Mode.AUTO


# --- the rules ----------------------------------------------------------------
#
# Ordered, first match wins, most specific first. The orderings that are not
# obvious are the ones with a comment; the rest are simply "this phrase means
# this mode and nothing else".

_RESUME = re.compile(
    r"\b(?:r[eé]sum[eé]s?|cvs?)\b"
    r"|\bcover letter\b"
    r"|\btailor(?:ed|ing)?\b.{0,30}\b(?:application|role|job|posting)\b"
    r"|\b(?:write|draft|make|generate|build|produce|export|compile)\b.{0,30}"
    r"\b(?:r[eé]sum[eé]|cv|cover letter|application)\b"
    r"|\b(?:docx|pdf)\b.{0,20}\b(?:r[eé]sum[eé]|cv)\b"
    # A bare export verb with a file format and no noun — "export it as a PDF".
    # Safe here in a way it would not be in a general assistant: résumé
    # generation is the only thing in this product that emits a file, so asking
    # for one is asking for that. Without this the sentence has no routable
    # signal at all and falls to `previous`, which is correct but only works
    # inside a thread that already ran the mode.
    r"|\b(?:export|download|save|give me)\b.{0,24}"
    r"\b(?:pdf|docx|doc|word|plain text|txt|file)\b",
    re.I,
)

# Above `_MARKET` deliberately. "What gaps do I have against the current market"
# names the market and is still a gap question — the market is the yardstick,
# not the subject, and a gap ranking is the answer that was actually wanted.
_GAP = re.compile(
    r"\bgaps?\b"
    r"|\bwhat(?:'s| is| am i)?\s+missing\b"
    r"|\bwhat (?:do|would) i need\b"
    r"|\bwhat should i learn\b"
    r"|\bam i (?:ready|qualified|good enough|there yet)\b"
    r"|\b(?:ready|qualified|good enough) (?:for|to)\b"
    r"|\bcompare (?:me|myself|my profile)\b"
    # "how does that compare to what the market pays" is a self-against-market
    # comparison and therefore a gap question, but it says "compare" without
    # saying "me" — the subject is a pronoun pointing back at the first half of
    # the sentence. Without this it fell through to the market rule and answered
    # only half of what was asked.
    r"|\bcompare[sd]?\b.{0,30}\b(?:market|role|job|posting|target|requirement)"
    r"|\bhow far (?:am i|off|from)\b"
    r"|\bbetween me and\b"
    r"|\bclose the gap\b"
    r"|\bwhat(?:'s| is) stopping me\b"
    r"|\bcould i (?:apply|get) (?:for|hired)\b",
    re.I,
)

_MARKET = re.compile(
    r"\b(?:job )?market\b"
    r"|\btrend(?:s|ing)?\b"
    r"|\bin demand\b|\bdemand for\b"
    r"|\bsalar(?:y|ies)\b|\bcompensation\b|\bpay(?:s|ing|scale)?\b"
    r"|\bhiring\b|\bwho(?:'s| is) looking\b"
    r"|\bjob (?:posting|ad|advert|description|board|listing)s?\b"
    r"|\bwhat(?:'s| is) (?:hot|new|rising|popular|worth)\b"
    r"|\bhighest[- ](?:pay|paid|paying|value|output)\b"
    r"|\bmost (?:valuable|sought|wanted|requested)\b"
    r"|\bright now in (?:the )?(?:industry|field|market)\b"
    r"|\bcompanies (?:are|that) (?:want|use|need|hiring)\b"
    # Bare trajectory words, and they have to be here rather than only in the
    # `what's ...` form above. "Which skills are rising in my field" is
    # unambiguously about the market and contains the words "which skills",
    # which `intent.classify` reads as a request for the person's own credited
    # list — so without a standalone `\brising\b` the market rule never fires
    # and a market question is answered out of the graph. Caught by
    # `test_the_rules_detect_the_right_mode`.
    r"|\b(?:rising|emerging|declining|obsolete|dying out|taking off)\b"
    r"|\bworth learning\b|\bsought[- ]after\b",
    re.I,
)

_RULES: tuple[tuple[Mode, re.Pattern[str]], ...] = (
    (Mode.RESUME, _RESUME),
    (Mode.GAP, _GAP),
    (Mode.MARKET, _MARKET),
)

_SCHEMA = {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": [m.value for m in ORDER if m is not Mode.AUTO]},
        "why": {
            "type": "string",
            "description": "One short clause naming what in the question decided it.",
        },
    },
}


@dataclass
class Routing:
    """What will run, what was asked for, and what the question looked like."""

    #: The pipeline that will actually run. Always in `AVAILABLE`.
    mode: Mode
    #: What the person selected. `AUTO` when they left it alone.
    requested: Mode
    #: What the question looks like, whether or not that mode is built. Equal to
    #: `mode` in the ordinary case; different exactly when something was detected
    #: that cannot run yet.
    detected: Mode
    #: 'explicit' | 'rules' | 'intent' | 'model' | 'default'
    basis: str
    #: Non-empty only when `detected` could not run. User-facing prose.
    note: str = ""

    @property
    def redirected(self) -> bool:
        return self.detected is not self.mode

    def to_trace(self) -> dict:
        return {
            "mode": self.mode.value,
            "requested": self.requested.value,
            "detected": self.detected.value,
            "basis": self.basis,
            "redirected": self.redirected,
        }


def _land(detected: Mode, requested: Mode, basis: str) -> Routing:
    """Resolve a detection into something that can actually run.

    Split out because every path below needs the same last step, and an
    unavailable mode escaping one of them is the bug this module exists to make
    impossible.
    """
    if detected in AVAILABLE:
        return Routing(mode=detected, requested=requested, detected=detected, basis=basis)

    spec = SPECS[detected]
    return Routing(
        mode=Mode.SKILL,
        requested=requested,
        detected=detected,
        basis=basis,
        note=(
            f"That reads as a **{spec.label}** question — {spec.tagline}. That mode "
            f"is not wired up yet, so this was answered from your graph instead: "
            f"everything below is about what you can already prove."
        ),
    )


#: Below this many words, an unrouted question is not ambiguous — it is terse.
#: "hi", "ok", "what now" carry no signal for a classifier to find, and the safe
#: default is already correct for them. Above it, a sentence the rules missed
#: really might be about the market ("anything worth picking up in rust") and is
#: worth the call.
MODEL_ROUTE_MIN_WORDS = 5


def _should_ask_model(requested: Mode, question: str = "") -> bool:
    """Whether a routing model call could change anything, and is worth it.

    Two conditions. There has to be somewhere else to route to — computed from
    `AVAILABLE` rather than hard-coded, so shipping a mode switches this on with
    no edit here. And the question has to be long enough to plausibly be
    ambiguous: a routing call costs 15-30 seconds on this deployment, and
    spending that to classify "ok" is the kind of latency that makes a product
    feel broken.
    """
    if not AVAILABLE - {Mode.SKILL}:
        return False
    return len((question or "").split()) >= MODEL_ROUTE_MIN_WORDS


def route(
    question: str,
    *,
    requested: Mode | str | None = None,
    attachment_hints: tuple[str, ...] = (),
    previous: Mode | str | None = None,
) -> Routing:
    """Decide which pipeline answers this.

    `attachment_hints` are document kinds the reader recognised — currently just
    `job_description`. A pasted JD is the strongest routing signal there is and
    it is not in the question text at all, which is why it is a separate argument
    rather than something the regexes could ever find.

    `previous` is the mode the last answer in this thread ran as, and it is what
    makes a conversation possible rather than a series of unrelated questions.
    A follow-up frequently carries no routing signal of its own — "and for the
    senior role?", "export it as a PDF", "why?" — because its subject is in the
    previous turn. Routing those to the default silently ends the conversation
    and starts a new one in a different machine, which is the single most
    disorienting thing a multi-mode chat can do.

    It is consulted **last**, and only where everything else abstained. A
    question that names its own mode always wins over continuity: somebody in a
    résumé thread who asks what they are credited with is asking a graph
    question, and stickiness must not be able to swallow it.
    """
    requested_mode = requested if isinstance(requested, Mode) else parse(requested)

    # An explicit choice is obeyed, including a choice to use the wrong tool.
    # The person can see the mode they picked; second-guessing it would make the
    # picker a suggestion, and a control that is sometimes ignored is worse than
    # no control.
    if requested_mode is not Mode.AUTO:
        return _land(requested_mode, requested_mode, "explicit")

    text = (question or "").strip()

    # A job description in the conversation means the question is about a target,
    # whatever the sentence around it says — "thoughts?" over a pasted JD is a
    # gap question. Checked before the rules for that reason.
    if "job_description" in attachment_hints:
        return _land(Mode.GAP, requested_mode, "rules")

    for mode, pattern in _RULES:
        if pattern.search(text):
            return _land(mode, requested_mode, "rules")

    # The existing intent classifier IS the skill-mode detector: every pattern in
    # it describes a question about this person's own graph. Reusing it means the
    # two cannot disagree about what a graph question is.
    if classify(text) is not Intent.GENERAL:
        return _land(Mode.SKILL, requested_mode, "intent")

    # Continuity BEFORE the model, and the order is the point. A follow-up with
    # no signal of its own — "why?", "and the pay?", "export it as a PDF" — has
    # its subject in the previous turn, which the router cannot see. Asking a
    # model to classify those in isolation is asking it to guess, and a guess
    # that lands on a different mode silently ends the conversation and starts a
    # new one somewhere else. The thread already knows the answer.
    #
    # It is also the cheaper branch, which is a happy coincidence rather than
    # the reason: a routing model call is 15-30 seconds on this deployment.
    prior = previous if isinstance(previous, Mode) else parse(previous)
    if prior is not Mode.AUTO and prior in AVAILABLE:
        return _land(prior, requested_mode, "continuity")

    if _should_ask_model(requested_mode, text) and agents.is_available():
        guess = _ask_model(text)
        if guess is not None:
            return _land(guess, requested_mode, "model")

    return _land(Mode.SKILL, requested_mode, "default")


def _ask_model(question: str) -> Mode | None:
    """The router of last resort. Never raises; abstains instead.

    A failure here must not take an answer down — the caller has a default that
    is correct for the majority of questions, and losing the router narrows
    routing rather than breaking it. Same contract as `rewrite`.
    """
    try:
        completion = agents.complete_json(
            agents.Stage.ROUTE,
            "route",
            f"Question:\n{question}\n",
            _SCHEMA,
        )
    except (agents.ModelUnavailable, agents.ModelRefused, agents.ModelError) as exc:
        logger.warning("mode router fell back to rules: %s", exc)
        return None

    value = ((completion.data or {}).get("mode") or "").strip().lower()
    try:
        mode = Mode(value)
    except ValueError:
        return None
    return None if mode is Mode.AUTO else mode


def picker() -> list[dict]:
    """The modes, shaped for the template. Order is `ORDER`."""
    return [
        {
            "value": m.value,
            "label": SPECS[m].label,
            "tagline": SPECS[m].tagline,
            "blurb": SPECS[m].blurb,
            "placeholder": SPECS[m].placeholder,
            "available": SPECS[m].available,
        }
        for m in ORDER
    ]
