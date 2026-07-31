"""The model client — every reasoning call in the system goes through here.

Provider-agnostic by construction: everything here speaks the OpenAI
chat-completions wire format, and the base URL and key are settings. Kimi K2.6
on Azure AI Foundry is the current deployment; OpenAI works unchanged by
pointing `LLM_BASE_URL` back at it.

Raw HTTP rather than the SDK, matching `packages/graph/embeddings.py`, and that
choice pays for itself here — swapping providers is two environment variables
rather than a second client library. What it buys over calling the API directly:

  frozen prefixes   System prompts are files on disk with a content hash. No
                    timestamps, no user ids, no conditional sections — so a
                    prompt change is a reviewable diff, and a regression is
                    bisectable to one.

  strict schemas    `_strict()` rewrites a readable JSON Schema into the subset
                    OpenAI's strict mode accepts. Without it, every schema in
                    this codebase would have to be written twice: once for the
                    API and once for validation.

  stage policy      Model and effort declared per stage in one table, so "what
                    does triage cost" has one answer.

  typed retries     429 and 5xx back off. 400 does not: a malformed request
                    retried is a malformed request twice.

Validation is deliberately NOT trusted to the API. A response that satisfies the
strict schema is still checked against the real contract in
`packages/contracts/` at the write path, because the two constrain different
things — shape here, meaning there.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# The provider is a setting, not a constant. Everything below speaks the
# OpenAI chat-completions wire format, which Azure AI Foundry's `/openai/v1`
# routes also speak — so switching between them is a base URL and a key, and
# nothing in this file needs to know which one it is talking to.
#
# Read through a function rather than bound at import: a module-level
# `os.environ` read is fixed at first import, which makes the setting
# untestable and silently ignores a `.env` loaded afterwards.
DEFAULT_BASE_URL = "https://kimiapi-resource.services.ai.azure.com/openai/v1"

PROMPTS = Path(__file__).resolve().parent / "prompts"


def base_url() -> str:
    return os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")


def api_url() -> str:
    return f"{base_url()}/chat/completions"


MAX_RETRIES = 4
RETRY_STATUS = (429, 500, 502, 503, 529)

# The batch default. Raised from 180 with the move to a reasoning model: an
# extraction pass is allowed 20k completion tokens and spends most of them
# thinking, and a rewrite — the smallest stage there is — already measured at
# 28 seconds. 180 was sized for a model that answered immediately.
TIMEOUT_SECONDS = 300


class Stage(str, Enum):
    """Pipeline stages that call a model."""

    TRIAGE = "triage"
    EXTRACT = "extract"
    RELEVANCE = "relevance"
    # --- retrieval and inference (the Skill Inference tab) --------------------
    ROUTE = "route"          # question -> which pipeline answers it at all
    REWRITE = "rewrite"      # question -> queries, before anything touches the index
    RERANK = "rerank"        # candidates -> relevance, after both channels
    INFER = "infer"          # grounded facts -> the answer
    CRITIC = "critic"        # the answer -> is it actually supported
    # --- the market-facing modes ---------------------------------------------
    MARKET = "market"        # fetched pages -> what the field is asking for
    GAP = "gap"              # market + graph -> what is missing, ranked
    COMPARE = "compare"      # two professions -> what each is, side by side


@dataclass(frozen=True)
class StagePolicy:
    model: str
    max_tokens: int
    #: How long one request may take before it is abandoned. Per stage, because
    #: the stages are not alike: extraction runs in a background worker where a
    #: slow answer is better than none, while the Skill Inference tab has a
    #: person watching a cursor blink. A dropped connection leaves a socket that
    #: reads as open, so the timeout is the *only* thing that ends the wait —
    #: observed here as a 21-minute stall on a flaky link, which is fine for a
    #: batch job and unusable in a chat.
    #: Defaults to the module constant rather than repeating its value — the
    #: two drifted the moment `TIMEOUT_SECONDS` was raised, leaving batch
    #: stages on the old budget while claiming to use the new one.
    timeout_s: float = TIMEOUT_SECONDS
    #: Attempts before giving up. Batch stages retry hard because the run is
    #: long anyway and a lost artifact is a lost artifact. Interactive stages
    #: retry twice: a shorter timeout multiplied by four attempts is not a
    #: shorter wait, it is the same wait rearranged, and the caller already has
    #: a correct deterministic answer to fall back to.
    max_retries: int = MAX_RETRIES
    #: How hard the model should think, for models that price thinking
    #: separately. `None` leaves it to the provider's default.
    #:
    #: This is the single most effective latency control in the file and it was
    #: missing. Measured on `is that so?` — four words, a follow-up with a
    #: pronoun and nothing else — the rewrite stage spent **5,053 completion
    #: tokens and 55 seconds**, almost all of it reasoning, on a question whose
    #: answer is a two-line JSON object. Four such stages run in front of every
    #: answer, and the total was 116 seconds for a trivial turn.
    #:
    #: The split below is by the KIND of judgement, not by importance. A stage
    #: that maps a question onto a fixed menu, or scores twenty candidates on a
    #: stated rubric, is doing bounded work where more thinking buys nothing —
    #: the answer is in the input. A stage that writes prose about a person, or
    #: audits that prose against the facts, is doing open work where it does.
    effort: str | None = None


# One model, because there is one deployment. The earlier table split the
# stages between a cheap non-reasoning model and a reasoning one, on the
# argument that a bounded judgement over many items does not need thinking
# tokens. That argument still holds and should be restored the moment a second
# deployment exists — `MODEL_<STAGE>` overrides it per stage without a code
# change, which is what that hook is for.
#
# **Kimi is a reasoning model, and its budgets are set by that.** Measured
# here: a trivial rewrite — one short question, a one-line ontology — spent 794
# completion tokens, almost all of it in `reasoning_content`, and took 8.2
# seconds. The caps below are not conservatism; the previous REWRITE cap of
# 1024 would have been exhausted by reasoning on nearly every real request,
# returning truncated JSON that surfaces as a parse error rather than as
# "ran out of room". The timeouts are raised for the same reason: thinking
# takes wall-clock, and a budget tuned for a non-reasoning model turns every
# call into a timeout.
DEFAULT_MODEL = "Kimi-K2.6"

POLICY: dict[Stage, StagePolicy] = {
    # Bounded judgements over many items against a stated rubric. The answer is
    # in the input; thinking longer re-derives it.
    Stage.TRIAGE: StagePolicy(DEFAULT_MODEL, 12_288, effort="low"),
    Stage.RELEVANCE: StagePolicy(DEFAULT_MODEL, 8_192, effort="low"),
    # Open work: reading a document and deciding what it demonstrates.
    Stage.EXTRACT: StagePolicy(DEFAULT_MODEL, 20_480, effort="medium"),
    # Routing is a one-of-four choice over one sentence, and it sits in front of
    # every other stage — a slow router delays an answer that has not started
    # being computed yet. So it gets the tightest budget in the table and a
    # single retry: `packages.inference.modes` treats a router failure as an
    # abstention and falls through to its rules, which is a correct answer
    # arriving sooner rather than a better one arriving late.
    Stage.ROUTE: StagePolicy(DEFAULT_MODEL, 4_096, timeout_s=30, max_retries=1,
                             effort="low"),
    # 8192 because 4096 was measured at 74% used on an ordinary question —
    # 3032 output tokens, nearly all reasoning. A cap a question can reach is a
    # cap that truncates the JSON and surfaces as a parse error.
    #
    # `low` because this is a translation, not a decision: a question in, the
    # same question phrased the way evidence is written out, plus keys from a
    # menu it was handed. It was the worst offender in the file — 5,053 tokens
    # and 55 seconds on a four-word follow-up.
    Stage.REWRITE: StagePolicy(DEFAULT_MODEL, 8_192, timeout_s=60, max_retries=2,
                               effort="low"),
    # Reranking is the stage that actually ran out of room: at 8192 it returned
    # `finish_reason='length'` with empty content on every real request, which
    # silently disabled it in favour of the deterministic scorer. The variance
    # is the point — twenty uniform candidates cost 1431 tokens, twenty real
    # ones cost more than 8192 — so the cap is set for the bad case, because
    # the failure is not a worse ranking, it is no ranking at all.
    # Twenty candidates, one stated rubric, one number each. `low`.
    Stage.RERANK: StagePolicy(DEFAULT_MODEL, 24_576, timeout_s=150, max_retries=2,
                              effort="low"),
    # The one stage whose output is a claim about a person, and so the last one
    # anybody should tune for speed — which is why it is `medium` and not `low`.
    #
    # It is pinned at all rather than left to the provider because the default
    # was measured at 2,956 completion tokens for an eight-skill answer, and on
    # this deployment's bad days that is 265 seconds. The writing task here is
    # narrow by construction: the facts are supplied, the citable keys are
    # supplied, the voice is specified, and inventing anything is what the gates
    # exist to catch. Deep reasoning is not what makes this stage correct — the
    # fact block is.
    Stage.INFER: StagePolicy(DEFAULT_MODEL, 24_576, timeout_s=240, max_retries=2,
                             effort="medium"),
    # Auditing supplied prose against a supplied fact block. Everything it needs
    # is in front of it.
    Stage.CRITIC: StagePolicy(DEFAULT_MODEL, 16_384, timeout_s=180, max_retries=2,
                              effort="low"),
    # Reading eight fetched pages and pulling structured claims out of them.
    # The largest input in the table by some distance — 40k+ characters of
    # scraped article — but the task over it is extraction against a fixed
    # schema, which is bounded work however much text it is done over.
    Stage.MARKET: StagePolicy(DEFAULT_MODEL, 24_576, timeout_s=240, max_retries=2,
                              effort="low"),
    # Ranking gaps is the one genuinely open judgement in these two modes:
    # weighing demand against what 48 hours can actually prove, against what
    # prerequisites are already held. `medium`, for the same reason INFER is.
    Stage.GAP: StagePolicy(DEFAULT_MODEL, 24_576, timeout_s=240, max_retries=2,
                           effort="medium"),
    # Two professions read out of a dozen pages in one pass. The largest output
    # in the table — two full profiles plus a difference table — which is why
    # the cap is the highest here and the effort is not: extraction against a
    # fixed schema is bounded however much of it there is.
    Stage.COMPARE: StagePolicy(DEFAULT_MODEL, 32_768, timeout_s=300, max_retries=2,
                               effort="low"),
}

# Models that spend completion tokens thinking before they answer. They price
# thinking separately and reject `max_tokens`, so the request is shaped
# differently — and their caps have to cover the reasoning as well as the
# reply.
REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4", "kimi")


def is_reasoning(model: str) -> bool:
    return (model or "").strip().lower().startswith(REASONING_PREFIXES)

# Keywords OpenAI's strict mode rejects. They stay in the schema definitions
# because they document intent and because the write path enforces them; they
# are simply stripped on the way out.
_UNSUPPORTED = frozenset({
    "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum",
    "exclusiveMaximum", "minItems", "maxItems", "pattern", "format",
    "default", "examples", "$schema", "$id", "title",
})


class ModelUnavailable(RuntimeError):
    """No API key configured. Callers fall back to the deterministic path."""


class ModelRefused(RuntimeError):
    """The model declined. Distinct from an error: the request was understood."""


class ModelError(RuntimeError):
    """The API rejected the request or failed after retries."""


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
        )

    @classmethod
    def from_response(cls, body: dict) -> "Usage":
        u = body.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return cls(
            input_tokens=u.get("prompt_tokens", 0),
            output_tokens=u.get("completion_tokens", 0),
            cache_read_tokens=cached,
        )


@dataclass
class Completion:
    data: Any
    text: str
    usage: Usage
    model: str
    stage: Stage
    prompt_hash: str
    request_id: str | None
    latency_ms: int
    context_tokens: int


# --- frozen prompts -----------------------------------------------------------


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str
    sha: str

    @property
    def short_sha(self) -> str:
        return self.sha[:12]


_PROMPT_CACHE: dict[str, Prompt] = {}


def load_prompt(name: str) -> Prompt:
    """Read a versioned prompt file and hash it.

    The hash is recorded on every completion, so when an eval regresses it is
    bisectable to an exact prompt diff.
    """
    if name in _PROMPT_CACHE:
        return _PROMPT_CACHE[name]
    path = PROMPTS / f"{name}.md"
    if not path.exists():
        raise ModelError(
            f"No prompt named {name!r}. Expected {path}. Prompts are files on "
            "disk so a change to one is a reviewable diff."
        )
    text = path.read_text().strip()
    prompt = Prompt(name, text, hashlib.sha256(text.encode()).hexdigest())
    _PROMPT_CACHE[name] = prompt
    return prompt


# --- availability -------------------------------------------------------------


def api_key() -> str:
    key = _key()
    if not key:
        raise ModelUnavailable(
            "LLM_API_KEY is not set. Model-backed triage, extraction and "
            "inference are unavailable; the deterministic path runs instead."
        )
    return key


def _key() -> str:
    """`LLM_API_KEY`, or `OPENAI_API_KEY` for installs that predate the split."""
    return (
        os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    ).strip()


def is_available() -> bool:
    """Whether model-backed stages can run.

    Every caller checks this and has a deterministic fallback, so the absence of
    a key narrows what the pipeline finds rather than breaking it.
    """
    return bool(_key())


def model_for(stage: Stage) -> str:
    override = os.environ.get(f"MODEL_{stage.value.upper()}", "").strip()
    return override or POLICY[stage].model


#: Providers that price thinking separately do not agree on how to ask for less
#: of it: OpenAI takes `reasoning_effort`, Anthropic takes a `thinking` budget,
#: some take neither and reject the field outright. Since this file's whole
#: premise is that the provider is a setting, the parameter is sent optimistically
#: and withdrawn permanently the first time one refuses it — see `_post`. That
#: keeps a provider swap from needing a code change, and keeps a provider that
#: has never heard of it from failing every request.
#:
#: Measured on this deployment (Kimi-K2.6 via Azure AI Foundry): `low`, `medium`
#: and `high` are accepted; `minimal` is rejected with a 400.
_EFFORT_SUPPORTED = True

VALID_EFFORTS = frozenset({"low", "medium", "high"})


def effort_for(stage: Stage) -> str | None:
    """The thinking budget for a stage. `EFFORT_<STAGE>` overrides the table.

    An empty override disables it for that stage, which is the escape hatch for
    "this stage got worse when I turned it down" without editing the table.
    """
    override = os.environ.get(f"EFFORT_{stage.value.upper()}")
    if override is not None:
        value = override.strip().lower()
        return value if value in VALID_EFFORTS else None
    return POLICY[stage].effort


def _disable_effort() -> None:
    """Stop sending `reasoning_effort` for the rest of this process."""
    global _EFFORT_SUPPORTED
    _EFFORT_SUPPORTED = False
    logger.warning(
        "%s rejected reasoning_effort; not sending it again this process",
        base_url(),
    )


# --- strict-schema rewriting --------------------------------------------------


def _strict(node: Any) -> Any:
    """Rewrite a JSON Schema into the subset OpenAI's strict mode accepts.

    Strict mode requires every object to forbid extra properties and to list
    every property as required, and it rejects the constraint keywords entirely
    (`maxLength`, `enum` is fine, `pattern` is not). Doing this here means the
    schemas elsewhere stay readable and keep documenting real bounds — the write
    path still enforces them, which is where enforcement belongs anyway.
    """
    if isinstance(node, list):
        return [_strict(v) for v in node]
    if not isinstance(node, dict):
        return node

    out = {k: _strict(v) for k, v in node.items() if k not in _UNSUPPORTED}
    if out.get("type") == "object" and "properties" in out:
        out["additionalProperties"] = False
        out["required"] = list(out["properties"].keys())
    return out


def estimate_context_tokens(system: str, user: str) -> int:
    return int((len(system) + len(user)) / 3.5) + 1


# --- the call -----------------------------------------------------------------


def complete_json(
    stage: Stage,
    prompt_name: str,
    user_content: str,
    schema: dict,
    *,
    extra_system: str | None = None,
) -> Completion:
    """One request, one typed answer."""
    key = api_key()
    prompt = load_prompt(prompt_name)
    policy = POLICY[stage]
    model = model_for(stage)

    system_text = prompt.text
    if extra_system:
        system_text = f"{prompt.text}\n\n{extra_system.strip()}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_content},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": f"{stage.value}_result",
                "strict": True,
                "schema": _strict(schema),
            },
        },
    }
    # Reasoning models price thinking separately and want the newer cap field;
    # the non-reasoning ones need `max_tokens` or a runaway response costs real
    # money. Kimi accepts either, and is sent the reasoning shape because that
    # is what it is.
    if is_reasoning(model):
        payload["max_completion_tokens"] = policy.max_tokens
        effort = effort_for(stage)
        if effort and _EFFORT_SUPPORTED:
            payload["reasoning_effort"] = effort
    else:
        payload["max_tokens"] = policy.max_tokens
        payload["temperature"] = 0

    context_tokens = estimate_context_tokens(system_text, user_content)
    started = time.monotonic()
    body = _post(payload, key, timeout=policy.timeout_s, retries=policy.max_retries)
    latency_ms = int((time.monotonic() - started) * 1000)

    choice = (body.get("choices") or [{}])[0]
    finish = choice.get("finish_reason")
    message = choice.get("message") or {}

    # Refusal before content: on a refusal there is no content to parse, and the
    # naive path raises a JSON error that reads like a bug in our code.
    if message.get("refusal"):
        raise ModelRefused(f"{model} declined the {stage.value} request.")

    text = message.get("content") or ""
    if not text.strip():
        raise ModelError(f"{stage.value}: empty response (finish_reason={finish!r}).")

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelError(
            f"{stage.value}: response was not valid JSON despite a strict schema "
            f"(finish_reason={finish!r}). Almost certainly truncated at "
            f"{policy.max_tokens} tokens. First 200 chars: {text[:200]!r}"
        ) from exc

    usage = Usage.from_response(body)
    logger.info(
        "%s model=%s prompt=%s in=%d out=%d cached=%d %dms",
        stage.value, model, prompt.short_sha, usage.input_tokens,
        usage.output_tokens, usage.cache_read_tokens, latency_ms,
    )

    return Completion(
        data=data, text=text, usage=usage, model=model, stage=stage,
        prompt_hash=prompt.sha, request_id=body.get("id"),
        latency_ms=latency_ms, context_tokens=context_tokens,
    )


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds the server asked us to wait, from either header it may send.

    OpenAI sends `retry-after-ms` on rate limits and `retry-after` elsewhere;
    reading only the latter meant the millisecond form was silently ignored and
    the backoff fell through to the exponential default.
    """
    ms = response.headers.get("retry-after-ms")
    if ms:
        try:
            return float(ms) / 1000.0
        except ValueError:
            pass
    seconds = response.headers.get("retry-after")
    if seconds:
        try:
            return float(seconds)
        except ValueError:
            return None      # the HTTP-date form; not worth parsing for a retry
    return None


def _post(
    payload: dict, key: str, *, timeout: float = TIMEOUT_SECONDS,
    retries: int = MAX_RETRIES,
) -> dict:
    """POST with typed retries. 400 raises immediately — it is our bug."""
    # Bearer on both providers: Azure AI Foundry's `/openai/v1` routes accept
    # it alongside their own `api-key` header, so one auth path covers both.
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    url = api_url()
    last: httpx.Response | None = None
    with httpx.Client(timeout=timeout) as client:
        for attempt in range(retries):
            try:
                r = client.post(url, headers=headers, json=payload)
            except httpx.RequestError as exc:
                if attempt == retries - 1:
                    raise ModelError(f"{base_url()} unreachable: {exc}") from exc
                time.sleep(min(2**attempt, 8))
                continue

            if r.status_code == 200:
                return r.json()

            # A provider that has never heard of `reasoning_effort` rejects the
            # whole request for it. Withdrawing the field and re-posting — once,
            # process-wide — is what keeps "the provider is a setting" true: the
            # alternative is every request failing on a provider swap until
            # somebody reads a 400 body.
            #
            # Re-posted inline rather than by `continue`, deliberately. `continue`
            # spends one of `retries`, and ROUTE has exactly one — so the retry
            # that is supposed to rescue the request would instead fall out of
            # the loop and raise the 400 it was added to avoid.
            if (
                r.status_code == 400
                and "reasoning_effort" in payload
                and "reasoning_effort" in r.text
            ):
                _disable_effort()
                payload.pop("reasoning_effort", None)
                try:
                    r = client.post(url, headers=headers, json=payload)
                except httpx.RequestError as exc:
                    raise ModelError(f"{base_url()} unreachable: {exc}") from exc
                if r.status_code == 200:
                    return r.json()

            last = r
            if r.status_code not in RETRY_STATUS or attempt == retries - 1:
                break

            # A 429 carries the server's own estimate of when capacity returns,
            # and on an exhausted daily quota that estimate is measured in tens
            # of minutes. Sleeping for it verbatim is what this used to do, and
            # it is never right: a request handler that sleeps for 29 minutes
            # has not been rate-limited, it has hung. The stage timeout is the
            # budget for the whole attempt, so a wait longer than the budget is
            # a definitive "not within the time you have" — stop, and let the
            # caller fall back to its deterministic path, which every caller in
            # this codebase has.
            wait = _retry_after(r)
            if wait is not None and wait > timeout:
                raise ModelUnavailable(
                    f"The provider is rate-limited for at least {wait:.0f}s, longer "
                    f"than the {timeout:.0f}s budget for {payload.get('model')}. "
                    f"Not waiting. {r.text[:200]}"
                )
            time.sleep(min(wait if wait is not None else 2**attempt, 8.0))

    assert last is not None
    detail = last.text[:400]
    if last.status_code == 401:
        raise ModelUnavailable(f"The provider rejected the API key (401): {detail}")
    raise ModelError(f"{base_url()} error HTTP {last.status_code}: {detail}")


# --- tracing ------------------------------------------------------------------


@dataclass
class Trace:
    """Accumulated model cost for one pipeline stage, written to `ingest_stage_log`.

    `max_context_tokens` is the largest single request the stage made, which is
    what makes the context-management claim measurable: a regression that starts
    stuffing whole documents into a prompt shows up as a number rather than a bill.
    """

    stage: Stage
    model: str | None = None
    calls: int = 0
    refusals: int = 0
    errors: int = 0
    usage: Usage = field(default_factory=Usage)
    max_context_tokens: int = 0

    def record(self, c: Completion) -> None:
        self.calls += 1
        self.model = c.model
        self.usage = self.usage + c.usage
        self.max_context_tokens = max(self.max_context_tokens, c.context_tokens)

    @property
    def cache_hit_rate(self) -> float:
        total = self.usage.input_tokens
        return (self.usage.cache_read_tokens / total) if total else 0.0
