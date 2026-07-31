"""Embeddings, sized to the schema.

`text-embedding-3-large` is requested at **1024 dimensions** through the API's
`dimensions` parameter so it drops straight into `halfvec(1024)` — its native
width is 3072, and asking the API to reduce is not the same as truncating
client-side: the model is trained so that shortened vectors remain useful, and
the returned vector is already normalised.

Provider is a setting, like the chat client's. Currently an Azure AI Foundry
deployment; the wire format is OpenAI's, so pointing `EMBEDDING_BASE_URL`
elsewhere is the whole migration.

**Changing the model is not a free swap.** Two embedding models do not share a
vector space, so a query embedded by one and a node embedded by another have a
cosine similarity that means nothing — the vector channel does not degrade, it
returns confident nonsense. After a model change every node's embedding has to
be rebuilt before the vector channel is trustworthy again; the lexical channels
in `packages.retrieval.search` are unaffected and carry retrieval until it is.

No separate embedding cache table: `commit_delta` only embeds nodes it is
actually inserting, and re-ingesting unchanged content is a no-op, so the same
text is never embedded twice in practice.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

import httpx

DEFAULT_BASE_URL = "https://ayaan-api.services.ai.azure.com/openai/v1"
DEFAULT_MODEL = "text-embedding-3-large"


def base_url() -> str:
    return os.environ.get("EMBEDDING_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")


def api_url() -> str:
    return f"{base_url()}/embeddings"

# OpenAI accepts up to 2048 inputs per request; 256 keeps individual requests
# small enough to retry cheaply when one fails.
BATCH_SIZE = 256
MAX_INPUT_CHARS = 24_000        # ~8k tokens, well under the model's limit
MAX_RETRIES = 4
TIMEOUT_SECONDS = 90        # embeddings do not reason; 90s is still generous

# Embedding was written for ingestion, where a batch of 256 inputs is worth
# waiting 90 seconds × 4 attempts for. It is now also on the interactive path:
# the vector channel of hybrid search embeds the rewritten queries on every
# question somebody types. Those two callers want opposite things from a slow
# network, so the budget is a parameter, and retrieval passes a short one —
# see `packages.retrieval.search.hybrid_search`, which degrades to its lexical
# channels rather than making a person wait six minutes for a better ranking.
INTERACTIVE_TIMEOUT = 20
INTERACTIVE_RETRIES = 2


class EmbeddingError(RuntimeError):
    pass


@dataclass
class EmbeddingResult:
    vectors: list[list[float]]
    model: str
    total_tokens: int

    @property
    def dim(self) -> int:
        return len(self.vectors[0]) if self.vectors else 0


def _config() -> tuple[str, str, int]:
    # Its own key: the embedding deployment and the chat deployment are
    # separate Azure resources with separate credentials, and assuming one key
    # for both is what made this fail the first time it was pointed at Foundry.
    key = (
        os.environ.get("EMBEDDING_API_KEY")
        or os.environ.get("LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    if not key:
        raise EmbeddingError(
            "EMBEDDING_API_KEY is not set. Add it to .env — embeddings are "
            "required for the vector channel of retrieval."
        )
    model = os.environ.get("EMBEDDING_MODEL", DEFAULT_MODEL).strip()
    dim = int(os.environ.get("EMBEDDING_DIM", "1024"))
    return key, model, dim


def _prepare(texts: list[str]) -> list[str]:
    """Trim and cap inputs. An empty string is not a valid embedding input."""
    out = []
    for t in texts:
        s = (t or "").strip()
        if not s:
            raise EmbeddingError("Cannot embed an empty string.")
        out.append(s[:MAX_INPUT_CHARS])
    return out


def embed(
    texts: list[str],
    *,
    timeout: float = TIMEOUT_SECONDS,
    max_retries: int = MAX_RETRIES,
) -> EmbeddingResult:
    """Embed a list of texts, batched, with backoff on rate limits."""
    if not texts:
        return EmbeddingResult(vectors=[], model="", total_tokens=0)

    key, model, dim = _config()
    prepared = _prepare(texts)
    vectors: list[list[float]] = []
    total_tokens = 0
    used_model = model

    url = api_url()
    with httpx.Client(timeout=timeout) as client:
        for start in range(0, len(prepared), BATCH_SIZE):
            batch = prepared[start : start + BATCH_SIZE]
            payload = {"model": model, "input": batch, "dimensions": dim}

            for attempt in range(max_retries):
                r = client.post(
                    url,
                    headers={"Authorization": f"Bearer {key}"},
                    json=payload,
                )
                if r.status_code == 200:
                    break
                # 429 and 5xx are transient; anything else is a real problem and
                # retrying just wastes time and quota.
                if r.status_code not in (429, 500, 502, 503, 529) or attempt == max_retries - 1:
                    raise EmbeddingError(
                        f"Embeddings failed at {url}: HTTP {r.status_code} "
                        f"{r.text[:300]}"
                    )
                time.sleep(min(2 ** attempt, 8))

            data = r.json()
            # The API may return items out of order; `index` is authoritative.
            ordered = sorted(data["data"], key=lambda d: d["index"])
            for item in ordered:
                vec = item["embedding"]
                if len(vec) != dim:
                    raise EmbeddingError(
                        f"Expected {dim}-dim vectors to match halfvec({dim}); got {len(vec)}."
                    )
                vectors.append(vec)
            total_tokens += data.get("usage", {}).get("total_tokens", 0)
            used_model = data.get("model", model)

    if len(vectors) != len(prepared):
        raise EmbeddingError(
            f"Requested {len(prepared)} embeddings, received {len(vectors)}."
        )
    return EmbeddingResult(vectors=vectors, model=used_model, total_tokens=total_tokens)


def embed_one(text: str) -> list[float]:
    return embed([text]).vectors[0]


def to_pgvector(vec: list[float]) -> str:
    """pgvector's text input format. Note '[...]', not Postgres array '{...}'."""
    return "[" + ",".join(f"{x:.7g}" for x in vec) + "]"
