"""Reading the pages a search returned.

A snippet is two sentences chosen by a search engine to match a query, which
makes it the worst possible input for "what does this posting actually require"
— it is selected for lexical overlap with the thing you already said. The page
itself is the evidence.

Fetched concurrently, because this is the one place in the pipeline where
parallelism is free and large: eight independent hosts, no shared rate limit,
and the whole set finishes in about as long as the slowest one. Sequentially it
is eight round trips to eight continents.

The extractor is `packages.ingest.connectors.website._Reader` — the same one
that reads a personal site. Two implementations of "get the readable text out of
an HTML page" is how a `<nav>` ends up stripped on one path and quoted as
evidence on the other.
"""
from __future__ import annotations

import concurrent.futures
import logging
import re
import time

import httpx

from packages.ingest.connectors.website import _Reader
from packages.market.search import UA, Result

logger = logging.getLogger(__name__)

TIMEOUT = 12.0
#: Bytes read per page before giving up on it. A page bigger than this is an
#: app shell, and an app shell has no text in it anyway.
MAX_BYTES = 1_500_000
#: Characters kept per page. Generous here and trimmed hard at the prompt: the
#: extractor is what decides what is worth keeping, not a byte count.
MAX_CHARS = 20_000
#: Below this there was no article — a cookie wall, a JS shell, a 404 page that
#: returned 200.
MIN_CHARS = 220

WORKERS = 8

_WS = re.compile(r"[ \t ]+")
_BLANK = re.compile(r"\n{3,}")

# Boilerplate that survives tag-stripping and then dominates a short page.
_NOISE = re.compile(
    r"(accept (all )?cookies|we use cookies|subscribe to our newsletter|"
    r"sign up for free|enable javascript|privacy policy|all rights reserved)",
    re.I,
)


def enrich(results: list[Result], *, limit: int = 8) -> list[Result]:
    """Fetch and extract the top results in place. Returns the ones worth reading.

    Only the head is fetched. The tail of a search result list is where the
    content farms are, and paying twelve HTTP requests to read four usable pages
    is the wrong trade when a person is waiting.
    """
    todo = [r for r in results[:limit] if not r.body]
    if not todo:
        return [r for r in results if r.text]

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for result, text in zip(todo, pool.map(_read, todo)):
            if text:
                result.body = text

    logger.info(
        "fetched %d pages in %dms (%d usable)",
        len(todo), int((time.monotonic() - started) * 1000),
        sum(1 for r in todo if r.body),
    )
    # A result with neither body nor snippet is nothing — dropped rather than
    # passed on as a citable source with no content behind it.
    return [r for r in results if r.text]


def _read(result: Result) -> str:
    """One page. Never raises — a dead link is a missing source, not an error."""
    try:
        with httpx.Client(timeout=TIMEOUT, follow_redirects=True) as client:
            with client.stream(
                "GET", result.url,
                headers={"User-Agent": UA, "Accept": "text/html,application/xhtml+xml"},
            ) as response:
                if response.status_code != 200:
                    return ""
                if "html" not in (response.headers.get("content-type") or "").lower():
                    return ""
                chunks, total = [], 0
                for chunk in response.iter_bytes():
                    chunks.append(chunk)
                    total += len(chunk)
                    if total > MAX_BYTES:
                        break
                raw = b"".join(chunks).decode(response.encoding or "utf-8", "replace")
    except Exception as exc:  # noqa: BLE001 - one bad host cannot fail a search
        logger.debug("could not read %s: %s", result.url, exc)
        return ""

    try:
        reader = _Reader()
        reader.feed(raw)
        text = reader.text()
        if reader.title and not result.title:
            result.title = reader.title[:200]
    except Exception as exc:  # noqa: BLE001 - malformed HTML is normal
        logger.debug("could not parse %s: %s", result.url, exc)
        return ""

    text = _BLANK.sub("\n\n", _WS.sub(" ", text)).strip()[:MAX_CHARS]
    if len(text) < MIN_CHARS:
        return ""
    # A page that is mostly consent banner is a page with nothing on it.
    if len(_NOISE.findall(text)) >= 3 and len(text) < 900:
        return ""
    return text
