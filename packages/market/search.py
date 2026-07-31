"""Web search, behind one interface.

Provider-agnostic for the same reason `packages.agents.client` is: the search
back end is a setting, not an architectural commitment. DuckDuckGo is the
default because it needs no key and therefore no account, no billing and no
onboarding step between installing this and having Market Intelligence work.
The keyed providers are better — they return extracted page content rather than
a snippet, which saves a fetch per result — and each activates on its own the
moment its key appears in the environment.

The DuckDuckGo path parses HTML, which is the honest description of it. There is
no free, documented, general web-search API; the Instant Answer endpoint answers
"what is the capital of France" and returns nothing at all for "which machine
learning skills are rising in 2026". So `lite.duckduckgo.com` it is, and the
parser is written to fail *empty* rather than fail wrong — a layout change
produces no results and a clear log line, never a garbled one.

Nothing here is cached across processes. A nightly refresh belongs in a job with
somewhere to put its output; this is a person asking a question and waiting.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field
from html import unescape
from html.parser import HTMLParser
from urllib.parse import parse_qs, unquote, urlparse

import httpx

logger = logging.getLogger(__name__)

TIMEOUT = 20.0
MAX_RESULTS = 10

# A real browser string. Not evasion — DuckDuckGo's HTML endpoints return an
# empty page to an obviously scripted client, and the alternative is a feature
# that silently returns nothing.
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)

# Aggregators, content farms and link shorteners that rank well and say little.
# Dropped before they cost a fetch.
_JUNK_HOST = re.compile(
    r"(^|\.)(pinterest|quora|reddit|facebook|instagram|x\.com|twitter|"
    r"tiktok|youtube|bit\.ly|t\.co)\.",
    re.I,
)


class SearchUnavailable(RuntimeError):
    """No provider could be reached. Callers degrade; they do not fail."""


class RateLimited(SearchUnavailable):
    """The provider is throttling us, and will stop shortly.

    Its own type because it needs its own sentence. "No results" and "the free
    search provider has temporarily blocked you" look identical in a log and are
    completely different things to tell somebody: one is a finding about their
    question, the other is a fixable property of the deployment. Reported all
    the way up to the prose so the answer can say which.
    """


@dataclass
class Result:
    """One web result. `body` is filled in later by `packages.market.fetch`."""

    title: str
    url: str
    snippet: str = ""
    body: str = ""
    #: Which provider returned it, for the trace.
    via: str = ""

    @property
    def host(self) -> str:
        try:
            return urlparse(self.url).netloc.replace("www.", "")
        except ValueError:
            return ""

    @property
    def text(self) -> str:
        """What a reader should be given: the fetched page, or the snippet."""
        return self.body or self.snippet

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "host": self.host,
            "snippet": self.snippet[:400],
            "chars": len(self.body),
            "via": self.via,
        }


@dataclass
class SearchReport:
    provider: str = ""
    queries: list[str] = field(default_factory=list)
    results: int = 0
    ms: int = 0
    error: str = ""

    def to_trace(self) -> dict:
        return {
            "provider": self.provider,
            "queries": list(self.queries),
            "results": self.results,
            "ms": self.ms,
            "error": self.error,
        }


# --- providers ----------------------------------------------------------------


def _key(*names: str) -> str:
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


def provider_name() -> str:
    """Which back end will be used. Keyed providers win when their key exists."""
    override = (os.environ.get("SEARCH_PROVIDER") or "").strip().lower()
    if override:
        return override
    if _key("TAVILY_API_KEY"):
        return "tavily"
    if _key("BRAVE_SEARCH_API_KEY", "BRAVE_API_KEY"):
        return "brave"
    if _key("SERPER_API_KEY"):
        return "serper"
    return "duckduckgo"


def is_available() -> bool:
    """Always true — the default provider needs no key.

    Kept as a function rather than inlined so a deployment that firewalls
    outbound HTTP can turn Market Intelligence off with `SEARCH_PROVIDER=none`
    and get the honest degraded path instead of a timeout per question.
    """
    return provider_name() != "none"


def search(query: str, *, limit: int = MAX_RESULTS) -> tuple[list[Result], str]:
    """One query. Returns `(results, problem)` — never raises for an outage.

    The problem string is carried rather than swallowed. An empty result list on
    its own cannot distinguish "the market has nothing to say about this" from
    "the free provider blocked us", and those are different sentences to put in
    front of somebody.
    """
    provider = provider_name()
    fn = _PROVIDERS.get(provider)
    if fn is None:
        logger.warning("unknown SEARCH_PROVIDER %r; falling back to duckduckgo", provider)
        fn, provider = _duckduckgo, "duckduckgo"
    try:
        results = fn(query, limit)
    except RateLimited as exc:
        logger.warning("search rate-limited: %s", exc)
        return [], str(exc)
    except Exception as exc:  # noqa: BLE001 - a search outage narrows an answer
        logger.warning("search via %s failed: %s", provider, exc)
        return [], f"{provider} could not be reached ({str(exc)[:120]})"
    for r in results:
        r.via = provider
    return _clean(results, limit), ""


def search_all(queries: list[str], *, per_query: int = 6, cap: int = 12) -> tuple[list[Result], SearchReport]:
    """Several queries, deduplicated by URL, in first-seen order.

    Run in sequence rather than concurrently. Three requests to one search host
    in parallel is what rate limiting is for, and the whole set costs a couple
    of seconds against a pipeline whose model stages cost a minute.
    """
    started = time.monotonic()
    seen: dict[str, Result] = {}
    problem = ""
    for i, q in enumerate(queries[:4]):
        # A beat between queries. The keyless provider answers a burst with
        # `202 Accepted` and nothing else, and `_duckduckgo` already backs off
        # when that happens — but not provoking it is cheaper than recovering
        # from it, and half a second is nothing beside the fetch that follows.
        if i:
            time.sleep(0.5)
        found, trouble = search(q, limit=per_query)
        for r in found:
            seen.setdefault(r.url, r)
        problem = problem or trouble
        # Once the provider is throttling, the remaining queries will be too.
        # Continuing spends seconds to collect the same refusal three more times.
        if trouble and not seen:
            break
        if len(seen) >= cap:
            break

    results = list(seen.values())[:cap]
    report = SearchReport(
        provider=provider_name(),
        queries=list(queries[:4]),
        results=len(results),
        ms=int((time.monotonic() - started) * 1000),
        error="" if results else (problem or "no results"),
    )
    return results, report


def _clean(results: list[Result], limit: int) -> list[Result]:
    out: list[Result] = []
    seen: set[str] = set()
    for r in results:
        url = (r.url or "").strip()
        if not url.startswith(("http://", "https://")):
            continue
        if _JUNK_HOST.search(urlparse(url).netloc or ""):
            continue
        if url in seen:
            continue
        seen.add(url)
        r.title = _tidy(r.title) or r.host
        r.snippet = _tidy(r.snippet)
        out.append(r)
        if len(out) >= limit:
            break
    return out


def _tidy(text: str) -> str:
    return re.sub(r"\s+", " ", unescape(text or "")).strip()


# --- DuckDuckGo (no key) ------------------------------------------------------


class _LiteParser(HTMLParser):
    """Rows out of `lite.duckduckgo.com`.

    The lite page is a table: a link row, then a snippet row. Written against
    that shape and defensive about all of it — an unexpected layout yields zero
    results, which the caller already handles, rather than a plausible-looking
    list of nonsense.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[Result] = []
        self._href = ""
        self._title: list[str] = []
        self._in_link = False
        self._in_snippet = False
        self._snippet: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "a" and "result-link" in (a.get("class") or ""):
            self._in_link = True
            self._href = a.get("href") or ""
            self._title = []
        elif tag == "td" and "result-snippet" in (a.get("class") or ""):
            self._in_snippet = True
            self._snippet = []

    def handle_endtag(self, tag):
        if tag == "a" and self._in_link:
            self._in_link = False
            url = _unwrap(self._href)
            if url:
                self.results.append(
                    Result(title="".join(self._title).strip(), url=url)
                )
        elif tag == "td" and self._in_snippet:
            self._in_snippet = False
            text = "".join(self._snippet).strip()
            if text and self.results:
                self.results[-1].snippet = text

    def handle_data(self, data):
        if self._in_link:
            self._title.append(data)
        elif self._in_snippet:
            self._snippet.append(data)


def _unwrap(href: str) -> str:
    """DuckDuckGo wraps outbound links in `/l/?uddg=<encoded>`. Unwrap it."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    if "uddg=" in href:
        try:
            target = parse_qs(urlparse(href).query).get("uddg", [""])[0]
            return unquote(target)
        except ValueError:
            return ""
    return href if href.startswith("http") else ""


#: DuckDuckGo answers a burst of queries with `202 Accepted` and an empty body.
#: It is not an error and not a rate-limit header — it is "slow down", and the
#: next request a second later succeeds. Observed on 2 of 4 queries in a single
#: market run, which silently halved the sources behind an answer.
_BACKOFF = (0.0, 1.2, 2.5)


def _duckduckgo(query: str, limit: int) -> list[Result]:
    last = 0
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True) as client:
        for wait in _BACKOFF:
            if wait:
                time.sleep(wait)
            response = client.post(
                "https://lite.duckduckgo.com/lite/",
                data={"q": query},
                headers={
                    "User-Agent": UA,
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "text/html,application/xhtml+xml",
                },
            )
            last = response.status_code
            if response.status_code == 200:
                parser = _LiteParser()
                parser.feed(response.text)
                if parser.results:
                    return parser.results[:limit]
                # An empty 200 is either a query that matched nothing or the
                # page layout having changed under us. Logged loudly because
                # only the log distinguishes them.
                logger.warning("duckduckgo returned a page with no parseable results")
                return []
            if response.status_code != 202:
                break
    if last == 202:
        raise RateLimited(
            "DuckDuckGo is throttling this machine. It clears on its own, "
            "usually within a few minutes. Setting TAVILY_API_KEY (free tier, "
            "1000 searches a month) removes the limit entirely."
        )
    raise SearchUnavailable(f"duckduckgo returned HTTP {last}")


# --- keyed providers ----------------------------------------------------------
#
# Each returns extracted content rather than a snippet where it can, which is
# why `fetch` skips any result that already has a body.


def _tavily(query: str, limit: int) -> list[Result]:
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": _key("TAVILY_API_KEY"),
                "query": query,
                "max_results": limit,
                "search_depth": "basic",
                "include_raw_content": True,
            },
        )
    r.raise_for_status()
    return [
        Result(
            title=row.get("title") or "",
            url=row.get("url") or "",
            snippet=row.get("content") or "",
            body=(row.get("raw_content") or "")[:20_000],
        )
        for row in (r.json().get("results") or [])
    ]


def _brave(query: str, limit: int) -> list[Result]:
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": limit},
            headers={
                "X-Subscription-Token": _key("BRAVE_SEARCH_API_KEY", "BRAVE_API_KEY"),
                "Accept": "application/json",
            },
        )
    r.raise_for_status()
    return [
        Result(
            title=row.get("title") or "",
            url=row.get("url") or "",
            snippet=re.sub(r"<[^>]+>", "", row.get("description") or ""),
        )
        for row in ((r.json().get("web") or {}).get("results") or [])
    ]


def _serper(query: str, limit: int) -> list[Result]:
    with httpx.Client(timeout=TIMEOUT) as client:
        r = client.post(
            "https://google.serper.dev/search",
            json={"q": query, "num": limit},
            headers={"X-API-KEY": _key("SERPER_API_KEY"),
                     "Content-Type": "application/json"},
        )
    r.raise_for_status()
    return [
        Result(
            title=row.get("title") or "",
            url=row.get("link") or "",
            snippet=row.get("snippet") or "",
        )
        for row in (r.json().get("organic") or [])
    ]


def _none(query: str, limit: int) -> list[Result]:
    return []


_PROVIDERS = {
    "duckduckgo": _duckduckgo,
    "ddg": _duckduckgo,
    "tavily": _tavily,
    "brave": _brave,
    "serper": _serper,
    "none": _none,
}
