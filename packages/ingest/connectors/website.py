"""A personal site — the one source you point at rather than upload.

Give it a URL and it reads that page, then follows the handful of internal
links that tend to hold the substance: about, work, projects, writing, CV. Each
page becomes its own artifact, so a portfolio with six project write-ups
produces six things rather than one blob.

## Why not MCP

Asked for, and the honest answer is that it would add nothing here. MCP exists
so a model can reach a system it has no other route into — Drive, Notion,
Slack — where the hard part is authentication and a vendor's own API. A public
webpage is an HTTP GET. Putting a protocol server in front of one buys latency
and a moving part. The registry keeps `mcp_server` for the sources that will
genuinely need it; this is not one of them.

## Tier

Publishing under your own name at a public URL is real corroboration — the
artifact is externally addressable and anyone can go and look. It is still
something you wrote about yourself, so it is not a system of record. That lands
it at Tier C: better than a private file, short of a commit.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse, urldefrag

import httpx

from packages.ingest.artifact import Artifact
from packages.ingest.connectors.base import Connector, ConnectorError, Enumerated
from packages.ingest.funnel import FilterPolicy

TIMEOUT = 20
MAX_PAGES = 8
MAX_BYTES = 3 * 1024 * 1024
MAX_TEXT = 60_000
MIN_TEXT = 180
UA = "CareerIT/1.0 (+profile builder; reads pages their owner pointed us at)"

# Paths worth following from the entry page. Ordered, because the crawl budget
# is small and "what have you built" beats "what do you charge".
WORTH_FOLLOWING = (
    "about", "work", "project", "portfolio", "writing", "blog", "posts",
    "research", "publication", "talks", "cv", "resume", "experience", "case",
)

# Never follow these, whatever they are called.
SKIP = re.compile(
    r"\.(png|jpe?g|gif|svg|webp|ico|pdf|zip|mp4|mp3|css|js|xml|json|rss|atom)$"
    r"|^(mailto|tel|javascript):"
    r"|/(tag|tags|category|categories|page/\d|feed|rss|login|signin|cart|privacy|terms)(/|$)",
    re.IGNORECASE,
)

_WS = re.compile(r"[ \t ]+")
_BLANK = re.compile(r"\n{3,}")
_WORD = re.compile(r"\b[\w'-]+\b")


class _Reader(HTMLParser):
    """Pull readable text, the title, and same-site links out of a page.

    stdlib rather than a parser dependency. We want visible text in document
    order and the anchors — not a DOM — so the extra 2 MB buys nothing.
    """

    DROP = {"script", "style", "nav", "footer", "noscript", "svg", "form", "aside"}
    BREAK = {"p", "div", "br", "li", "tr", "section", "article",
             "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[str] = []
        self.title = ""
        self.description = ""
        self._depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in self.DROP:
            self._depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)
        if tag == "meta":
            a = dict(attrs)
            if (a.get("name") or a.get("property") or "").lower() in (
                "description", "og:description"
            ):
                self.description = (a.get("content") or "")[:400]
        if tag in self.BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.DROP and self._depth:
            self._depth -= 1
        if tag == "title":
            self._in_title = False
        if tag in self.BREAK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data.strip()
            return
        if self._depth:
            return
        text = _WS.sub(" ", data)
        if text.strip():
            self.parts.append(text)

    def text(self) -> str:
        return _BLANK.sub("\n\n", "".join(self.parts)).strip()


class WebsiteConnector(Connector):
    kind = "personal_site"
    stores_body = True
    config_fields = ("url",)

    def filter_policy(self) -> FilterPolicy:
        # A page has no revision count and no author list. Its own existence at
        # a public address is the corroboration.
        return FilterPolicy(min_size_bytes=0, min_revisions=1, require_authorship=False)

    def refresh_config(self, connection: dict) -> dict | None:
        """Re-read the site from the host stored at connect time.

        The stored label is the origin rather than the exact page first given,
        which is the right thing to come back to: a site that has grown a new
        `/writing` section since should be crawled from its front door, not from
        wherever the person happened to paste from.
        """
        origin = ((connection or {}).get("account_label") or "").strip()
        return {"url": origin} if origin else None

    def enumerate(self, config: dict) -> Enumerated:
        start = _normalise(config.get("url") or "")
        origin = urlparse(start).netloc

        result = Enumerated(account_label=origin)
        seen: set[str] = set()
        queue: list[str] = [start]
        followed = False

        with httpx.Client(
            timeout=TIMEOUT, follow_redirects=True, headers={"User-Agent": UA}
        ) as client:
            while queue and len(result.items) < MAX_PAGES:
                url = queue.pop(0)
                if url in seen:
                    continue
                seen.add(url)

                try:
                    page = _fetch(client, url)
                except ConnectorError as exc:
                    if url == start:
                        raise                       # the entry page must work
                    result.notes.append(f"{_path(url)}: {exc}")
                    continue
                if page is None:
                    continue

                reader, body = page
                text = reader.text()[:MAX_TEXT]
                if len(text) >= MIN_TEXT:
                    result.add(_artifact(url, reader, text, is_home=url == start), text)
                elif url == start:
                    result.notes.append(
                        "The front page has very little text on it, so we followed "
                        "its links instead."
                    )

                if not followed:
                    # One level deep only. A crawl of somebody's whole site is a
                    # different product and a much ruder one.
                    queue.extend(_worth_following(reader.links, url, origin, seen))
                    followed = True

        if not result.items:
            raise ConnectorError(
                "Nothing readable was found there. If the site is built entirely "
                "in JavaScript we cannot see it — paste the text instead."
            )
        return result

    def fetch_body(self, artifact: Artifact, config: dict) -> str | None:
        return None                                 # captured at enumeration


# --- fetching -----------------------------------------------------------------


def _normalise(raw: str) -> str:
    url = (raw or "").strip()
    if not url:
        raise ConnectorError("Enter the address of your site.")
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    parsed = urlparse(url)
    if not parsed.netloc or "." not in parsed.netloc:
        raise ConnectorError(f"{raw!r} doesn't look like a web address.")
    # Loopback and private ranges: a URL field that will fetch anything is a
    # way into whatever else runs on this machine.
    host = parsed.netloc.split(":")[0].lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1") or host.endswith(".local"):
        raise ConnectorError("That address is local to the server, not a public site.")
    if re.match(r"^(10\.|192\.168\.|169\.254\.|172\.(1[6-9]|2\d|3[01])\.)", host):
        raise ConnectorError("That's a private network address, not a public site.")
    return _canonical(url)


def _canonical(url: str) -> str:
    """One string per page.

    `/about` and `/about/` are the same page and were both being fetched, so a
    site with a trailing-slash style produced every page twice.
    """
    clean = urldefrag(url).url
    parsed = urlparse(clean)
    path = parsed.path.rstrip("/") or "/"
    return f"{parsed.scheme}://{parsed.netloc}{path}" + (
        f"?{parsed.query}" if parsed.query else ""
    )


def _fetch(client: httpx.Client, url: str):
    try:
        response = client.get(url)
    except httpx.RequestError as exc:
        raise ConnectorError(f"couldn't reach it ({type(exc).__name__})") from exc

    if response.status_code >= 400:
        raise ConnectorError(f"the site returned {response.status_code}")
    if "html" not in (response.headers.get("content-type") or "").lower():
        return None
    body = response.content[:MAX_BYTES]

    reader = _Reader()
    try:
        reader.feed(body.decode(response.encoding or "utf-8", "replace"))
    except Exception:                               # malformed markup is common
        pass
    return reader, body


def _worth_following(hrefs, base: str, origin: str, seen: set[str]) -> list[str]:
    """Same-site links whose path suggests substance, best first."""
    ranked: list[tuple[int, str]] = []
    for href in hrefs:
        url = _canonical(urljoin(base, href))
        if url in seen or urlparse(url).netloc != origin or SKIP.search(url):
            continue
        path = urlparse(url).path.lower().strip("/")
        if not path:
            continue
        score = next(
            (i for i, word in enumerate(WORTH_FOLLOWING) if word in path), None
        )
        if score is None:
            continue
        if url not in {u for _, u in ranked}:
            ranked.append((score, url))
    ranked.sort()
    return [url for _, url in ranked[: MAX_PAGES - 1]]


def _artifact(url: str, reader: _Reader, text: str, *, is_home: bool) -> Artifact:
    title = reader.title or _path(url) or urlparse(url).netloc
    return Artifact(
        source_kind="personal_site",
        source_id=url,
        title=title[:200],
        external_url=url,
        mime_type="text/html",
        # Published under their own name at an address anyone can visit. That is
        # what separates this from a file on a laptop.
        authored_by_user=True,
        signals={
            "word_count": len(_WORD.findall(text)),
            "char_count": len(text),
            "url": url,
            "page": "home" if is_home else _path(url),
            "publicly_visible": True,
            "user_submitted": True,
            **({"summary": reader.description} if reader.description else {}),
        },
        raw_ref={"url": url},
    )


def _path(url: str) -> str:
    return urlparse(url).path.strip("/") or "/"
