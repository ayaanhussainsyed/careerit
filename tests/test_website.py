"""The website connector, offline.

Two things matter here and neither is about parsing HTML well.

The first is that a URL field is an open door: whatever the server can reach,
this can fetch. Loopback, link-local and private ranges have to be refused
before a request is made, not after.

The second is tiering. A page published under your own name at an address
anyone can visit is corroborated in a way a file on a laptop is not — but it is
still you writing about yourself, so it must not reach the tier reserved for
things a stranger can independently confirm.
"""
import pytest

from packages.ingest.artifact import Artifact, apply_tier
from packages.ingest.connectors import get
from packages.ingest.connectors.base import ConnectorError
from packages.ingest.connectors.website import (
    MAX_PAGES,
    WORTH_FOLLOWING,
    _Reader,
    _canonical,
    _normalise,
    _worth_following,
)

PAGE = """<!doctype html><html><head>
<title>Jo Rivera — work</title>
<meta name="description" content="Nurse educator, Leeds." />
</head><body>
<nav><a href="/">home</a><a href="/about">about</a></nav>
<h1>What I do</h1>
<p>I rewrote the ward discharge checklist after the audit.</p>
<script>var tracking = 1;</script>
<style>.x{color:red}</style>
<footer><a href="/privacy">privacy</a></footer>
</body></html>"""


# --- the open door ------------------------------------------------------------


@pytest.mark.parametrize("hostile", [
    "localhost", "http://localhost:5002/admin", "http://127.0.0.1/",
    "http://0.0.0.0/", "192.168.1.1", "10.0.0.5", "172.16.0.1",
    "169.254.169.254",                      # cloud metadata: the classic one
    "printer.local",
])
def test_a_url_field_cannot_be_pointed_at_the_server(hostile):
    """Whatever this process can reach, an unchecked URL field can fetch."""
    with pytest.raises(ConnectorError):
        _normalise(hostile)


@pytest.mark.parametrize("bad", ["", "   ", "not a url", "https://", "ftp:/x"])
def test_nonsense_is_refused_with_something_readable(bad):
    with pytest.raises(ConnectorError) as exc:
        _normalise(bad)
    message = str(exc.value)
    # It may quote back what they typed — that is helpful. What it must not do
    # is explain itself in terms of the code that rejected it.
    assert message.endswith(".")
    for jargon in ("netloc", "urlparse", "regex", "None", "raise", "Traceback"):
        assert jargon not in message


def test_a_bare_domain_gets_https():
    assert _normalise("jorivera.com") == "https://jorivera.com/"
    assert _normalise("http://jorivera.com/work") == "http://jorivera.com/work"


# --- one string per page ------------------------------------------------------


def test_a_trailing_slash_is_the_same_page():
    """Both forms were being fetched, so a site with a trailing-slash style
    produced every page twice."""
    assert _canonical("https://x.com/about/") == _canonical("https://x.com/about")
    assert _canonical("https://x.com/a#top") == _canonical("https://x.com/a")


def test_the_root_survives_canonicalisation():
    assert _canonical("https://x.com/") == "https://x.com/"


# --- reading ------------------------------------------------------------------


def test_scripts_styles_navs_and_footers_are_not_text():
    reader = _Reader()
    reader.feed(PAGE)
    text = reader.text()
    assert "ward discharge checklist" in text
    for noise in ("tracking", "color:red", "privacy"):
        assert noise not in text


def test_the_title_and_description_are_picked_up():
    reader = _Reader()
    reader.feed(PAGE)
    assert reader.title == "Jo Rivera — work"
    assert "Nurse educator" in reader.description


# --- what it follows ----------------------------------------------------------


def test_it_stays_on_the_same_site():
    links = ["/work", "https://elsewhere.com/work", "//cdn.other.com/projects"]
    got = _worth_following(links, "https://mine.com/", "mine.com", set())
    assert got == ["https://mine.com/work"]


def test_it_prefers_substance_over_boilerplate():
    """The crawl budget is small, so ordering is the whole game."""
    links = ["/contact", "/projects", "/pricing", "/about"]
    got = _worth_following(links, "https://mine.com/", "mine.com", set())
    paths = [u.rsplit("/", 1)[-1] for u in got]
    assert paths.index("about") < paths.index("projects")
    assert "contact" not in paths and "pricing" not in paths


def test_assets_feeds_and_pagination_are_skipped():
    links = ["/work.pdf", "/feed", "/rss.xml", "/tags/python", "/page/2",
             "mailto:me@x.com", "/style.css", "/projects"]
    got = _worth_following(links, "https://mine.com/", "mine.com", set())
    assert got == ["https://mine.com/projects"]


def test_it_will_not_wander():
    """One level in. A crawl of somebody's whole site is a ruder product."""
    assert MAX_PAGES <= 10
    assert "about" in WORTH_FOLLOWING


# --- the tier -----------------------------------------------------------------


def test_a_public_page_is_corroborated_but_not_verifiable():
    """Published where anyone can look beats a file on a laptop, and falls short
    of a commit. Before this, a personal site scored the same as a private
    document with no history — the weakest tier there is."""
    page = Artifact(
        source_kind="personal_site", source_id="https://jorivera.com/work",
        title="What I do", external_url="https://jorivera.com/work",
        authored_by_user=True,
        signals={"publicly_visible": True, "word_count": 400},
    )
    apply_tier(page)
    assert page.tier == "c"
    assert "anyone can read it" in page.tier_rationale


def test_a_site_cannot_reach_the_tier_reserved_for_independent_proof():
    assert get("personal_site").kind == "personal_site"
    from packages.ingest.registry import get as source

    assert source("personal_site").best_tier == "c", (
        "self-published writing is not the same as a commit or a reference"
    )


def test_without_the_public_signal_it_falls_back():
    """The corroboration has to come from somewhere real, not from the source
    kind alone."""
    page = Artifact(source_kind="personal_site", source_id="x", title="t",
                    signals={"word_count": 400})
    assert apply_tier(page).tier == "d"
