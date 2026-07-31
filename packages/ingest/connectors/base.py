"""What every connector must provide.

The interface is deliberately two methods. A connector lists things and, when
asked, produces the text of one of them. It does not decide relevance, does not
assign tiers, and never calls a model — those belong to stages the funnel owns,
and keeping them out of here is what stops forty sources from growing forty
subtly different notions of what counts as evidence.

The `inline_body` split is the one wrinkle, and it is load-bearing:

    A GitHub repository can be read again at any time, so its body is fetched
    lazily at extraction and never stored. An uploaded file or a pasted note has
    no origin to go back to — if we do not keep the text at enumeration, it is
    gone. So `enumerate()` may return a body alongside an artifact, and the
    pipeline persists exactly those.

That is why `stores_body` exists rather than storing everything: it keeps the
amount of user content we hold to the minimum the design actually requires.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from packages.ingest.artifact import Artifact
from packages.ingest.funnel import FilterPolicy


class ConnectorError(RuntimeError):
    """The source could not be read. The message is shown to the user."""


class NeedsCredentials(ConnectorError):
    """Reachable, but not without an account or token the user has not supplied."""


@dataclass
class Enumerated:
    """Stage 1's output for one source.

    `notes` carries things worth telling the user that are not errors — a repo
    skipped as a fork, a file type not supported, an API limit reached. They
    surface in the run view, because silent omissions are how a user ends up
    mistrusting the whole profile.
    """

    items: list[tuple[Artifact, str | None]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    account_label: str | None = None

    @property
    def artifacts(self) -> list[Artifact]:
        return [a for a, _ in self.items]

    def add(self, artifact: Artifact, body: str | None = None) -> None:
        self.items.append((artifact, body))


class Connector:
    """Base class. Subclasses override `enumerate` and usually `fetch_body`."""

    kind: str = ""
    # True when enumeration is the only chance to capture content.
    stores_body: bool = False
    # What the user must supply before this can run. Drives the connect form.
    config_fields: tuple[str, ...] = ()

    def filter_policy(self) -> FilterPolicy:
        """Stage-2 thresholds for this source.

        Defaults are tuned for a document store, where "created once and never
        reopened" is a good signal of an abandoned file. A source where that
        inference does not hold overrides this — a pasted note has exactly one
        revision by construction, and dropping it for that would be absurd.
        """
        return FilterPolicy()

    def enumerate(self, config: dict) -> Enumerated:
        raise NotImplementedError

    def fetch_body(self, artifact: Artifact, config: dict) -> str | None:
        """Text for extraction. `None` means this artifact has no readable body,
        which is legitimate — a certificate is evidence without being a document."""
        return None

    def refresh_config(self, connection: dict) -> dict | None:
        """Config to read this source again from what is already on record.

        `None` means it cannot be re-read unattended, and that is the honest
        answer for every upload: a LinkedIn archive is a file the person
        produced once, and there is nothing to go back to. A live source
        overrides this with whatever it stored at connect time — an account
        name, an address — never a credential. Anything needing a token comes
        back at whatever access an anonymous request gets, because the token was
        used for one request and discarded on purpose.
        """
        return None

    # --- helpers shared by connectors ----------------------------------------

    @staticmethod
    def _clip(text: str, limit: int = 200_000) -> str:
        return text[:limit]
