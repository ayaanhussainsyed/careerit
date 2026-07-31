"""Connectors — the only code that talks to a source system.

Everything downstream sees `Artifact`, never a GitHub JSON blob or a docx zip.
That normalisation is what lets one extraction prompt serve forty sources.

Three are implemented, chosen deliberately in this order:

  notes   Instant. No account, no OAuth, no file. The fastest path from "I signed
          up" to "the graph knows something about me", and it works for anyone.
  upload  Universal. A nurse, a teacher and a site manager have no API we can
          integrate with — they have documents. This is the connector that makes
          the product's claim to serve every profession true rather than
          aspirational, so it was built before GitHub rather than after.
  github  The strongest evidence available anywhere: commits are immutable and
          third-party resolvable, so everything it yields is Tier A.
  archive The general answer to "connect to anything". Every platform under
          GDPR, UK GDPR or CCPA owes you a machine-readable export on request,
          which makes an archive the one integration path that works for a
          platform nobody here has heard of. LinkedIn's shape is understood
          sheet by sheet; anything else is read as documents.

Adding a sixth is one file plus a registry row.
"""
from packages.ingest.connectors.base import (
    Connector,
    ConnectorError,
    Enumerated,
    NeedsCredentials,
)
from packages.ingest.connectors.archive import (
    ArchiveConnector,
    LinkedInExportConnector,
    SocialExportConnector,
)
from packages.ingest.connectors.github import GitHubConnector
from packages.ingest.connectors.notes import NotesConnector
from packages.ingest.connectors.upload import ResumeConnector, UploadConnector
from packages.ingest.connectors.website import WebsiteConnector

_CONNECTORS: dict[str, Connector] = {
    c.kind: c
    for c in (
        NotesConnector(), UploadConnector(), GitHubConnector(),
        LinkedInExportConnector(), ArchiveConnector(),
        ResumeConnector(), SocialExportConnector(), WebsiteConnector(),
    )
}


def get(kind: str) -> Connector:
    try:
        return _CONNECTORS[kind]
    except KeyError:
        raise ConnectorError(
            f"No connector for {kind!r}. Implemented: {sorted(_CONNECTORS)}. "
            "The source is in the registry but nothing reads from it yet."
        ) from None


def implemented() -> tuple[str, ...]:
    """Source kinds that can actually run. The UI greys out the rest rather than
    offering a button that fails."""
    return tuple(sorted(_CONNECTORS))


def is_implemented(kind: str) -> bool:
    return kind in _CONNECTORS


__all__ = [
    "Connector", "ConnectorError", "Enumerated", "NeedsCredentials",
    "ArchiveConnector", "GitHubConnector", "LinkedInExportConnector",
    "ResumeConnector", "SocialExportConnector", "WebsiteConnector",
    "NotesConnector", "UploadConnector",
    "get", "implemented", "is_implemented",
]
