"""Pasted notes — the zero-friction connector.

No account, no OAuth, no file picker. Someone signs up, describes something they
did, and the graph has evidence thirty seconds later. That matters more than it
sounds: every other connector asks the user to trust the product before it has
shown them anything.

The honesty is in the tier. A pasted note is Tier D — self-asserted — and Tier D
cannot raise measured mastery. So this connector cannot inflate a profile. What
it produces instead is a set of *claims*, each shown as unproven, each annotated
with which source would prove it. That is the mechanism that moves someone from
"I said I ran a campaign" to "Google Analytics says the campaign ran".
"""
from __future__ import annotations

import hashlib
import re

from packages.ingest.artifact import Artifact
from packages.ingest.connectors.base import Connector, ConnectorError, Enumerated
from packages.ingest.funnel import FilterPolicy

MIN_CHARS = 200
MAX_CHARS = 100_000

_WORD = re.compile(r"\b[\w'-]+\b")
_SENTENCE = re.compile(r"[.!?]+(?:\s|$)")
# A heading, a bullet, or a numbered step. Structure is weak evidence that
# someone organised a thought rather than typed a sentence about themselves.
_STRUCTURE = re.compile(r"^\s*(?:#{1,6}\s|\*\s|-\s|\d+[.)]\s)", re.MULTILINE)


class NotesConnector(Connector):
    kind = "notes"
    stores_body = True
    config_fields = ("title", "text")

    def filter_policy(self) -> FilterPolicy:
        """A note has one revision by construction.

        The default policy drops single-revision items because in a document
        store that means "created and never reopened". Here it means "the user
        deliberately typed this", which is the opposite signal, so the revision
        floor comes off. The size floor stays: two sentences is not a project.
        """
        return FilterPolicy(
            min_size_bytes=MIN_CHARS,
            min_revisions=1,
            require_authorship=False,
            allowed_mime_prefixes=("text/",),
        )

    def enumerate(self, config: dict) -> Enumerated:
        text = (config.get("text") or "").strip()
        title = (config.get("title") or "").strip()

        if len(text) < MIN_CHARS:
            raise ConnectorError(
                f"That is {len(text)} characters; at least {MIN_CHARS} are needed. "
                "Describe what you did, what you decided, and what came of it — "
                "a couple of paragraphs is plenty."
            )
        text = text[:MAX_CHARS]
        if not title:
            title = _infer_title(text)

        # Hashing the content means pasting the same note twice is a no-op
        # rather than a duplicate, without asking the user to manage ids.
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]

        artifact = Artifact(
            source_kind=self.kind,
            source_id=f"note:{digest}",
            title=title,
            mime_type="text/markdown",
            authored_by_user=True,
            collaborator_count=1,
            revision_count=1,
            # Deliberately unknown. The paste time is not the work time, and
            # recording it as one would be a small fabrication in the one place
            # this system cannot afford them. It would also break idempotency:
            # a clock reading in the content hash makes every re-paste look like
            # a change, which re-extracts and re-embeds text that never moved.
            # `artifact_index.enumerated_at` records when we first saw it, which
            # is the fact we actually have.
            first_touched_at=None,
            last_touched_at=None,
            size_bytes=len(text.encode()),
            signals=_signals(text),
        )
        result = Enumerated(account_label="typed in the browser")
        result.add(artifact, text)
        return result

    def fetch_body(self, artifact: Artifact, config: dict) -> str | None:
        # Stored at enumeration; the pipeline reads it from artifact_body.
        return None


def _infer_title(text: str) -> str:
    """First heading, else first line, else a generic label."""
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if len(stripped) >= 4:
            return stripped[:120]
    return "Untitled note"


def _signals(text: str) -> dict:
    """Deterministic facts about the note.

    Modest on purpose. These are measurements of the text, not of the work it
    describes — so they can ground "wrote a 900-word account" and nothing more.
    The claims inside the note stay unproven, which is the correct outcome.
    """
    words = _WORD.findall(text)
    sentences = [s for s in _SENTENCE.split(text) if s.strip()]
    return {
        "word_count": len(words),
        "char_count": len(text),
        "line_count": text.count("\n") + 1,
        "sentence_count": len(sentences),
        "structured_blocks": len(_STRUCTURE.findall(text)),
        "self_reported": True,
        # The person typed this and pressed a button. Triage treats that as
        # curation already done, rather than re-deciding whether to read it.
        "user_submitted": True,
    }
