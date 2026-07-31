"""Documents handed to the chat mid-conversation.

A file dropped into the composer is **context for the turn, not evidence about
the person**, and almost everything in this module follows from holding that
line.

The distinction is the product. `packages.ingest` exists to decide how much a
source is worth: a commit with a history, a document with fourteen revisions by
two people, a colleague's written recommendation — each lands in a tier, and the
tier is what separates "you can prove this" from "you told us this". A PDF
arriving in a chat box has none of that. It is a person handing over a file
mid-sentence, which is a perfectly good thing to *reason over* — "here is the
job description, compare me against it" — and is not a claim anybody could
check. Writing it into the graph would launder a paste into a credential.

So: the text reaches the model, clearly fenced and clearly labelled as
unverified; it never reaches `evidence`; and the citation namespace it gets
(`doc:1`) is deliberately outside the graph's, so `packages.inference.quality`
counts a citation of it as a citation of something the answer was given rather
than something the graph proved. The route into the graph is unchanged and
stays where it belongs: Sources → upload, which runs triage, extraction and
tiering.

Reading is delegated wholesale to `packages.ingest.connectors.upload.read_file`.
Two implementations of "how do we get text out of a docx" is how a format ends
up supported in one path and not the other, and that file already handles PDFs,
Office XML, notebooks and the long tail of plain-text extensions.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from packages.graph.db import connect
from packages.ingest.connectors.base import ConnectorError
from packages.ingest.connectors.upload import read_file

logger = logging.getLogger(__name__)

#: Smaller than the 25 MB the ingestion path allows, on purpose. That limit is
#: sized for an archive somebody wants read properly, in the background, once.
#: This one is sized for a file somebody is waiting on with a question already
#: typed — anything larger is a Sources upload, and saying so is more useful
#: than a slow success.
MAX_BYTES = 10 * 1024 * 1024

#: What is kept in the row. Generous, because the row is what makes a thread
#: replayable and "what was it reading when it said that" answerable later.
MAX_STORED_CHARS = 40_000

#: What reaches the model, per document. Much smaller than what is stored: the
#: fact block has to hold the graph as well, and a document that crowds the
#: person's own evidence out of the prompt has inverted the point of the tab.
MAX_PROMPT_CHARS = 6_000

#: Documents per turn. Past this the question is a corpus, and a corpus belongs
#: in Sources where it gets tiered.
MAX_PER_TURN = 4


class AttachmentError(RuntimeError):
    """The file could not be used. The message is shown to the person verbatim."""


# --- what kind of document is this -------------------------------------------
#
# Only as precise as it needs to be. The kind does two jobs — it routes (a
# pasted job description means the question is about a target, whatever the
# sentence around it says) and it labels the fenced block in the prompt. Neither
# job wants a classifier; both want a signal that is right most of the time and
# obviously wrong when it is wrong.

_JD_SIGNALS = (
    r"\bresponsibilit(?:y|ies)\b",
    r"\brequirements?\b",
    r"\bqualifications?\b",
    r"\bwhat you(?:'ll| will) (?:do|bring|need)\b",
    r"\bwe(?:'re| are) looking for\b",
    r"\babout (?:the|this) role\b",
    r"\bnice[- ]to[- ]haves?\b",
    r"\bmust[- ]haves?\b",
    r"\byears? of experience\b",
    r"\bbenefits\b",
    r"\bequal opportunity\b",
    r"\bapply\b.{0,40}\b(?:today|now|here)\b",
    r"\b(?:salary|compensation) range\b",
)

_RESUME_SIGNALS = (
    r"\bwork experience\b",
    r"\bprofessional (?:experience|summary)\b",
    r"\beducation\b",
    r"\breferences available\b",
    r"\bcurriculum vitae\b",
    r"\bcareer (?:summary|objective)\b",
    r"\bskills?\s*[:\n]",
)

_JD_RE = tuple(re.compile(p, re.I) for p in _JD_SIGNALS)
_RESUME_RE = tuple(re.compile(p, re.I) for p in _RESUME_SIGNALS)

#: How many independent signals before a guess is made. Two, because any one of
#: these appears in ordinary prose and three would miss the terse postings that
#: are nothing but a bulleted requirements list.
_KIND_FLOOR = 2

KIND_LABELS = {
    "job_description": "job description",
    "resume": "résumé or CV",
    "document": "document",
}


def classify_kind(text: str, filename: str = "") -> str:
    """`job_description` | `resume` | `document`. Never raises, never guesses hard."""
    head = (text or "")[:8_000]
    name = (filename or "").lower()

    jd = sum(1 for p in _JD_RE if p.search(head))
    cv = sum(1 for p in _RESUME_RE if p.search(head))

    # The filename is a weak vote, not a decision. People do name the file
    # `jd.pdf` and `Ayaan_Resume_2026.pdf`, and when they do it is worth exactly
    # one signal — a document called `resume-feedback.docx` is not a résumé.
    if re.search(r"\b(?:jd|job[-_ ]?(?:desc|description|spec)|posting|vacancy)\b", name):
        jd += 1
    if re.search(r"\b(?:cv|r[eé]sum[eé])\b", name):
        cv += 1

    if jd >= _KIND_FLOOR and jd > cv:
        return "job_description"
    if cv >= _KIND_FLOOR and cv > jd:
        return "resume"
    return "document"


# --- reading ------------------------------------------------------------------


@dataclass
class Attachment:
    """One document, read. Not yet stored, and never evidence."""

    filename: str
    mime_type: str
    body: str
    bytes: int
    kind: str = "document"
    note: str = ""
    meta: dict = field(default_factory=dict)
    id: str = ""
    #: The turn this was sent with. Empty until `bind` runs, and the only thing
    #: that lets a reload draw a document under the message it was attached to
    #: rather than in a pile at the top of the thread.
    message_id: str = ""

    @property
    def chars(self) -> int:
        return len(self.body)

    @property
    def kind_label(self) -> str:
        return KIND_LABELS.get(self.kind, self.kind)

    def preview(self, limit: int = 220) -> str:
        text = " ".join((self.body or "").split())
        return text if len(text) <= limit else text[: limit - 1] + "…"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "message_id": self.message_id,
            "filename": self.filename,
            "mime_type": self.mime_type,
            "bytes": self.bytes,
            "chars": self.chars,
            "kind": self.kind,
            "kind_label": self.kind_label,
            "note": self.note,
            "preview": self.preview(),
        }


def read(filename: str, data: bytes) -> Attachment:
    """Extract text from one uploaded file, or say why it could not be.

    Every error path raises `AttachmentError` with a sentence written for the
    person holding the file, because that is the only audience this failure has.
    """
    name = (filename or "").strip() or "untitled"
    if not data:
        raise AttachmentError(f"{name} is empty.")
    if len(data) > MAX_BYTES:
        raise AttachmentError(
            f"{name} is {len(data) // (1024 * 1024)} MB. The chat takes files up to "
            f"{MAX_BYTES // (1024 * 1024)} MB — anything bigger belongs in Sources, "
            f"where it gets read properly and tiered."
        )

    try:
        artifact, text, note = read_file(name, data, "chat_attachment")
    except ConnectorError as exc:
        raise AttachmentError(f"{name}: {exc}") from None
    except Exception as exc:  # noqa: BLE001 - a bad file must not 500 the composer
        logger.exception("attachment read failed for %s", name)
        raise AttachmentError(f"{name} could not be read ({exc}).") from None

    body = (text or "").strip()[:MAX_STORED_CHARS]
    if len(body) < 40:
        raise AttachmentError(f"{name} had no readable text in it.")

    return Attachment(
        filename=name,
        mime_type=artifact.mime_type or "text/plain",
        body=body,
        bytes=len(data),
        kind=classify_kind(body, name),
        note=note or "",
        # Only the measured facts, and only the ones that mean something in a
        # conversation. Provenance signals (revision counts, authorship) are
        # deliberately dropped: they exist to justify a tier, this has no tier,
        # and carrying them would invite someone to use them for one.
        meta={
            k: v for k, v in (artifact.signals or {}).items()
            if k in ("word_count", "char_count", "page_count", "file_bytes")
        },
    )


# --- storage ------------------------------------------------------------------
#
# Every statement filters on `tenant_id` explicitly. RLS is advisory here — the
# app connects through the pooler as a superuser and bypasses it — so the tenant
# predicate in the SQL is the isolation boundary, not a belt to its braces.


def save(tenant_id: str, attachment: Attachment, *, thread_id: str | None = None) -> Attachment:
    """Persist one read document. `thread_id` is usually unknown at this point."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            insert into inference_attachment
                (tenant_id, thread_id, filename, mime_type, bytes, chars, body, meta)
            values (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            returning id::text
            """,
            (
                tenant_id, thread_id or None, attachment.filename,
                attachment.mime_type, attachment.bytes, attachment.chars,
                attachment.body, json.dumps({**attachment.meta, "kind": attachment.kind}),
            ),
        )
        attachment.id = cur.fetchone()["id"]
    return attachment


def load(tenant_id: str, ids: list[str]) -> list[Attachment]:
    """The documents named by `ids`, in the order given, skipping anything absent.

    Order is restored in Python rather than asked of Postgres. The ids come from
    the browser in the order the person attached them, `= any(...)` returns rows
    in whatever order it likes, and the numbering in the prompt (`doc:1`,
    `doc:2`) has to match the chips on screen or a citation points at the wrong
    file.
    """
    wanted = [i for i in (ids or []) if i]
    if not wanted:
        return []
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            select id::text, filename, mime_type, bytes, chars, body, meta
            from inference_attachment
            where tenant_id = %s and id::text = any(%s)
            """,
            (tenant_id, wanted),
        )
        rows = {r["id"]: r for r in cur.fetchall()}
    return [_shape(rows[i]) for i in wanted if i in rows][:MAX_PER_TURN]


def bind(tenant_id: str, ids: list[str], *, thread_id: str, message_id: str | None = None) -> None:
    """Attach uploaded documents to the turn that used them.

    Uploads arrive before the question is sent, so they land with no thread. This
    is what makes them part of a conversation, and it is what stops the orphan
    sweep from collecting them.
    """
    wanted = [i for i in (ids or []) if i]
    if not wanted:
        return
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            update inference_attachment
               set thread_id  = %s,
                   message_id = coalesce(%s, message_id)
             where tenant_id = %s and id::text = any(%s)
            """,
            (thread_id, message_id, tenant_id, wanted),
        )


def for_thread(tenant_id: str, thread_id: str) -> list[Attachment]:
    """Everything ever attached to a thread — what a reload restores."""
    with connect(read_only=True) as conn, conn.cursor() as cur:
        cur.execute(
            """
            select id::text, message_id::text, filename, mime_type, bytes, chars,
                   body, meta
            from inference_attachment
            where tenant_id = %s and thread_id = %s
            order by at asc
            """,
            (tenant_id, thread_id),
        )
        return [_shape(r) for r in cur.fetchall()]


def sweep_orphans(*, older_than_hours: int = 24) -> int:
    """Delete uploads that were never sent with a question.

    A file picked and then abandoned is a file the person did not choose to hand
    over. Keeping it because the insert already happened is the sort of default
    that turns into a data-retention question later, so it does not survive the
    day.
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "delete from inference_attachment "
            "where thread_id is null and at < now() - make_interval(hours => %s)",
            (older_than_hours,),
        )
        return cur.rowcount


def _shape(row: dict[str, Any]) -> Attachment:
    meta = dict(row.get("meta") or {})
    kind = meta.pop("kind", None) or "document"
    return Attachment(
        id=row["id"],
        message_id=row.get("message_id") or "",
        filename=row["filename"],
        mime_type=row["mime_type"],
        body=row.get("body") or "",
        bytes=int(row.get("bytes") or 0),
        kind=kind,
        meta=meta,
    )


# --- what the model sees ------------------------------------------------------


def hints(attachments: list[Attachment]) -> tuple[str, ...]:
    """The document kinds present, for the router. Deduplicated, order-preserving."""
    out: list[str] = []
    for a in attachments:
        if a.kind not in out:
            out.append(a.kind)
    return tuple(out)


def as_prompt(attachments: list[Attachment]) -> str:
    """The fenced block that goes into the fact block, or empty.

    Three things are load-bearing about the wording and none are decoration:

      the fence      A document contains sentences in the imperative ("you will
                     own the platform roadmap") and a model reading unfenced
                     text cannot reliably tell an instruction it was given from
                     one it is quoting. The delimiter is what makes the boundary
                     syntactic rather than a matter of interpretation.

      the label      Named as supplied-by-the-person and explicitly not part of
                     the graph, immediately before the text rather than in a
                     preamble somewhere above it. A caveat separated from its
                     subject by two thousand tokens is a caveat that will be
                     read once.

      the rule       Stated as a prohibition on *crediting*, which is the only
                     thing that could actually go wrong here. Everything else a
                     document might cause — quoting it, comparing against it,
                     extracting requirements from it — is the reason it was
                     attached.
    """
    if not attachments:
        return ""

    lines = [
        "ATTACHED BY THE PERSON, IN THIS CONVERSATION. Not part of their graph, "
        "not evidence, not checked by anyone. You may quote it, summarise it and "
        "compare against it. You may NOT credit them with a skill because it "
        "appears here — a document they handed over is their word, and their word "
        "is not proof.",
        "",
    ]
    for i, a in enumerate(attachments[:MAX_PER_TURN], start=1):
        text = a.body[:MAX_PROMPT_CHARS]
        truncated = len(a.body) > MAX_PROMPT_CHARS
        lines.append(
            f"[[doc:{i}]] {a.filename} · {a.kind_label} · {a.chars:,} characters"
            + (f" (first {MAX_PROMPT_CHARS:,} shown)" if truncated else "")
        )
        lines.append("<<<document")
        lines.append(text)
        lines.append("document>>>")
        lines.append("")
    return "\n".join(lines).strip()


def keys(attachments: list[Attachment]) -> set[str]:
    """The citation keys the documents occupy — `doc:1`, `doc:2`, …

    Added to `allowed_keys` so citing a document is legal, and deliberately never
    added to `citable_keys`, which is the set that means "a stranger could check
    this". That is the whole reason the namespace is separate from the graph's.
    """
    return {f"doc:{i}" for i in range(1, min(len(attachments), MAX_PER_TURN) + 1)}
