"""Uploads — the connector that makes "every profession" true.

A nurse's ward-improvement writeup, a teacher's scheme of work, a site manager's
method statement, a student's lab report. None of these live in a system with an
API we can integrate against. They live in a file the person can hand us, and
that is the entire reason this was built before GitHub.

What makes an upload more than a fancier paste is **document metadata**. An
Office file carries, in `docProps/`, facts the author did not write and cannot
casually forge:

    cp:revision       how many times it was saved
    TotalTime         minutes spent editing, accumulated by Word itself
    dc:creator        who started it
    cp:lastModifiedBy who last touched it
    dcterms:created / dcterms:modified

Those are exactly the corroboration signals that separate Tier C from Tier D. A
document created and saved once in a single sitting by one person is Tier D — it
is indistinguishable from something typed to impress us, because it is. The same
document with fourteen revisions by two people over three weeks is Tier C, and
nothing about that judgement involves a model or the author's say-so.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from datetime import datetime
from html import unescape
from typing import Any
from xml.etree import ElementTree

from packages.ingest.artifact import Artifact
from packages.ingest.connectors.base import Connector, ConnectorError, Enumerated
from packages.ingest.funnel import FilterPolicy

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_TEXT_CHARS = 300_000

# Plain-text families we read directly. Deliberately generous: a lab report may
# be a .csv and a syllabus may be a .md.
TEXT_EXTENSIONS = {
    "txt", "md", "markdown", "rst", "csv", "tsv", "json", "yaml", "yml",
    "html", "htm", "xml", "log", "tex", "srt", "vtt", "org",
    "py", "js", "ts", "jsx", "tsx", "java", "go", "rb", "rs", "c", "h",
    "cpp", "cs", "php", "swift", "kt", "sql", "sh", "r", "m", "scala",
}
OFFICE_EXTENSIONS = {"docx", "pptx", "xlsx"}

MIME_BY_EXT = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "pdf": "application/pdf",
    "ipynb": "application/x-ipynb+json",
    "json": "application/json",
}

_WORD = re.compile(r"\b[\w'-]+\b")
_TAG = re.compile(r"<[^>]+>")


class UploadConnector(Connector):
    kind = "document_upload"
    stores_body = True
    config_fields = ("files",)

    def filter_policy(self) -> FilterPolicy:
        """Authorship is not assertable for an upload.

        `require_authorship` exists for sources that tell us who edited what.
        A file handed to us carries no such guarantee, so demanding one would
        drop everything. The size floor does the useful work here.
        """
        return FilterPolicy(
            min_size_bytes=256,
            min_revisions=1,
            require_authorship=False,
        )

    def enumerate(self, config: dict) -> Enumerated:
        files = config.get("files") or []
        if not files:
            raise ConnectorError("No files were received.")

        result = Enumerated(account_label=f"{len(files)} file(s)")
        for item in files:
            name = (item.get("filename") or "").strip() or "untitled"
            data: bytes = item.get("data") or b""

            if not data:
                result.notes.append(f"{name}: empty file, skipped.")
                continue
            if len(data) > MAX_FILE_BYTES:
                result.notes.append(
                    f"{name}: {len(data) // (1024 * 1024)} MB exceeds the "
                    f"{MAX_FILE_BYTES // (1024 * 1024)} MB limit, skipped."
                )
                continue

            try:
                artifact, body, note = self._read(name, data)
            except ConnectorError as exc:
                result.notes.append(f"{name}: {exc}")
                continue

            if note:
                result.notes.append(f"{name}: {note}")
            result.add(artifact, body)

        if not result.items:
            raise ConnectorError(
                "None of those files could be read. "
                + " ".join(result.notes[:3])
            )
        return result

    # --- reading -------------------------------------------------------------

    def _read(self, name: str, data: bytes) -> tuple[Artifact, str | None, str]:
        return read_file(name, data, self.kind)

    def fetch_body(self, artifact: Artifact, config: dict) -> str | None:
        return None  # stored at enumeration; there is nowhere to fetch it from


def read_file(name: str, data: bytes, source_kind: str) -> tuple[Artifact, str | None, str]:
    """Read one file into an Artifact. Shared with the archive connector.

    Module-level rather than a method because the archive connector reads the
    same formats out of a zip, and two copies of "how do we read a docx" is
    exactly how the tier logic ends up applying to one path and not the other.
    """
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    note = ""

    if ext in OFFICE_EXTENSIONS:
        text, meta = _read_office(name, data, ext)
    elif ext == "ipynb":
        text, meta = _read_notebook(data)
    elif ext == "pdf":
        text, meta, note = _read_pdf(data)
    elif ext in TEXT_EXTENSIONS or _looks_like_text(data):
        text, meta = _decode(data), {}
    else:
        raise ConnectorError(
            f"the .{ext or '?'} format cannot be read. Export it as PDF, "
            "DOCX, or plain text and try again."
        )

    text = (text or "")[:MAX_TEXT_CHARS]
    if len(text.strip()) < 40:
        raise ConnectorError("no readable text found inside.")

    artifact = Artifact(
        source_kind=source_kind,
        source_id=f"file:{name}",
        title=meta.get("title") or _title_from(name, text, ext),
        mime_type=MIME_BY_EXT.get(ext, "text/plain"),
        # The file itself cannot prove who wrote it. Left unknown rather
        # than assumed true — an assumption here would forge provenance.
        authored_by_user=None,
        collaborator_count=meta.get("collaborator_count"),
        revision_count=meta.get("revision_count"),
        first_touched_at=meta.get("created_at"),
        last_touched_at=meta.get("modified_at"),
        size_bytes=len(data),
        signals=_signals(text, data, meta),
    )
    return artifact, text, note


# --- Office Open XML ----------------------------------------------------------


def _read_office(name: str, data: bytes, ext: str) -> tuple[str, dict]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ConnectorError("the file is corrupt or not a real Office document.") from None

    with zf:
        meta = _office_metadata(zf)
        if ext == "docx":
            text = _xml_text(zf, ["word/document.xml"], "w:t", "w:p")
        elif ext == "pptx":
            names = sorted(
                n for n in zf.namelist()
                if n.startswith("ppt/slides/slide") and n.endswith(".xml")
            )
            text = _xml_text(zf, names, "a:t", "a:p")
        else:  # xlsx
            text = _xml_text(zf, ["xl/sharedStrings.xml"], "t", None)
    return text, meta


def _xml_text(
    zf: zipfile.ZipFile, parts: list[str], run_tag: str, para_tag: str | None
) -> str:
    """Pull visible text out of Office XML.

    Regex rather than a parser because we want the *text runs* in document
    order and nothing else — no styles, no revision marks, no comments. A DOM
    walk over these namespaces costs more code and gains nothing here.

    Paragraph breaks are injected as synthetic runs rather than substituted for
    newlines directly: the run regex only sees text INSIDE the run tags, so a
    newline written between them is dropped and the whole document arrives as
    one unreadable line. Making the break a run is what keeps its shape.
    """
    out: list[str] = []
    run_re = re.compile(rf"<{run_tag}[^>]*>(.*?)</{run_tag}>", re.DOTALL)
    for part in parts:
        try:
            raw = zf.read(part).decode("utf-8", "replace")
        except KeyError:
            continue
        if para_tag:
            raw = raw.replace(f"</{para_tag}>", f"<{run_tag}>\n</{run_tag}>")
        out.extend(unescape(m) for m in run_re.findall(raw))
        out.append("\n")
    return re.sub(r"\n{3,}", "\n\n", "".join(out)).strip()


def _office_metadata(zf: zipfile.ZipFile) -> dict[str, Any]:
    """The corroboration signals. This is the whole reason uploads beat pasting."""
    meta: dict[str, Any] = {}
    core = _parse_xml(zf, "docProps/core.xml")
    app = _parse_xml(zf, "docProps/app.xml")

    authors: set[str] = set()
    if core is not None:
        for el in core:
            tag = el.tag.rsplit("}", 1)[-1]
            value = (el.text or "").strip()
            if not value:
                continue
            if tag == "title":
                meta["title"] = value[:200]
            elif tag == "revision" and value.isdigit():
                meta["revision_count"] = int(value)
            elif tag in ("creator", "lastModifiedBy"):
                authors.add(value)
            elif tag == "created":
                meta["created_at"] = _parse_ts(value)
            elif tag == "modified":
                meta["modified_at"] = _parse_ts(value)

    if app is not None:
        for el in app:
            tag = el.tag.rsplit("}", 1)[-1]
            value = (el.text or "").strip()
            if tag == "TotalTime" and value.isdigit():
                meta["edit_minutes"] = int(value)
            elif tag == "Words" and value.isdigit():
                meta["declared_words"] = int(value)
            elif tag == "Revision" and value.isdigit():
                meta.setdefault("revision_count", int(value))
            elif tag == "Company" and value:
                meta["company"] = value[:120]

    # Two distinct names on a document means a second person handled it. That is
    # a fact the platform recorded, which is exactly what Tier C requires.
    if authors:
        meta["authors"] = sorted(authors)
        meta["collaborator_count"] = len(authors)
    return meta


def _parse_xml(zf: zipfile.ZipFile, part: str):
    try:
        return ElementTree.fromstring(zf.read(part))
    except (KeyError, ElementTree.ParseError):
        return None


def _parse_ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


# --- other formats ------------------------------------------------------------


def _read_notebook(data: bytes) -> tuple[str, dict]:
    try:
        nb = json.loads(_decode(data))
    except json.JSONDecodeError:
        raise ConnectorError("the notebook is not valid JSON.") from None

    cells = nb.get("cells") or []
    parts, code_cells, md_cells = [], 0, 0
    for cell in cells:
        source = cell.get("source")
        text = "".join(source) if isinstance(source, list) else str(source or "")
        if cell.get("cell_type") == "code":
            code_cells += 1
            parts.append(f"```\n{text}\n```")
        else:
            md_cells += 1
            parts.append(text)
    meta = {
        "notebook_cells": len(cells),
        "code_cells": code_cells,
        "markdown_cells": md_cells,
    }
    return "\n\n".join(parts), meta


def _read_pdf(data: bytes) -> tuple[str, dict, str]:
    """PDF via pypdf when it is installed.

    Kept optional rather than required: everything else here runs on the
    standard library, and a missing extractor should narrow what works, not
    stop the app from importing.
    """
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ConnectorError(
            "PDF reading needs pypdf (pip install pypdf). Paste the text or "
            "upload a DOCX in the meantime."
        ) from None

    try:
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "") for p in reader.pages]
    except Exception as exc:                       # pypdf raises many types
        raise ConnectorError(f"the PDF could not be parsed ({exc}).") from None

    text = "\n\n".join(pages).strip()
    meta: dict[str, Any] = {"page_count": len(pages)}
    info = getattr(reader, "metadata", None)
    if info:
        if info.get("/Title"):
            meta["title"] = str(info["/Title"])[:200]
        if info.get("/Author"):
            meta["authors"] = [str(info["/Author"])[:120]]
    note = ""
    if not text:
        note = "no extractable text — it is probably a scan. OCR it and re-upload."
    return text, meta, note


def _decode(data: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", "replace")


def _looks_like_text(data: bytes) -> bool:
    """Heuristic for extensionless files. A NUL byte settles it."""
    head = data[:2048]
    if b"\x00" in head:
        return False
    printable = sum(1 for b in head if 9 <= b <= 13 or 32 <= b <= 126 or b >= 128)
    return printable / max(1, len(head)) > 0.9


# Tabular formats whose first line is a header row, not a title. Taking the
# first line for these produced titles like "Company Name,Title,Description,
# Location,Started On,Finished On" — which is the column list, and reads as a
# bug to anyone who sees it on their profile.
_TABULAR = {"csv", "tsv"}


def _title_from(name: str, text: str, ext: str = "") -> str:
    stem = name.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip()
    if ext in _TABULAR:
        return stem[:120] or name
    for line in text.splitlines():
        candidate = _TAG.sub("", line).strip().lstrip("#").strip()
        if 4 <= len(candidate) <= 120:
            return candidate
    return stem[:120] or name


def _signals(text: str, data: bytes, meta: dict) -> dict:
    """Everything measurable about the file, with nothing inferred.

    `authors` and `edit_minutes` come from the document; word counts come from
    the text we extracted. No estimate is recorded as a measurement.
    """
    signals: dict[str, Any] = {
        "word_count": len(_WORD.findall(text)),
        "char_count": len(text),
        "file_bytes": len(data),
        # The person chose this file and uploaded it. Triage treats that as
        # curation already done rather than re-deciding whether to read it.
        "user_submitted": True,
    }
    for key in (
        "revision_count", "edit_minutes", "declared_words", "page_count",
        "notebook_cells", "code_cells", "markdown_cells", "company",
    ):
        if meta.get(key) is not None:
            signals[key] = meta[key]
    if meta.get("authors"):
        signals["authors"] = meta["authors"]
        signals["author_count"] = len(meta["authors"])
    return signals


class ResumeConnector(UploadConnector):
    """A résumé is a document, read the same way — but it is never anything but
    self-assertion, so it declares its own floor rather than inheriting the
    document ceiling and being lifted to Tier C by its own revision history."""

    kind = "resume_upload"

    def _read(self, name: str, data: bytes):
        artifact, text, note = read_file(name, data, self.kind)
        artifact.signals["self_reported"] = True
        return artifact, text, note
