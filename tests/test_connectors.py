"""Connectors, offline.

The tier tests are the important ones. Every claim this product makes about
non-technical evidence rests on one proposition: a self-authored document is
Tier C only when the platform corroborates it. These build real Office files
with real `docProps` and assert that the classifier reads them — because if it
does not, a nurse's genuine work is indistinguishable from something typed to
impress us, and the whole evidence model collapses to self-assertion.
"""
import io
import zipfile

import pytest

from packages.ingest.artifact import apply_tier
from packages.ingest.connectors import ConnectorError, get, implemented, is_implemented
from packages.ingest.connectors.notes import MIN_CHARS, NotesConnector
from packages.ingest.connectors.upload import UploadConnector

NOTE = """# Rebuilding the discharge checklist

I rewrote the ward discharge checklist after the audit. Ran two training sessions
with the nursing team and revised the form from their feedback.

## What changed
The medication handover section now has to be signed before discharge.
"""


def docx(*, revision=None, created=None, modified=None, authors=(), paragraphs=()):
    """A real Office Open XML file, built to order."""
    core = ['<?xml version="1.0"?>',
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"',
            ' xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/">']
    if revision is not None:
        core.append(f"<cp:revision>{revision}</cp:revision>")
    if created:
        core.append(f"<dcterms:created>{created}</dcterms:created>")
    if modified:
        core.append(f"<dcterms:modified>{modified}</dcterms:modified>")
    for i, name in enumerate(authors):
        tag = "dc:creator" if i == 0 else "cp:lastModifiedBy"
        core.append(f"<{tag}>{name}</{tag}>")
    core.append("</cp:coreProperties>")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("docProps/core.xml", "".join(core))
        z.writestr("word/document.xml", "".join(
            f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
        ))
    return buf.getvalue()


LONG_PARAGRAPHS = (
    "Ward discharge protocol",
    "I rewrote the discharge checklist after the audit found gaps in the "
    "medication handover between the day and night teams.",
    "Each patient assessment now feeds the care planning section directly.",
)


# --- registry ----------------------------------------------------------------


def test_only_built_connectors_report_as_implemented():
    assert set(implemented()) == {
        "notes", "document_upload", "resume_upload", "github", "personal_site",
        "linkedin_export", "archive_upload", "social_export",
    }
    assert is_implemented("notes")
    assert not is_implemented("slack"), "a catalogued source is not a built one"


def test_unknown_connector_names_what_exists():
    with pytest.raises(Exception) as exc:
        get("dropbox")
    assert "Implemented" in str(exc.value)


# --- notes -------------------------------------------------------------------


def test_notes_produces_one_artifact():
    result = NotesConnector().enumerate({"text": NOTE})
    assert len(result.items) == 1
    artifact, body = result.items[0]
    assert body == NOTE.strip()[:100_000]
    assert artifact.title == "Rebuilding the discharge checklist"


def test_notes_refuses_something_too_short_and_says_why():
    with pytest.raises(ConnectorError) as exc:
        NotesConnector().enumerate({"text": "did some stuff"})
    assert str(MIN_CHARS) in str(exc.value)


def test_notes_are_always_tier_d():
    """A pasted note is self-assertion. Nothing about it can lift that."""
    artifact = apply_tier(NotesConnector().enumerate({"text": NOTE}).artifacts[0])
    assert artifact.tier == "d"


def test_the_same_note_twice_is_the_same_artifact():
    """Idempotency starts here: the id is the content, so a re-paste is a no-op."""
    first = NotesConnector().enumerate({"text": NOTE}).artifacts[0]
    second = NotesConnector().enumerate({"text": NOTE}).artifacts[0]
    assert first.source_id == second.source_id
    assert first.content_hash() == second.content_hash()


def test_a_note_carries_no_timestamp():
    """The paste time is not the work time.

    Recording one as the other would be a small fabrication, and it would also
    put a clock reading inside the content hash — which makes every re-paste
    look like a change and re-embeds text that never moved.
    """
    artifact = NotesConnector().enumerate({"text": NOTE}).artifacts[0]
    assert artifact.first_touched_at is None
    assert artifact.last_touched_at is None


def test_notes_survive_their_own_filter_policy():
    """A note has exactly one revision. The default policy drops that; this one
    must not, or the connector produces nothing it can ever ingest."""
    from packages.ingest.funnel import filter_reason

    connector = NotesConnector()
    artifact = connector.enumerate({"text": NOTE}).artifacts[0]
    assert filter_reason(artifact, connector.filter_policy()) is None


# --- uploads: the tier decision ----------------------------------------------


def test_corroborated_document_reaches_tier_c():
    data = docx(revision=14, created="2026-03-02T09:00:00Z",
                modified="2026-03-21T17:30:00Z",
                authors=("A Hussain", "R Okafor"), paragraphs=LONG_PARAGRAPHS)
    artifact = apply_tier(
        UploadConnector().enumerate({"files": [{"filename": "p.docx", "data": data}]}).artifacts[0]
    )
    assert artifact.tier == "c"
    assert "2 collaborators" in artifact.tier_rationale
    assert "14 revisions" in artifact.tier_rationale


def test_single_sitting_document_stays_tier_d():
    """Identical text, no corroboration. This is the case that must not pass."""
    data = docx(revision=1, created="2026-03-02T09:00:00Z",
                modified="2026-03-02T09:20:00Z",
                authors=("A Hussain",), paragraphs=LONG_PARAGRAPHS)
    artifact = apply_tier(
        UploadConnector().enumerate({"files": [{"filename": "p.docx", "data": data}]}).artifacts[0]
    )
    assert artifact.tier == "d"
    assert "no corroboration" in artifact.tier_rationale


def test_a_document_with_no_metadata_is_tier_d():
    data = docx(paragraphs=LONG_PARAGRAPHS)
    artifact = apply_tier(
        UploadConnector().enumerate({"files": [{"filename": "p.docx", "data": data}]}).artifacts[0]
    )
    assert artifact.tier == "d"


def test_upload_never_asserts_authorship():
    """A file cannot prove who wrote it, so the flag stays unknown.

    Defaulting it to True would forge provenance, which is the one thing this
    system is built not to do.
    """
    data = docx(revision=9, authors=("A Hussain", "R Okafor"), paragraphs=LONG_PARAGRAPHS)
    artifact = UploadConnector().enumerate(
        {"files": [{"filename": "p.docx", "data": data}]}
    ).artifacts[0]
    assert artifact.authored_by_user is None


def test_docx_text_keeps_its_paragraphs():
    """Office XML puts paragraph breaks between text runs, not inside them, so a
    naive extractor returns the whole document as one unreadable line."""
    data = docx(paragraphs=LONG_PARAGRAPHS)
    _, body = UploadConnector().enumerate(
        {"files": [{"filename": "p.docx", "data": data}]}
    ).items[0]
    assert body.splitlines() == list(LONG_PARAGRAPHS)


def test_office_metadata_lands_in_signals():
    data = docx(revision=14, authors=("A Hussain", "R Okafor"), paragraphs=LONG_PARAGRAPHS)
    artifact = UploadConnector().enumerate(
        {"files": [{"filename": "p.docx", "data": data}]}
    ).artifacts[0]
    assert artifact.signals["revision_count"] == 14
    assert artifact.signals["author_count"] == 2
    assert artifact.signals["user_submitted"] is True


# --- uploads: other formats and failure -------------------------------------


def test_plain_text_and_markdown_are_read():
    result = UploadConnector().enumerate({"files": [
        {"filename": "plan.md", "data": b"# Year 9 forces\n\nThree-week unit on "
                                        b"forces and motion with an assessed write-up."},
    ]})
    assert result.artifacts[0].title == "Year 9 forces"


def test_a_notebook_is_read_as_cells():
    nb = b'{"cells":[{"cell_type":"markdown","source":["# Retention analysis\\n"]},' \
         b'{"cell_type":"code","source":["import pandas as pd\\n","df.groupby(1)\\n"]}]}'
    artifact, body = UploadConnector().enumerate(
        {"files": [{"filename": "a.ipynb", "data": nb}]}
    ).items[0]
    assert artifact.signals["code_cells"] == 1
    assert "import pandas" in body


def test_an_unreadable_format_is_reported_not_swallowed():
    with pytest.raises(ConnectorError) as exc:
        UploadConnector().enumerate({"files": [
            {"filename": "photo.heic", "data": b"\x00\x01binary"},
        ]})
    assert "heic" in str(exc.value)


def test_one_bad_file_does_not_lose_the_batch():
    result = UploadConnector().enumerate({"files": [
        {"filename": "photo.heic", "data": b"\x00\x01binary"},
        {"filename": "notes.md", "data": b"# Real work\n\nA description long enough "
                                         b"to clear the minimum for a document."},
    ]})
    assert len(result.items) == 1
    assert any("heic" in n for n in result.notes), "the skip must be reported"


def test_a_corrupt_office_file_is_named_in_the_note():
    result = UploadConnector().enumerate({"files": [
        {"filename": "broken.docx", "data": b"not a zip at all"},
        {"filename": "ok.txt", "data": b"A description long enough to clear the "
                                       b"minimum length for an uploaded document."},
    ]})
    assert any("broken.docx" in n for n in result.notes)


# --- github: parsing, no network ---------------------------------------------


def test_github_body_is_bounded_by_construction():
    """`fetch_body` assembles a README, a file tree and manifests — never source.

    Shipping the code would blow the context window and add little, since every
    measurable fact already arrived as a signal at enumeration.
    """
    from packages.ingest.connectors.github import MAX_README_CHARS, MAX_TREE_PATHS

    assert MAX_TREE_PATHS <= 1000
    assert MAX_README_CHARS <= 50_000


def test_github_requires_a_username():
    from packages.ingest.connectors.github import GitHubConnector

    with pytest.raises(ConnectorError):
        GitHubConnector().enumerate({"username": "  "})


def test_a_csv_title_is_the_filename_not_the_header_row():
    """The first line of a spreadsheet is column names, not a title.

    Found while checking whether a LinkedIn data export would work: a
    Positions.csv came back titled "Company Name,Title,Description,Location,
    Started On,Finished On", which is the column list and reads as a bug to
    anyone who sees it on their own profile.
    """
    csv = (b"Company Name,Title,Description,Started On\n"
           b"Northwind Retail,Growth Marketing Manager,Owned the checkout funnel "
           b"and ran split tests on the payment step.,Jan 2023\n")
    artifact = UploadConnector().enumerate(
        {"files": [{"filename": "Positions.csv", "data": csv}]}
    ).artifacts[0]
    assert artifact.title == "Positions"
    assert "," not in artifact.title


def test_a_markdown_title_still_comes_from_the_content():
    """The tabular rule must not swallow the case it was carved out of."""
    md = (b"# Ward discharge protocol\n\nRewrote the checklist after the audit "
          b"found gaps in the medication handover between teams.")
    artifact = UploadConnector().enumerate(
        {"files": [{"filename": "untitled-1.md", "data": md}]}
    ).artifacts[0]
    assert artifact.title == "Ward discharge protocol"


# --- reading a source again --------------------------------------------------


class TestRefreshConfig:
    """A profile has to keep up with the person, and the two live sources are
    the ones that can be gone back to."""

    def test_github_is_re_read_from_the_stored_username(self):
        config = get("github").refresh_config({"account_label": "@ayaan"})
        assert config == {"username": "ayaan"}

    def test_a_refresh_never_carries_a_token(self):
        """It was used for one request and discarded on purpose. An anonymous
        refresh reads less and says so; a stored token would need a vault."""
        config = get("github").refresh_config({"account_label": "@ayaan"})
        assert "token" not in config

    def test_a_website_is_re_read_from_its_origin(self):
        """The front door, not whatever page they happened to paste from — a
        site that has grown a /writing section since should be crawled fresh."""
        assert get("personal_site").refresh_config(
            {"account_label": "ayaan.dev"}
        ) == {"url": "ayaan.dev"}

    @pytest.mark.parametrize("kind", [
        "notes", "resume_upload", "document_upload",
        "linkedin_export", "archive_upload", "social_export",
    ])
    def test_an_upload_cannot_be_re_read_on_its_own(self, kind):
        """Absent by design, not by omission: there is no address to go back to.
        Saying so beats a button that appears to work and does nothing."""
        assert get(kind).refresh_config({"account_label": "whatever"}) is None

    def test_a_connection_with_no_label_is_not_refreshable(self):
        assert get("github").refresh_config({}) is None
        assert get("personal_site").refresh_config({"account_label": ""}) is None
