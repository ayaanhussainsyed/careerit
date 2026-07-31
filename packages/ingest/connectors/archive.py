"""Data exports — the one integration that works for a platform we've never seen.

Every platform operating under GDPR, UK GDPR or CCPA owes you a machine-readable
copy of your data on request. That legal obligation is more reliable than any
API: it cannot be revoked by a partner-programme decision, it does not need an
OAuth app registered per platform, and it covers products that have no developer
API at all.

So the general answer to "connect to anything" is not a connector per platform.
It is: bring the export, and we read it.

Two levels of understanding:

  known     LinkedIn's archive has a documented shape, so each sheet is parsed
            into row-level artifacts with the right evidence kind and the right
            tier — one job per row, one recommendation per row.
  unknown   Anything else. Every readable document inside is ingested through
            the same reader the upload connector uses, and tiered on its own
            metadata. Google Takeout, Notion, Obsidian, Slack all land here.

## The rule that governs what is read

An allow-list, never a deny-list — the same reasoning that governs minor access.
Only sheets named in `LINKEDIN_SHEETS` are parsed; everything else in the archive
is skipped and *reported*.

That matters more here than anywhere else in the codebase, because a LinkedIn
archive contains `Connections.csv`, `Contacts.csv`, `messages.csv` and
`Invitations.csv` — the names, employers, email addresses and phone numbers of
everyone the user knows, plus their private correspondence. That is other
people's personal data. They did not consent to being in a career graph, the
user has no standing to hand it over for this purpose, and none of it evidences
a skill. "Everything the user has" stops firmly short of it.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Iterator

from packages.ingest.artifact import Artifact
from packages.ingest.connectors.base import Connector, ConnectorError, Enumerated
from packages.ingest.connectors.upload import read_file
from packages.ingest.funnel import FilterPolicy

MAX_ARCHIVE_BYTES = 200 * 1024 * 1024      # uncompressed, across all members
MAX_MEMBERS = 3_000
MAX_MEMBER_BYTES = 25 * 1024 * 1024
MIN_ROW_CHARS = 30                          # a row with nothing in it is not evidence

# Anything inside an archive that is never worth reading, whatever the platform.
_JUNK = re.compile(
    r"(^|/)(__MACOSX|\.DS_Store|Thumbs\.db|node_modules|\.git)(/|$)"
    r"|\.(png|jpe?g|gif|webp|svg|ico|mp4|mov|mp3|wav|zip|gz|tar|exe|dll|so|woff2?)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Sheet:
    """How to turn one CSV in a known export into artifacts.

    `tier` is a ceiling this connector declares for the sheet, and it can only
    ever weaken the source's — see `Artifact.declared_tier`. That is what lets a
    single upload contain both a job history you typed (D) and a colleague's
    written recommendation (B) without either contaminating the other.
    """

    filename: str
    tier: str
    evidence_kind: str
    title_cols: tuple[str, ...]
    body_cols: tuple[str, ...] = ()
    start_col: str | None = None
    end_col: str | None = None
    url_cols: tuple[str, ...] = ()
    why: str = ""
    third_party: bool = False
    # Joining title columns with a dash works for "Growth Manager — Northwind",
    # and produces "Rhea — Okafor — Head of Growth" for a recommendation, which
    # reads as a bug. A template lets a sheet say what its rows are called.
    title_fmt: str | None = None


# The allow-list. A LinkedIn archive contains far more than this; everything
# absent is skipped by construction rather than by a rule someone has to
# remember to add.
LINKEDIN_SHEETS: tuple[Sheet, ...] = (
    Sheet("Positions.csv", "d", "work_project",
          ("Title", "Company Name"), ("Description",), "Started On", "Finished On",
          why="A LinkedIn position you entered"),
    Sheet("Projects.csv", "d", "independent_project",
          ("Title",), ("Description",), "Started On", "Finished On",
          url_cols=("Url",), why="A LinkedIn project you entered"),
    Sheet("Honors.csv", "d", "competition",
          ("Title",), ("Description",), "Issued On",
          why="A LinkedIn honour you entered"),
    Sheet("Publications.csv", "d", "publication",
          ("Name",), ("Description",), "Published On",
          url_cols=("Url",), why="A LinkedIn publication you entered"),
    Sheet("Volunteering.csv", "d", "volunteering",
          ("Role", "Company Name"), ("Cause", "Description"), "Started On", "Finished On",
          why="A LinkedIn volunteering entry you made"),
    Sheet("Certifications.csv", "d", "certification",
          ("Name", "Authority"), (), "Started On", "Finished On",
          url_cols=("Url",), why="A LinkedIn certification you entered"),
    Sheet("Education.csv", "d", "coursework",
          ("School Name", "Degree Name"), ("Activities", "Notes"),
          "Start Date", "End Date", why="A LinkedIn education entry you made"),
    Sheet("Courses.csv", "d", "coursework",
          ("Name",), (), why="A LinkedIn course you entered"),
    # The only sheet in the archive that somebody else wrote. A written
    # recommendation is a third party's statement about the user, which is the
    # definition of Tier B — the same category as a reference letter.
    Sheet("Recommendations_Received.csv", "b", "work_project",
          ("First Name", "Last Name", "Job Title"), ("Text",), "Creation Date",
          third_party=True,
          title_fmt="Recommendation from {First Name} {Last Name}, {Job Title}",
          why="A recommendation written about you on LinkedIn"),
)

# Named so the reason for excluding them is on the record, and so a reviewer can
# see that the omission is deliberate rather than an oversight. `Skills.csv` and
# `Endorsement_Received_Info.csv` are excluded for a different reason from the
# rest: they are not private, they are simply not evidence. A skill you listed is
# a claim with nothing behind it, and an endorsement is one click by someone who
# may never have worked with you — extracting either would inflate a profile with
# exactly the unfalsifiable assertions this product exists to replace.
LINKEDIN_EXCLUDED = {
    "Connections.csv": "contains other people's names, employers and email addresses",
    "Contacts.csv": "contains other people's contact details",
    "messages.csv": "private correspondence, with other people in it",
    "Invitations.csv": "other people's names and messages",
    "Email Addresses.csv": "personal contact details, not evidence",
    "PhoneNumbers.csv": "personal contact details, not evidence",
    "Registration.csv": "account metadata, not evidence",
    "Ad_Targeting.csv": "advertising profile, not evidence",
    "Skills.csv": "a list of skills you typed, with nothing behind any of them",
    "Endorsement_Received_Info.csv": "one-click endorsements are not attestations",
    "Recommendations_Given.csv": "written by you, about someone else",
    "Job Applications.csv": "involves third parties, and applying is not evidence",
    "Saved Jobs.csv": "intent, not evidence",
}


class ArchiveConnector(Connector):
    """Base for export archives. `LinkedInExportConnector` adds sheet parsing."""

    kind = "archive_upload"
    stores_body = True
    config_fields = ("files",)
    sheets: tuple[Sheet, ...] = ()

    def filter_policy(self) -> FilterPolicy:
        # Same reasoning as a direct upload: an archive member carries no
        # authorship guarantee, and a row-level artifact has no revision count.
        return FilterPolicy(min_size_bytes=0, min_revisions=1, require_authorship=False)

    def enumerate(self, config: dict) -> Enumerated:
        files = config.get("files") or []
        if not files:
            raise ConnectorError("No archive was received.")

        result = Enumerated()
        for item in files:
            name = (item.get("filename") or "archive.zip").strip()
            data: bytes = item.get("data") or b""
            if not data:
                result.notes.append(f"{name}: empty file, skipped.")
                continue
            self._read_archive(name, data, result)

        if not result.items:
            raise ConnectorError(
                "Nothing readable was found in that archive. "
                + " ".join(result.notes[:3])
            )
        result.account_label = f"{len(result.items)} item(s) from an export"
        return result

    # --- the archive ---------------------------------------------------------

    def _read_archive(self, name: str, data: bytes, result: Enumerated) -> None:
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile:
            raise ConnectorError(
                f"{name} is not a readable .zip. Most exports arrive as one; if "
                "yours did not, upload the files directly instead."
            ) from None

        with zf:
            members = [m for m in zf.infolist() if not m.is_dir()]
            if len(members) > MAX_MEMBERS:
                result.notes.append(
                    f"Archive holds {len(members):,} files; reading the first "
                    f"{MAX_MEMBERS:,}."
                )
                members = members[:MAX_MEMBERS]

            # Guard against a zip bomb before decompressing anything.
            total = sum(m.file_size for m in members)
            if total > MAX_ARCHIVE_BYTES:
                raise ConnectorError(
                    f"{name} expands to {total // (1024 * 1024)} MB, over the "
                    f"{MAX_ARCHIVE_BYTES // (1024 * 1024)} MB limit."
                )

            by_sheet = {s.filename.lower(): s for s in self.sheets}
            skipped_private, skipped_other = [], 0

            for member in members:
                base = member.filename.rsplit("/", 1)[-1]
                if _JUNK.search(member.filename) or not base:
                    continue
                if member.file_size > MAX_MEMBER_BYTES:
                    result.notes.append(f"{base}: too large, skipped.")
                    continue

                excluded = LINKEDIN_EXCLUDED.get(base) if self.sheets else None
                if excluded:
                    skipped_private.append(f"{base} ({excluded})")
                    continue

                sheet = by_sheet.get(base.lower())
                try:
                    body = zf.read(member)
                except (KeyError, RuntimeError, zipfile.BadZipFile):
                    result.notes.append(f"{base}: could not be read from the archive.")
                    continue

                if sheet is not None:
                    made = self._rows(sheet, body, result)
                    if not made:
                        skipped_other += 1
                elif self.sheets:
                    # A known export, but a sheet we deliberately do not parse.
                    skipped_other += 1
                else:
                    self._document(base, member.filename, body, result, skipped_other)

            if skipped_private:
                result.notes.append(
                    "Not read, because it is other people's data or is not evidence: "
                    + "; ".join(skipped_private)
                )
            if skipped_other:
                result.notes.append(f"{skipped_other} other file(s) held nothing usable.")

    def _document(
        self, base: str, path: str, body: bytes, result: Enumerated, _n: int
    ) -> None:
        """Fallback for an unknown export: read it as a document."""
        try:
            artifact, text, note = read_file(base, body, self.kind)
        except ConnectorError:
            return                      # unreadable member — silently common in exports
        artifact.source_id = f"zip:{path}"
        if note:
            result.notes.append(f"{base}: {note}")
        result.add(artifact, text)

    # --- known sheets --------------------------------------------------------

    def _rows(self, sheet: Sheet, body: bytes, result: Enumerated) -> int:
        made = 0
        for row in _csv_rows(body, sheet):
            artifact = self._row_artifact(sheet, row)
            if artifact is None:
                continue
            result.add(artifact, _row_text(sheet, row))
            made += 1
        return made

    def _row_artifact(self, sheet: Sheet, row: dict[str, str]) -> Artifact | None:
        title = _row_title(sheet, row)
        text = _row_text(sheet, row)
        if not title or len(text) < MIN_ROW_CHARS:
            return None

        # Hashed on content so re-uploading an unchanged export is a no-op, and
        # editing an entry on LinkedIn produces a new artifact — which is right,
        # because it is a different claim.
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        url = next(
            (u for u in (_clean(row.get(c)) for c in sheet.url_cols) if u), None
        )

        signals: dict[str, Any] = {
            "word_count": len(re.findall(r"\b[\w'-]+\b", text)),
            "char_count": len(text),
            "sheet": sheet.filename,
            "user_submitted": True,
        }
        if sheet.third_party:
            # Who wrote it, and what they were. Not a measurement of the work —
            # a fact about who is vouching for it.
            author = " ".join(
                v for v in (_clean(row.get(c)) for c in ("First Name", "Last Name")) if v
            )
            if author:
                signals["written_by"] = author
            if _clean(row.get("Job Title")):
                signals["author_role"] = _clean(row.get("Job Title"))
        else:
            signals["self_reported"] = True
        if url:
            signals["url"] = url

        start = _date(row.get(sheet.start_col)) if sheet.start_col else None
        end = _date(row.get(sheet.end_col)) if sheet.end_col else None

        return Artifact(
            source_kind=self.kind,
            source_id=f"{sheet.filename}:{digest}",
            title=title[:200],
            external_url=url,
            mime_type="text/plain",
            authored_by_user=not sheet.third_party,
            first_touched_at=start,
            last_touched_at=end or start,
            size_bytes=len(text.encode()),
            # A recommendation is somebody else's system-recorded statement
            # about the user, which is the corroboration Tier B rests on.
            third_party_reviewed=sheet.third_party,
            declared_tier=sheet.tier,
            declared_reason=sheet.why,
            signals=signals,
            raw_ref={"sheet": sheet.filename},
        )

    def fetch_body(self, artifact: Artifact, config: dict) -> str | None:
        return None                     # captured at enumeration; nowhere to re-read


class LinkedInExportConnector(ArchiveConnector):
    kind = "linkedin_export"
    sheets = LINKEDIN_SHEETS


# --- parsing ------------------------------------------------------------------


def _csv_rows(body: bytes, sheet: Sheet) -> Iterator[dict[str, str]]:
    """Rows from a LinkedIn CSV, tolerating its preamble.

    Some sheets in the archive open with a note line before the header, so the
    header is located by looking for a column the sheet actually declares rather
    than by assuming it is line one.
    """
    text = body.decode("utf-8-sig", "replace")
    lines = text.splitlines()
    wanted = {c.lower() for c in sheet.title_cols}

    start = 0
    for i, line in enumerate(lines[:8]):
        cells = {c.strip().strip('"').lower() for c in line.split(",")}
        if cells & wanted:
            start = i
            break

    reader = csv.DictReader(io.StringIO("\n".join(lines[start:])))
    for row in reader:
        yield {k: v for k, v in row.items() if k}


def _row_title(sheet: Sheet, row: dict[str, str]) -> str:
    """What to call one row. A template when the sheet supplies one."""
    if sheet.title_fmt:
        filled = sheet.title_fmt
        for column in re.findall(r"\{([^}]+)\}", sheet.title_fmt):
            filled = filled.replace("{" + column + "}", _clean(row.get(column)))
        # Tidy up where a column was blank: ", " with nothing after it, and
        # doubled spaces from a missing middle name.
        return re.sub(r"\s+", " ", filled).strip().strip(",").strip()
    return " — ".join(
        v for v in (_clean(row.get(c)) for c in sheet.title_cols) if v
    )


def _row_text(sheet: Sheet, row: dict[str, str]) -> str:
    """The prose a row carries, title included so short entries still say something."""
    parts = [_clean(row.get(c)) for c in sheet.title_cols]
    parts += [_clean(row.get(c)) for c in sheet.body_cols]
    period = " to ".join(
        v for v in (_clean(row.get(sheet.start_col or "")),
                    _clean(row.get(sheet.end_col or ""))) if v
    )
    if period:
        parts.append(period)
    return "\n".join(p for p in parts if p).strip()


def _clean(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun",
     "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


def _date(value: str | None) -> datetime | None:
    """LinkedIn writes dates as 'Jan 2023', '2023', or '2026-04-02'."""
    raw = _clean(value)
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        pass
    match = re.match(r"^([A-Za-z]{3})[a-z]*\s+(\d{4})$", raw)
    if match:
        month = _MONTHS.get(match.group(1).lower())
        if month:
            return datetime(int(match.group(2)), month, 1)
    if re.fullmatch(r"\d{4}", raw):
        return datetime(int(raw), 1, 1)
    return None


# Filenames that only appear inside one platform's own export. Detection is by
# contents rather than by the name of the zip, for the reason the LinkedIn case
# already proved: people rename downloads, and getting this wrong is not
# cosmetic. A social archive filed as a generic one is read at Tier C — treated
# as a document with its own history — when every word in it is a caption the
# person wrote about themselves, which is Tier D and must never be citable.
SOCIAL_MARKERS: dict[str, tuple[str, ...]] = {
    "instagram": ("posts_1.json", "personal_information.json", "profile_photos.json",
                  "stories.json", "your_instagram_activity"),
    "x": ("tweets.js", "tweet.js", "account.js", "profile.js", "manifest.js"),
    "tiktok": ("user_data.json", "user_data_tiktok.json", "post.txt"),
    "reddit": ("subscribed_subreddits.csv", "post_headers.csv", "comment_headers.csv"),
    "facebook": ("your_posts_1.json", "profile_information.json"),
}


def looks_social(names: set[str]) -> str | None:
    """Which platform's export this is, or None.

    `names` is the set of bare filenames and path segments inside the archive.
    One marker is enough: these are distinctive filenames, not generic ones, and
    the cost of a miss is a caption promoted to evidence.
    """
    for platform, markers in SOCIAL_MARKERS.items():
        if any(marker in names for marker in markers):
            return platform
    return None


def archive_names(data: bytes) -> set[str]:
    """Bare filenames and path segments inside a zip, lower-cased."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            entries = zf.namelist()
    except (zipfile.BadZipFile, OSError):
        return set()
    return {
        part for entry in entries for part in entry.lower().split("/") if part
    }


def classify(datas: Iterable[bytes]) -> str:
    """Which connector should read these archives, decided by looking inside.

    Never by filename. People rename downloads, and both mistakes this prevents
    have happened: a LinkedIn archive filed as generic went on to tell the
    person to add LinkedIn, which they had just added; a social archive filed as
    generic is read at Tier C, which would let a caption somebody wrote about
    themselves be shown to a recruiter as checkable.
    """
    linkedin_sheets = {s.filename.lower() for s in LINKEDIN_SHEETS}
    for data in datas:
        names = archive_names(data)
        if not names:
            continue
        if len(names & linkedin_sheets) >= 2:
            return "linkedin_export"
        if looks_social(names):
            return "social_export"
    return "archive_upload"


class SocialExportConnector(ArchiveConnector):
    """Instagram, X, TikTok, Reddit — read from your own archive.

    There is no API that reads a private account, with or without the owner's
    permission: Instagram's Basic Display API was retired, X's read tiers are
    paid and app-scoped, and none of them offer "this user said yes" as a route.
    The export does, because it is not access to a platform — it is your data,
    which they owe you.

    Everything here is Tier D. A caption is something you wrote about yourself,
    and a follower count is a fact about other people. It colours the picture of
    who someone is; it proves nothing, and it is not allowed to.
    """

    kind = "social_export"

    def _document(self, base, path, body, result, _n):
        try:
            artifact, text, note = read_file(base, body, self.kind)
        except ConnectorError:
            return
        artifact.source_id = f"zip:{path}"
        artifact.declared_tier = "d"
        artifact.declared_reason = "A post or bio you wrote"
        artifact.signals["self_reported"] = True
        result.add(artifact, text)
