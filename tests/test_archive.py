"""Export archives, offline.

The privacy tests are the ones that matter. A LinkedIn archive contains the
names, employers, email addresses and phone numbers of everyone the user knows,
plus their private messages. "We want the user's entire data" has to stop
firmly short of other people's — they never agreed to be in a career graph, the
user has no standing to hand it over for this purpose, and none of it evidences
a skill anyway.

The second group covers the tier split. One upload containing both a job history
the user typed and a colleague's written recommendation must not let either
contaminate the other, and a connector must never be able to promote its own
output above what its source is allowed to yield.
"""
import io
import zipfile

import pytest

from packages.ingest.artifact import Artifact, apply_tier, classify_tier
from packages.ingest.connectors import get
from packages.ingest.connectors.archive import (
    LINKEDIN_EXCLUDED,
    LINKEDIN_SHEETS,
    ArchiveConnector,
    LinkedInExportConnector,
    classify,
)
from packages.ingest.connectors.base import ConnectorError
from packages.ingest.registry import get as get_source

POSITIONS = '''Company Name,Title,Description,Location,Started On,Finished On
Northwind Retail,Growth Marketing Manager,"Owned the checkout funnel. Designed and ran split tests on the payment step and built the segment dashboards.",London,Jan 2023,Mar 2026
Bright Analytics,Marketing Analyst,"Ran cohort analysis on retention and built the campaign reporting pipeline.",London,Jun 2021,Dec 2022
'''

RECOMMENDATION = '''First Name,Last Name,Company,Job Title,Text,Creation Date,Status
Rhea,Okafor,Northwind Retail,Head of Growth,"Ayaan led our checkout rework end to end. He designed the split tests and taught the support team the new flow himself.",2026-04-02,VISIBLE
'''

# Every one of these is either somebody else's personal data or a claim with
# nothing behind it. None may ever become an artifact.
PRIVATE = {
    "Connections.csv": "First Name,Last Name,Email Address,Company,Position\n"
                       "Jane,Doe,jane.doe@corp.example,Corp Ltd,CTO\n"
                       "Sam,Patel,sam@other.example,Other Inc,Director\n",
    "Contacts.csv": "First Name,Last Name,Emails,PhoneNumbers\n"
                    "Jane,Doe,jane.doe@corp.example,+447700900123\n",
    "messages.csv": "CONVERSATION ID,FROM,TO,CONTENT\n"
                    "1,Jane Doe,Ayaan,thanks for thursday - the offer is 95k\n",
    "Invitations.csv": "From,To,Message\nJane Doe,Ayaan,lets connect\n",
    "Email Addresses.csv": "Email Address,Confirmed,Primary\nayaan@x.example,Yes,Yes\n",
    "PhoneNumbers.csv": "Extension,Number,Type\n,+447700900999,MOBILE\n",
    "Skills.csv": "Name\nLeadership\nSynergy\nStrategic Thinking\n",
    "Endorsement_Received_Info.csv": "Endorsement Date,Skill Name,Endorser First Name\n"
                                     "2026-01-01,Leadership,Bob\n",
}


def archive(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buf.getvalue()


def linkedin(**extra) -> bytes:
    return archive({
        "Positions.csv": POSITIONS,
        "Recommendations_Received.csv": RECOMMENDATION,
        **PRIVATE, **extra,
    })


def enumerate_linkedin(data: bytes | None = None):
    return LinkedInExportConnector().enumerate(
        {"files": [{"filename": "Basic_LinkedInDataExport.zip",
                    "data": data if data is not None else linkedin()}]}
    )


# --- privacy: the part that must never regress -------------------------------


def test_other_peoples_data_never_becomes_an_artifact():
    result = enumerate_linkedin()
    blob = " ".join(
        f"{a.title} {a.signals} {a.source_id} {body}" for a, body in result.items
    ).lower()

    for leak in ("jane", "doe", "sam", "patel", "corp.example", "other.example",
                 "+4477009001", "+4477009009", "thursday", "95k"):
        assert leak not in blob, f"{leak!r} from a private sheet reached an artifact"


def test_private_sheets_are_skipped_with_a_stated_reason():
    """Silently dropping them would be safe but unexplainable. The user is told."""
    result = enumerate_linkedin()
    notes = " ".join(result.notes)
    for sheet in ("Connections.csv", "messages.csv", "Email Addresses.csv"):
        assert sheet in notes, f"{sheet} was skipped without saying so"
    assert "other people" in notes.lower()


def test_reading_is_an_allow_list_not_a_deny_list():
    """A sheet LinkedIn adds next year is unread until someone opts it in.

    A deny-list would mean every new sheet in every future archive format is
    ingested by default — which is how a connector ends up quietly holding
    somebody's message history.
    """
    result = enumerate_linkedin(archive({
        "Positions.csv": POSITIONS,
        "Some_New_Sheet_LinkedIn_Added.csv": "Secret,Value\nfoo,bar\n",
        **PRIVATE,
    }))
    blob = " ".join(f"{a.title} {b}" for a, b in result.items).lower()
    assert "secret" not in blob and "foo" not in blob


def test_skills_and_endorsements_are_excluded_as_evidence():
    """Excluded for a different reason from the private sheets: not secret, just
    worthless. A skill you typed and a one-click endorsement are exactly the
    unfalsifiable claims this product exists to replace."""
    assert "Skills.csv" in LINKEDIN_EXCLUDED
    assert "Endorsement_Received_Info.csv" in LINKEDIN_EXCLUDED
    blob = " ".join(a.title for a, _ in enumerate_linkedin().items).lower()
    assert "synergy" not in blob


def test_no_excluded_sheet_is_also_a_parsed_sheet():
    """The two tables must not disagree about a file."""
    parsed = {s.filename for s in LINKEDIN_SHEETS}
    assert not (parsed & set(LINKEDIN_EXCLUDED)), "a sheet is both parsed and excluded"


# --- the tier split ----------------------------------------------------------


def test_positions_are_tier_d_and_recommendations_are_tier_b():
    """One upload, two provenances. Neither may contaminate the other."""
    by_title = {}
    for artifact, _ in enumerate_linkedin().items:
        apply_tier(artifact)
        by_title[artifact.title] = artifact

    position = next(a for t, a in by_title.items() if "Growth Marketing Manager" in t)
    assert position.tier == "d", "a job history you typed is self-assertion"
    assert "self-reported" in position.tier_rationale

    recommendation = next(a for t, a in by_title.items() if t.startswith("Recommendation"))
    assert recommendation.tier == "b", "somebody else wrote this about you"
    assert "third party" in recommendation.tier_rationale


def test_a_declared_tier_can_only_weaken_never_promote():
    """The safety property behind `declared_tier`.

    A connector that could raise its own ceiling would undo the entire reason
    tiers are declared per source rather than per artifact.
    """
    # notes is a Tier D source; claiming Tier A must change nothing.
    promoted = Artifact(source_kind="notes", source_id="x", title="t",
                        declared_tier="a", signals={"self_reported": True})
    assert classify_tier(promoted)[0] == "d"

    # github is Tier A; declaring D must be honoured.
    demoted = Artifact(source_kind="github", source_id="o/r", title="r",
                       declared_tier="d")
    assert classify_tier(demoted)[0] == "d"


def test_an_invalid_declared_tier_is_rejected_not_ignored():
    bad = Artifact(source_kind="notes", source_id="x", title="t", declared_tier="z")
    with pytest.raises(ValueError, match="a/b/c/d"):
        classify_tier(bad)


def test_the_rationale_names_the_sheet_not_just_the_platform():
    """"A LinkedIn position you entered" explains the tier; "LinkedIn" does not."""
    artifact = next(
        a for a, _ in enumerate_linkedin().items if "Marketing Analyst" in a.title
    )
    apply_tier(artifact)
    assert "position you entered" in artifact.tier_rationale


# --- row-level artifacts -----------------------------------------------------


def test_each_row_is_its_own_artifact():
    """Two jobs are two pieces of work, with their own dates and descriptions."""
    titles = [a.title for a, _ in enumerate_linkedin().items]
    assert any("Growth Marketing Manager" in t for t in titles)
    assert any("Marketing Analyst" in t for t in titles)


def test_a_recommendation_is_titled_readably():
    """Joining the columns gives "Rhea — Okafor — Head of Growth", which reads
    as a bug to anyone who sees it on their own profile."""
    titles = [a.title for a, _ in enumerate_linkedin().items]
    assert "Recommendation from Rhea Okafor, Head of Growth" in titles


def test_a_recommendation_records_who_vouched():
    artifact = next(
        a for a, _ in enumerate_linkedin().items if a.title.startswith("Recommendation")
    )
    assert artifact.signals["written_by"] == "Rhea Okafor"
    assert artifact.signals["author_role"] == "Head of Growth"
    assert artifact.third_party_reviewed is True
    assert "self_reported" not in artifact.signals


def test_dates_are_parsed_from_linkedins_formats():
    artifact = next(
        a for a, _ in enumerate_linkedin().items if "Growth Marketing Manager" in a.title
    )
    assert artifact.first_touched_at.year == 2023
    assert artifact.first_touched_at.month == 1
    assert artifact.last_touched_at.year == 2026


def test_re_uploading_the_same_export_is_idempotent():
    first = {a.source_id: a.content_hash() for a, _ in enumerate_linkedin().items}
    second = {a.source_id: a.content_hash() for a, _ in enumerate_linkedin().items}
    assert first == second


def test_an_empty_row_produces_nothing():
    data = archive({"Positions.csv": "Company Name,Title,Description\n,,\n",
                    "Recommendations_Received.csv": RECOMMENDATION})
    titles = [a.title for a, _ in enumerate_linkedin(data).items]
    assert len(titles) == 1, "the blank position should not become an artifact"


# --- the generic path --------------------------------------------------------


def test_an_unknown_export_falls_back_to_reading_documents():
    """Google Takeout, Notion, Obsidian — anything with readable files in it."""
    data = archive({
        "Takeout/Drive/ward-protocol.md":
            "# Ward discharge protocol\n\nRewrote the checklist after the audit found "
            "gaps in the medication handover between the day and night teams.",
        "Takeout/Drive/photo.jpg": "\x00\x01binary",
        "Takeout/archive_browser.html": "<html><body>Index of your export</body></html>",
    })
    result = ArchiveConnector().enumerate(
        {"files": [{"filename": "takeout.zip", "data": data}]}
    )
    titles = [a.title for a, _ in result.items]
    assert "Ward discharge protocol" in titles
    assert not any("photo" in t for t in titles), "binaries are skipped"


def test_the_generic_path_does_not_apply_linkedins_exclusions():
    """A file called Skills.csv in somebody's Obsidian vault is just a file."""
    data = archive({"Skills.csv": "a,b\n" + "some genuinely long content here,x\n" * 5})
    result = ArchiveConnector().enumerate(
        {"files": [{"filename": "vault.zip", "data": data}]}
    )
    assert result.items, "the generic path has no LinkedIn-specific rules"


# --- failure modes -----------------------------------------------------------


def test_a_non_zip_says_so_plainly():
    with pytest.raises(ConnectorError, match="not a readable .zip"):
        ArchiveConnector().enumerate(
            {"files": [{"filename": "notes.txt", "data": b"just text"}]}
        )


def test_a_zip_bomb_is_refused_before_decompressing():
    from packages.ingest.connectors import archive as mod

    data = archive({f"f{i}.txt": "x" * 20_000 for i in range(20)})
    original = mod.MAX_ARCHIVE_BYTES
    mod.MAX_ARCHIVE_BYTES = 1_000
    try:
        with pytest.raises(ConnectorError, match="over the"):
            ArchiveConnector().enumerate({"files": [{"filename": "bomb.zip", "data": data}]})
    finally:
        mod.MAX_ARCHIVE_BYTES = original


def test_an_archive_with_nothing_usable_fails_clearly():
    data = archive({"a.jpg": "\x00binary", "b.png": "\x00binary"})
    with pytest.raises(ConnectorError, match="Nothing readable"):
        ArchiveConnector().enumerate({"files": [{"filename": "photos.zip", "data": data}]})


def test_both_archive_connectors_are_registered():
    assert get("linkedin_export").kind == "linkedin_export"
    assert get("archive_upload").kind == "archive_upload"


# --- the round trip ----------------------------------------------------------


def test_a_declared_tier_survives_being_stored_and_read_back():
    """The bug this test exists for was live and dangerous.

    Tiering happens in stage 2, on artifacts rehydrated from `artifact_index`.
    The declaration was not persisted, so by then it was gone and
    `classify_tier` fell back to the source ceiling — which for a LinkedIn
    export is B. Every self-typed job title was classified as third-party
    attested and became citable.
    """
    from packages.ingest.store import _to_artifact

    original = next(
        a for a, _ in enumerate_linkedin().items if "Growth Marketing Manager" in a.title
    )
    assert original.declared_tier == "d"

    row = original.to_row("tenant-1")
    assert row["declared_tier"] == "d", "the declaration must reach the database"

    # What `_to_artifact` receives back out of Postgres.
    revived = _to_artifact({
        **row,
        "id": "x", "stage": "enumerated", "enumerated_at": None,
        "signals": original.signals, "raw_ref": original.raw_ref,
    })
    assert revived.declared_tier == "d"
    assert apply_tier(revived).tier == "d", (
        "a position you typed must not become third-party attested by round trip"
    )


def test_a_recommendation_is_not_described_as_authored_by_the_user():
    """"Authored the document 'Recommendation from Rhea Okafor'" is false, and
    false in the direction that turns an attestation into a self-description."""
    from packages.agents import client as agents
    from packages.ingest import extract
    from packages.ingest.profiles import evidence_kinds

    artifact, body = next(
        (a, b) for a, b in enumerate_linkedin().items
        if a.title.startswith("Recommendation")
    )
    apply_tier(artifact)
    result = extract.extract_one(
        artifact, body, allowed_kinds=evidence_kinds("professional"),
        use_model=False, trace=agents.Trace(stage=agents.Stage.EXTRACT),
    )
    claim = result.delta["nodes"][1]["props"]["claim"]
    assert "Authored" not in claim
    assert "Rhea Okafor" in claim and "wrote a recommendation" in claim


# --- the bug that made it ask twice ------------------------------------------


def test_a_linkedin_zip_is_recognised_by_its_contents():
    """Uploading a LinkedIn archive during onboarding filed it as a generic
    export, because the only signal used was the `.zip` extension.

    The profile then told the person to add LinkedIn — the thing they had just
    added — which is how the whole class of "it isn't listening to me" bugs
    starts. Detection now looks inside.
    """
    assert classify([linkedin()]) == "linkedin_export"
    assert classify([archive({
        "Takeout/Drive/notes.md": "# Something\n\nA document in a Google export.",
        "Takeout/archive_browser.html": "<html>index</html>",
    })]) == "archive_upload"
    assert classify([b"not a zip at all"]) == "archive_upload"


def test_one_matching_sheet_is_not_enough():
    """A folder that happens to contain Courses.csv is not a LinkedIn archive."""
    assert classify([archive({"Courses.csv": "Name\nAlgebra\n"})]) == "archive_upload"


# --- which connector should read this export? --------------------------------


def _zip_of(*names: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name in names:
            z.writestr(name, "placeholder")
    return buf.getvalue()


class TestClassify:
    """Decided by looking inside, never by the name of the file.

    Both mistakes this prevents have happened. A LinkedIn archive filed as
    generic went on to tell the person to add LinkedIn — the thing they had just
    added. A social archive filed as generic is read at Tier C, which would let
    a caption somebody wrote about themselves be shown as checkable.
    """

    def test_a_linkedin_export_is_recognised_by_its_sheets(self):
        assert classify([_zip_of(
            "Positions.csv", "Education.csv", "Certifications.csv",
            "Connections.csv", "Profile.csv",
        )]) == "linkedin_export"

    @pytest.mark.parametrize("members", [
        ("your_instagram_activity/content/posts_1.json",),
        ("user_data_tiktok.json",),
        ("data/tweets.js", "data/account.js"),
        ("posts.csv", "subscribed_subreddits.csv"),
    ])
    def test_a_social_export_is_recognised_by_its_own_filenames(self, members):
        assert classify([_zip_of(*members)]) == "social_export"

    @pytest.mark.parametrize("members", [
        ("Export-abc/Meeting notes.md", "Export-abc/Roadmap.csv"),
        ("Takeout/Drive/report.pdf", "Takeout/archive_browser.html"),
    ])
    def test_anything_else_stays_generic(self, members):
        assert classify([_zip_of(*members)]) == "archive_upload"

    def test_one_matching_sheet_is_not_a_linkedin_export(self):
        """A single `Positions.csv` could come from anywhere."""
        assert classify([_zip_of("Positions.csv", "Profile.csv")]) == "archive_upload"

    def test_something_that_is_not_a_zip_does_not_raise(self):
        assert classify([b"this is not an archive"]) == "archive_upload"

    def test_a_social_export_is_never_promoted_above_tier_d(self):
        """The reason classification matters at all: the tier follows from it."""
        assert get_source("social_export").best_tier == "d"
        assert get_source("archive_upload").best_tier == "c"
