"""The whole funnel, against a real database.

Marked `integration` and skipped without DATABASE_URL, so the fast suite stays
offline. Each test gets a throwaway tenant and removes it afterwards, so these
run against the live project without leaving anything behind.

Deliberately run with `use_model=False`. These assert the pipeline's plumbing —
stage transitions, idempotency, consent, tier assignment, what reaches the graph
— and a model in the loop would make every one of them flaky for reasons that
have nothing to do with what they are checking.
"""
import io
import os
import uuid
import zipfile

import pytest

pytestmark = pytest.mark.integration

if not os.environ.get("DATABASE_URL"):
    from dotenv import load_dotenv

    load_dotenv(".env")

pytest.importorskip("psycopg")

if not os.environ.get("DATABASE_URL"):
    pytest.skip("DATABASE_URL not configured", allow_module_level=True)

from packages.graph import ontology                        # noqa: E402
from packages.graph.closure import skill_mastery           # noqa: E402
from packages.graph.db import connect                      # noqa: E402
from packages.ingest import assess as assessment           # noqa: E402
from packages.ingest import pipeline, registry, store      # noqa: E402

NOTE = """# Checkout funnel rebuild

I designed a split test on the payment step: control kept the four-field form,
the variant collapsed it to two fields with address autocomplete. I ran it for
three weeks and segmented the results by device before deciding.

## Reporting
I built the segment dashboards and presented them at the weekly growth review.
I wrote the test plan and the stopping rule before launch.
"""

CLINICAL = """Ward discharge protocol

I rewrote the discharge checklist after the audit found gaps in medication
administration between the day and night teams.

Each patient assessment now feeds the care planning section directly, so the
care plan and the clinical documentation cannot drift apart.
"""


@pytest.fixture(scope="module", autouse=True)
def installed():
    """Closure needs the ontology, and connections need the source catalogue."""
    ontology.install("v1")
    registry.sync_catalog()


@pytest.fixture
def tenant():
    tid = str(uuid.uuid4())
    store.upsert_profile(
        tid, age_band="professional", goal="job_change", birth_year=1994,
        is_minor=False, jurisdiction="GB",
    )
    yield tid
    with connect() as conn, conn.cursor() as cur:
        cur.execute("delete from node where tenant_id = %s", (tid,))
        cur.execute("delete from graph_audit where tenant_id = %s", (tid,))
        cur.execute("delete from profile where tenant_id = %s", (tid,))
        conn.commit()


def consented(tid, kind):
    store.record_consent(tid, kind, action="granted", purpose="test")


def docx(revision, created, modified, authors, paragraphs):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        core = ['<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"',
                ' xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/">',
                f"<cp:revision>{revision}</cp:revision>",
                f"<dcterms:created>{created}</dcterms:created>",
                f"<dcterms:modified>{modified}</dcterms:modified>"]
        for i, name in enumerate(authors):
            core.append(f"<{'dc:creator' if i == 0 else 'cp:lastModifiedBy'}>{name}"
                        f"</{'dc:creator' if i == 0 else 'cp:lastModifiedBy'}>")
        core.append("</cp:coreProperties>")
        z.writestr("docProps/core.xml", "".join(core))
        z.writestr("word/document.xml", "".join(
            f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs.splitlines() if p.strip()
        ))
    return buf.getvalue()


# --- the consent gate --------------------------------------------------------


def test_a_source_without_consent_reads_nothing(tenant):
    """The check lives at the only place that reads from a source, not in
    whichever route happened to call it."""
    with pytest.raises(pipeline.ConsentMissing):
        pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)

    with connect() as conn, conn.cursor() as cur:
        cur.execute("select count(*) n from artifact_index where tenant_id = %s", (tenant,))
        assert cur.fetchone()["n"] == 0
        cur.execute("select count(*) n from ingest_run where tenant_id = %s", (tenant,))
        assert cur.fetchone()["n"] == 0, "not even a run row"


# --- a complete run ----------------------------------------------------------


def test_a_note_travels_the_whole_funnel(tenant):
    consented(tenant, "notes")
    outcome = pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)

    assert outcome.ok, outcome.error
    assert outcome.artifacts_extracted == 1
    assert outcome.evidence_committed >= 1
    assert outcome.skills_touched

    stages = [r.stage.value for r in outcome.reports]
    assert stages == ["enumerate", "filter", "relevance", "triage", "extract"]


def test_every_stage_records_what_it_saw_and_spent(tenant):
    """This is what makes 'context management is good here' a query rather than
    a claim."""
    consented(tenant, "notes")
    outcome = pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)

    rows = store.run_stages(outcome.run_id)
    assert len(rows) == 5
    by_stage = {r["stage"]: r for r in rows}
    assert by_stage["filter"]["model"] is None, "stage 2 must never involve a model"
    assert by_stage["filter"]["input_tokens"] == 0, "and must therefore be free"
    for row in rows:
        assert row["items_out"] <= row["items_in"], "a funnel never widens"


def test_the_run_row_reflects_the_outcome(tenant):
    consented(tenant, "notes")
    outcome = pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)
    run = store.get_run(outcome.run_id)

    assert run["state"] == "done"
    assert run["mode"] == "deterministic"
    assert run["finished_at"] is not None
    assert run["stats"]["evidence"] == outcome.evidence_committed, (
        "stats must be written before the terminal state, or a poller that stops "
        "on 'done' reads zeros for a run that produced plenty"
    )


# --- idempotency -------------------------------------------------------------


def test_replaying_a_run_writes_nothing_and_spends_nothing(tenant):
    consented(tenant, "notes")
    first = pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)
    assert first.artifacts_extracted == 1

    second = pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)
    assert second.ok
    assert second.artifacts_extracted == 0
    assert second.evidence_committed == 0
    assert second.tokens_spent == 0

    enumerate_report = second.reports[0]
    assert enumerate_report.items_out == 0
    assert enumerate_report.drops == {"unchanged": 1}

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "select count(*) n from node where tenant_id = %s and kind = 'evidence' "
            "and valid_to is null", (tenant,),
        )
        assert cur.fetchone()["n"] == first.evidence_committed, "no duplicates"


def test_changed_content_is_a_new_artifact(tenant):
    consented(tenant, "notes")
    pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)
    second = pipeline.run_ingest(
        tenant, "notes", {"text": NOTE + "\nI also ran a rollback drill."},
        use_model=False,
    )
    assert second.artifacts_extracted == 1, "different text is different work"


# --- what actually lands in the graph ----------------------------------------


def test_evidence_reaches_the_graph_with_its_artifact(tenant):
    consented(tenant, "notes")
    pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)

    rows = store.evidence_rows(tenant)
    assert rows
    for row in rows:
        assert row["claim"]
        assert row["artifact_key"], "evidence with no artifact is unsourced by definition"
        assert row["skills"]


def test_the_index_links_back_to_the_graph_node(tenant):
    consented(tenant, "notes")
    pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "select stage, node_key, evidence_count from artifact_index "
            "where tenant_id = %s", (tenant,),
        )
        row = cur.fetchone()
    assert row["stage"] == "extracted"
    assert row["node_key"].startswith("artifact:notes:")
    assert row["evidence_count"] >= 1


def test_a_pasted_note_cannot_raise_measured_mastery(tenant):
    """Tier D is self-assertion. If typing could move the number, the number
    would mean nothing."""
    consented(tenant, "notes")
    pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)

    assert skill_mastery(tenant) == [], "no citable evidence exists"
    assert skill_mastery(tenant, include_uncited=True), "but the claims are visible"


def test_inference_survives_the_whole_pipeline(tenant):
    """The thesis, end to end: a skill named nowhere in the input is credited.

    'statistical inference' appears in no source here — it is reached from
    funnel optimisation through experimental design.
    """
    consented(tenant, "notes")
    pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)

    assert "statistical inference" not in NOTE.lower()
    by_key = {m.skill_key: m for m in skill_mastery(tenant, include_uncited=True)}
    assert "skill:statistical-inference" in by_key
    assert by_key["skill:statistical-inference"].is_inferred


def test_somebody_elses_work_never_reaches_the_graph(tenant):
    """The whole ownership gate, through the real pipeline.

    Rules-only, so this passes with no API key: the possessive is legible
    without one. A profile that silently absorbed a relative's portfolio would
    be worse than useless — it would be wrong about who the person is.
    """
    consented(tenant, "notes")
    outcome = pipeline.run_ingest(tenant, "notes", {"text": """My grandmother's watercolour portfolio

My grandmother's watercolour portfolio, painted between 1974 and 1998. She
exhibited at the county show three times and sold work through a gallery in
Bath. These are scans of the originals, kept in date order.
"""}, use_model=False)

    assert outcome.ok, outcome.error
    assert outcome.evidence_committed == 0, "none of it is about this person"
    assert store.evidence_rows(tenant) == []

    relevance = next(r for r in outcome.reports if r.stage.value == "relevance")
    assert relevance.items_out == 0

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "select stage, stage_reason from artifact_index where tenant_id = %s",
            (tenant,),
        )
        row = cur.fetchone()
    assert row["stage"] == "filtered_out"
    assert "grandmother" in row["stage_reason"], "the person is told why"


# --- uploads: the tier decision, through the pipeline ------------------------


def test_a_corroborated_upload_reaches_tier_c(tenant):
    consented(tenant, "document_upload")
    data = docx(17, "2026-03-02T09:00:00Z", "2026-03-24T17:30:00Z",
                ("A Hussain", "R Okafor"), CLINICAL)
    outcome = pipeline.run_ingest(
        tenant, "document_upload",
        {"files": [{"filename": "protocol.docx", "data": data}]}, use_model=False,
    )
    assert outcome.ok, outcome.error

    with connect() as conn, conn.cursor() as cur:
        cur.execute("select tier, tier_rationale from artifact_index where tenant_id = %s",
                    (tenant,))
        row = cur.fetchone()
    assert row["tier"] == "c"
    assert "collaborators" in row["tier_rationale"]

    assert skill_mastery(tenant), "Tier C is citable, so it moves the number"


def test_an_uncorroborated_upload_stays_tier_d(tenant):
    """Same text, one author, one revision, twenty minutes. Must not be citable."""
    consented(tenant, "document_upload")
    data = docx(1, "2026-03-02T09:00:00Z", "2026-03-02T09:20:00Z",
                ("A Hussain",), CLINICAL)
    pipeline.run_ingest(
        tenant, "document_upload",
        {"files": [{"filename": "protocol.docx", "data": data}]}, use_model=False,
    )

    with connect() as conn, conn.cursor() as cur:
        cur.execute("select tier from artifact_index where tenant_id = %s", (tenant,))
        assert cur.fetchone()["tier"] == "d"
    assert skill_mastery(tenant) == []


def test_the_body_is_stored_for_a_source_with_no_origin(tenant):
    """An upload cannot be fetched again. If it is not kept now, it is gone."""
    consented(tenant, "document_upload")
    data = docx(9, "2026-03-02T09:00:00Z", "2026-03-24T17:30:00Z",
                ("A Hussain", "R Okafor"), CLINICAL)
    pipeline.run_ingest(
        tenant, "document_upload",
        {"files": [{"filename": "protocol.docx", "data": data}]}, use_model=False,
    )

    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "select b.body from artifact_body b join artifact_index a on a.id = b.artifact_id "
            "where a.tenant_id = %s", (tenant,),
        )
        assert "discharge checklist" in cur.fetchone()["body"]


# --- failures land ------------------------------------------------------------


def test_a_bad_config_fails_the_run_rather_than_raising(tenant):
    """A run must always land in a terminal state with a reason, or the progress
    page shows a spinner forever."""
    consented(tenant, "notes")
    outcome = pipeline.run_ingest(tenant, "notes", {"text": "too short"}, use_model=False)

    assert outcome.state == "failed"
    assert outcome.error
    run = store.get_run(outcome.run_id)
    assert run["state"] == "failed"
    assert run["finished_at"] is not None


# --- assessment reads it back -------------------------------------------------


def test_the_assessment_reflects_what_was_ingested(tenant):
    consented(tenant, "notes")
    pipeline.run_ingest(tenant, "notes", {"text": NOTE}, use_model=False)

    a = assessment.assess(tenant)
    assert not a.is_empty
    assert a.evidence_total >= 1
    assert a.proof_coverage == 0.0, "a pasted note is not checkable by anyone"
    assert a.readiness[0] == "mostly self-reported"
    assert a.unproven, "and it should be listed as unproven"
    assert a.inferred_count > 0
    assert any(r.tier in ("a", "b") for r in a.recommendations), (
        "an unproven claim should surface a strong source that would fix it"
    )
