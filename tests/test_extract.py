"""Stage 4, offline.

The load-bearing test in this file is `test_no_deterministic_claim_ever_states
_an_unsourced_figure`. Everything else is correctness; that one is the product's
central promise, and it is checked against the same gate the write path uses
rather than against a re-implementation of it.
"""
import pytest

from packages.graph.writer import unsourced_numerals
from packages.ingest.artifact import Artifact
from packages.ingest.extract import (
    MAX_SKILLS_PER_EVIDENCE,
    artifact_key,
    build_delta,
    candidate_skills,
    extract_rules,
    match_dependencies,
    match_signals,
    match_skills,
    match_structure,
)
from packages.ingest.profiles import evidence_kinds

PRO_KINDS = evidence_kinds("professional")

MARKETING = """# Checkout funnel rebuild

I designed a split test on the payment step and ran it for three weeks,
segmenting by device. Built the dashboards and presented them at the growth
review.
"""

NURSING = """# Discharge protocol

I rewrote the care plan template after the audit. Each patient assessment now
feeds the care planning section, and the clinical documentation follows from it.
I taught the new protocol to the incoming cohort.
"""

REPO_BODY = """# Repository: acme/service
Description: an ordering service

## README
A service for orders.

## Files (9 total)
.github/workflows/ci.yml
Dockerfile
src/api/orders.py
tests/test_orders.py
migrations/0001_init.sql
docs/architecture.md
README.md
"""


def artifact(**kwargs) -> Artifact:
    base = dict(source_kind="document_upload", source_id="doc-1", title="Untitled",
                tier="c", signals={})
    base.update(kwargs)
    return Artifact(**base)


# --- alias matching ----------------------------------------------------------


def test_matches_across_professions():
    marketing = {m.skill_key for m in match_skills(artifact(title="Funnel"), MARKETING)}
    assert "skill:experimental-design" in marketing
    assert "skill:funnel-optimisation" in marketing

    nursing = {m.skill_key for m in match_skills(artifact(title="Protocol"), NURSING)}
    assert "skill:care-planning" in nursing
    assert "skill:patient-assessment" in nursing


def test_matching_does_not_reach_unrelated_professions():
    found = {m.skill_key for m in match_skills(artifact(), NURSING)}
    for unrelated in ("skill:kubernetes", "skill:seo", "skill:hiring"):
        assert unrelated not in found


def test_depth_comes_from_the_verb_before_the_mention():
    by_key = {m.skill_key: m for m in match_skills(artifact(), NURSING)}
    assert by_key["skill:care-planning"].depth == "built", "'rewrote' is building it"

    taught = match_skills(artifact(), "I taught lesson planning to two new teachers.")
    assert {m.skill_key: m.depth for m in taught}["skill:lesson-planning"] == "taught"

    used = match_skills(artifact(), "I followed the existing care plan template.")
    assert {m.skill_key: m.depth for m in used}["skill:care-planning"] == "used"


def test_a_distant_verb_does_not_leak_into_an_unrelated_mention():
    """'I led the migration' three paragraphs above a passing mention of SQL must
    not make the person a database architect."""
    text = "I led the migration end to end.\n\n" + ("filler. " * 60) + "\n\nWe also use postgres."
    by_key = {m.skill_key: m.depth for m in match_skills(artifact(), text)}
    assert by_key["skill:sql"] == "used"


def test_matching_is_case_insensitive_and_boundary_aware():
    assert any(m.skill_key == "skill:kubernetes"
               for m in match_skills(artifact(), "Ran K8S in production."))
    # "test" alone must not match "a/b test"; a substring hit would be a false skill.
    assert not any(m.skill_key == "skill:experimental-design"
                   for m in match_skills(artifact(), "I wrote the latest contest entry."))


def test_the_alias_index_covers_the_whole_ontology():
    """Built from the ontology file, so a skill added there is findable here and
    the two cannot drift."""
    assert len(candidate_skills()) >= 60


# --- structural matching -----------------------------------------------------


def test_repository_layout_evidences_skills_nobody_wrote_down():
    found = {m.skill_key: m for m in match_structure(artifact(source_kind="github"), REPO_BODY)}
    assert "skill:ci-cd" in found, ".github/workflows is a pipeline the author configured"
    assert "skill:containers" in found, "a Dockerfile is an image the author defined"
    assert "skill:testing" in found
    assert "skill:sql" in found
    assert found["skill:ci-cd"].where.endswith(".yml")


def test_structural_matching_is_a_noop_for_documents():
    assert match_structure(artifact(), MARKETING) == []


# --- the anti-fabrication guarantee -----------------------------------------


@pytest.mark.parametrize("kind,signals,title", [
    ("github", {"commits_by_user": 623, "total_commits": 1006, "primary_language": "Rust"}, "insta"),
    ("github", {"commits_by_user": 12}, "tool"),
    ("document_upload", {"revision_count": 17, "author_count": 2, "word_count": 1180}, "Protocol"),
    ("document_upload", {"revision_count": 4, "word_count": 900}, "Plan"),
    ("document_upload", {"word_count": 640}, "Report"),
    ("notes", {"word_count": 210, "self_reported": True}, "Funnel rebuild"),
    ("document_upload", {}, "Bare"),
])
def test_no_deterministic_claim_ever_states_an_unsourced_figure(kind, signals, title):
    """Checked with the write path's own gate, not a re-implementation of it.

    Every template branch has to hold, because a branch that slips through here
    is a fabricated number on somebody's résumé.
    """
    a = artifact(source_kind=kind, title=title, signals=signals, tier="a")
    evidence = extract_rules(a, NURSING, PRO_KINDS)
    assert evidence, "these fixtures should all yield a claim"
    assert unsourced_numerals(evidence[0]["claim"], signals) == []


def test_metric_refs_are_keys_that_exist():
    signals = {"commits_by_user": 623, "total_commits": 1006}
    a = artifact(source_kind="github", title="insta", signals=signals, tier="a")
    ev = extract_rules(a, REPO_BODY, PRO_KINDS)[0]
    assert ev["metric_refs"]
    for ref in ev["metric_refs"]:
        assert ref in signals, "a metric_ref is a key into signals, never a value"


def test_nothing_matched_yields_nothing():
    """Abstention is a correct answer. A claim with no skills is noise."""
    assert extract_rules(artifact(), "Lunch is at one. The room is booked.", PRO_KINDS) == []


def test_evidence_respects_the_schema_bounds():
    dense = " ".join(s["label"] for s in candidate_skills())
    ev = extract_rules(artifact(signals={"word_count": 40}), dense, PRO_KINDS)[0]
    assert len(ev["skills"]) <= MAX_SKILLS_PER_EVIDENCE
    assert len(ev["claim"]) <= 400
    assert 0 <= ev["confidence"] <= 1


def test_the_evidence_kind_comes_from_the_band_vocabulary():
    """A high schooler's evidence should not be called a work project."""
    school_kinds = evidence_kinds("high_school")
    ev = extract_rules(artifact(source_kind="notes"), NURSING, school_kinds)[0]
    assert ev["kind"] in school_kinds


# --- delta shape -------------------------------------------------------------


def test_delta_grounds_every_evidence_node_in_an_artifact():
    """`commit_delta` rejects evidence with no `extracted_from` edge, on the
    grounds that evidence with no artifact behind it is unsourced by definition."""
    a = artifact(signals={"word_count": 300})
    evidence = extract_rules(a, NURSING, PRO_KINDS)
    delta = build_delta(a, evidence, actor="test")

    akey = artifact_key(a)
    kinds = [n["kind"] for n in delta["nodes"]]
    assert kinds[0] == "artifact"
    for node in delta["nodes"][1:]:
        assert any(
            e["src"] == node["key"] and e["rel"] == "extracted_from" and e["dst"] == akey
            for e in delta["edges"]
        )


def test_only_evidence_nodes_carry_a_tier():
    a = artifact(tier="c", signals={"word_count": 300})
    delta = build_delta(a, extract_rules(a, NURSING, PRO_KINDS), actor="test")
    for node in delta["nodes"]:
        if node["kind"] == "artifact":
            assert "tier" not in node
        else:
            assert node["tier"] == "c", "evidence inherits its artifact's tier"


def test_evidences_edges_carry_a_depth_weight():
    a = artifact(signals={"word_count": 300})
    delta = build_delta(a, extract_rules(a, NURSING, PRO_KINDS), actor="test")
    evidences = [e for e in delta["edges"] if e["rel"] == "evidences"]
    assert evidences
    for edge in evidences:
        assert 0 < edge["props"]["depth_w"] <= 1.0


def test_artifact_keys_are_stable_and_collision_resistant():
    a = artifact(source_id="folder/a file with spaces.docx")
    b = artifact(source_id="folder/another file.docx")
    assert artifact_key(a) == artifact_key(artifact(source_id=a.source_id))
    assert artifact_key(a) != artifact_key(b)
    assert artifact_key(a).startswith("artifact:document_upload:")


@pytest.mark.parametrize("text,expected", [
    ("Ran split tests on the payment step", "skill:experimental-design"),
    ("Authored care plans for the ward", "skill:care-planning"),
    ("Wrote lesson plans for the term", "skill:lesson-planning"),
    ("Maintained the risk registers", "skill:risk-management"),
    ("Wrote the postmortems after each outage", "skill:incident-response"),
    ("Kept the runbooks current", "skill:technical-writing"),
])
def test_plurals_match_their_singular_alias(text, expected):
    """People write about their work in the plural constantly.

    Before this, "ran split tests" did not match the alias "split test" and the
    skill was silently not credited — the boundary check rejected the trailing
    's'. Found while reading a real LinkedIn export, where it cost a genuine
    experimental-design credit on someone's only job description.
    """
    found = {m.skill_key for m in match_skills(artifact(), text)}
    assert expected in found


def test_the_plural_rule_does_not_invent_matches():
    """`s?` must not turn an unrelated word into a skill."""
    found = {m.skill_key for m in match_skills(artifact(), "Attended the contests and testing")}
    assert "skill:experimental-design" not in found


# --- what a repository evidences without prose -------------------------------


def _repo(**overrides) -> Artifact:
    base = dict(
        source_kind="github", source_id="me/thing", title="thing",
        external_url="https://github.com/me/thing", authored_by_user=True,
        revision_count=1,
        signals={"commits_by_user": 1, "contributor_count": 1},
    )
    signals = {**base["signals"], **overrides.pop("signals", {})}
    return Artifact(**{**base, **overrides, "signals": signals})


BARE_REPO_BODY = """# Repository: me/thing

## Files (6 total)
main.py
agent/loop.py
Dockerfile
tests/test_loop.py

## requirements.txt
openai==1.40.0
pytest
"""


class TestRepositorySignals:
    """A weekend project with no README used to reach the graph carrying
    nothing, and the honest reading of that is not "this person demonstrated no
    skill" — it is "we only looked where they had not written"."""

    def test_a_repo_with_no_readme_still_yields_skills(self):
        evidence = extract_rules(
            _repo(signals={
                "language_bytes": {"Python": 41_000, "Dockerfile": 900},
                "primary_language": "Python",
            }),
            BARE_REPO_BODY,
            ("open_source", "independent_project"),
        )
        assert evidence, "a repository full of code evidenced nothing"
        keys = {s["skill_key"] for s in evidence[0]["skills"]}
        assert "skill:python" in keys

    def test_the_language_a_repo_is_mostly_written_in_counts_as_built(self):
        matches = {m.skill_key: m for m in match_signals(
            _repo(signals={"language_bytes": {"Rust": 90_000, "Python": 9_000}})
        )}
        assert matches["skill:rust"].depth == "built"

    def test_a_sliver_of_a_language_is_not_a_skill(self):
        """Every web project has forty lines of CSS. Crediting front-end
        development for it would make the label meaningless."""
        keys = {m.skill_key for m in match_signals(
            _repo(signals={"language_bytes": {"Python": 100_000, "CSS": 400}})
        )}
        assert "skill:python" in keys
        assert "skill:frontend" not in keys

    def test_a_language_the_ontology_has_no_position_on_is_skipped(self):
        assert match_signals(_repo(signals={"language_bytes": {"Brainfuck": 9_000}})) == []

    def test_dependencies_are_read_from_manifests_only(self):
        """A README saying "we chose Django over Flask" mentions both and
        depends on neither."""
        prose = "# Repository: me/thing\n\n## README\nWe chose Django over Flask.\n"
        assert match_dependencies(_repo(), prose) == []

        keys = {m.skill_key for m in match_dependencies(_repo(), BARE_REPO_BODY)}
        assert "skill:llm-applications" in keys      # openai
        assert "skill:testing" in keys               # pytest

    def test_topics_are_scored_below_measurements(self):
        matches = {m.skill_key: m for m in match_signals(_repo(signals={
            "language_bytes": {"Python": 50_000},
            "topics": ["machine-learning"],
        }))}
        assert matches["skill:machine-learning"].strength < matches["skill:python"].strength

    def test_none_of_this_fires_for_a_document(self):
        """`match_signals` reads keys only GitHub sets, so it is a no-op
        elsewhere rather than a special case at the call site."""
        doc = Artifact(source_kind="document_upload", source_id="x", title="Ward plan",
                       signals={"word_count": 900})
        assert match_signals(doc) == []
        assert match_dependencies(doc, "some prose about a ward") == []


class TestSkillsWhoseNamesAreOrdinaryWords:
    """One nurse's shift note credited Go, React and retrieval-augmented
    generation, from "go through the care plan", "react to changes in their
    condition" and "used a rag to clean the samples"."""

    @pytest.mark.parametrize("text,forbidden", [
        ("I go through the care plan with the family every morning.", "skill:golang"),
        ("Staff react to changes in a patient's condition within minutes.", "skill:react"),
        ("We used a rag to wipe down the print samples.", "skill:rag"),
        ("Ruby covered my class while I ran the parents' evening.", "skill:ruby-lang"),
        ("I ran a panda conservation programme for two years.", "skill:data-analysis"),
    ])
    def test_ordinary_english_does_not_credit_a_technology(self, text, forbidden):
        artifact = Artifact(source_kind="notes", source_id="x", title="note")
        assert forbidden not in {m.skill_key for m in match_skills(artifact, text)}

    def test_the_real_thing_is_still_credited(self):
        artifact = Artifact(source_kind="notes", source_id="x", title="note")
        keys = {m.skill_key for m in match_skills(artifact, (
            "Built a retrieval-augmented generation pipeline in Python, with a "
            "TypeScript front end in React.js and a SwiftUI companion app."
        ))}
        assert {"skill:rag", "skill:python", "skill:typescript",
                "skill:react", "skill:swift-lang"} <= keys


class TestNestedMetricRefs:
    """Some signals are maps, and the useful measurement is inside one."""

    def test_a_language_byte_count_is_a_real_measurement(self):
        from packages.graph.writer import _resolves

        signals = {"language_bytes": {"Python": 210_000, "Jupyter Notebook": 60_000}}
        assert _resolves("language_bytes", signals)
        assert _resolves("language_bytes.Jupyter Notebook", signals)

    def test_an_invented_sub_key_is_still_refused(self):
        """The invariant is unchanged: the value has to actually be there."""
        from packages.graph.writer import _resolves

        signals = {"language_bytes": {"Python": 210_000}}
        assert not _resolves("language_bytes.Haskell", signals)
        assert not _resolves("commits_by_user.total", signals)   # not a map
        assert not _resolves("made_up", signals)


class TestDanglingMetricRefs:
    """A pointer to nothing and a fabricated number are different mistakes.

    The write path rejects a whole delta, so one invented key cost a repository
    all four of its evidence items. The claim a reader sees is what must never
    contain an unsourced figure; a `metric_ref` nobody can resolve substitutes
    nothing and is inert.
    """

    def test_an_unresolvable_reference_is_dropped_not_fatal(self):
        from packages.ingest.extract import _prune_metric_refs

        evidence = [{"claim": "Built the thing.",
                     "metric_refs": ["commits_by_user", "files", "language_bytes.Python"]}]
        dropped = _prune_metric_refs(
            evidence, {"commits_by_user": 84, "language_bytes": {"Python": 9}}
        )
        assert dropped == {"files"}
        assert evidence[0]["metric_refs"] == ["commits_by_user", "language_bytes.Python"]

    def test_stated_figures_is_never_kept_as_a_metric(self):
        """Numbers written in prose are claims, not measurements — and citing
        them as one is refused at the write path."""
        from packages.ingest.extract import _prune_metric_refs

        evidence = [{"claim": "Won most of 13 hackathons.",
                     "metric_refs": ["stated_figures"]}]
        assert _prune_metric_refs(evidence, {"stated_figures": ["13"]}) == {"stated_figures"}
        assert evidence[0]["metric_refs"] == []

    def test_a_fabricated_numeral_in_a_claim_is_still_fatal(self):
        """The pruning above must not be mistaken for softening this."""
        assert unsourced_numerals("Increased revenue by 240 percent.", {"stars": 4}) == ["240"]
