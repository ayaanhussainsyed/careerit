"""Age bands, minor status, and guardian consent.

The consequential case is the unknown one: with no birth year, guessing "adult"
to avoid friction is the single failure mode with legal exposure, so it must
fail strict for student bands.
"""
import datetime as dt

import pytest

from packages.ingest.profiles import (
    BANDS,
    DEFAULT_DIGITAL_CONSENT_AGE,
    MINOR_AGE,
    AgeBand,
    Goal,
    all_evidence_kinds,
    assess,
    digital_consent_age,
    evidence_kinds,
)

TODAY = dt.date(2026, 7, 30)


# --- jurisdiction thresholds -------------------------------------------------


@pytest.mark.parametrize(
    "jurisdiction,expected",
    [("US", 13), ("us", 13), ("GB", 13), ("IE", 16), ("DE", 16), ("FR", 15),
     ("ES", 14), ("SE", 13), ("BR", 18), ("KR", 14)],
)
def test_known_jurisdictions(jurisdiction, expected):
    assert digital_consent_age(jurisdiction) == expected


@pytest.mark.parametrize("unknown", [None, "", "XX", "ZZ"])
def test_unknown_jurisdiction_uses_the_strict_default(unknown):
    """An unknown country must not silently become the most permissive one."""
    assert digital_consent_age(unknown) == DEFAULT_DIGITAL_CONSENT_AGE
    assert DEFAULT_DIGITAL_CONSENT_AGE >= 16


# --- minor status vs guardian requirement ------------------------------------


def test_under_consent_age_requires_guardian():
    """A 14-year-old in Germany is below the GDPR-16 threshold there.

    With high school as the youngest band (~14-18), this is the case that
    actually arises — not a US 14-year-old, who is already above the US
    threshold of 13 and needs no guardian.
    """
    r = assess(AgeBand.HIGH_SCHOOL, birth_year=2012, jurisdiction="DE", today=TODAY)  # ~14
    assert r.is_minor
    assert r.guardian_required
    assert "16" in r.reason


def test_us_high_schooler_above_thirteen_needs_no_guardian():
    """Same age, US: 13 is the COPPA line, so 14 can consent for themselves."""
    r = assess(AgeBand.HIGH_SCHOOL, birth_year=2012, jurisdiction="US", today=TODAY)  # ~14
    assert r.is_minor
    assert not r.guardian_required


def test_minor_above_consent_age_still_minor_but_no_guardian():
    """A 16-year-old in the US can consent, and is still a minor.

    This is the distinction the whole design rests on: consent capability and
    minor status are different questions with different consequences.
    """
    r = assess(AgeBand.HIGH_SCHOOL, birth_year=2010, jurisdiction="US", today=TODAY)  # ~16
    assert r.is_minor
    assert not r.guardian_required


def test_same_age_different_country_flips_guardian_requirement():
    us = assess(AgeBand.HIGH_SCHOOL, birth_year=2011, jurisdiction="US", today=TODAY)  # ~15
    de = assess(AgeBand.HIGH_SCHOOL, birth_year=2011, jurisdiction="DE", today=TODAY)  # ~15
    assert not us.guardian_required          # US threshold 13
    assert de.guardian_required              # DE threshold 16
    assert us.is_minor and de.is_minor


def test_adult_needs_nothing():
    r = assess(AgeBand.PROFESSIONAL, birth_year=1995, jurisdiction="US", today=TODAY)
    assert not r.is_minor
    assert not r.guardian_required


def test_college_freshman_can_be_a_minor():
    """Band does not determine minor status — a 17-year-old undergrad is a minor."""
    r = assess(AgeBand.COLLEGE, birth_year=2009, jurisdiction="IE", today=TODAY)  # ~17
    assert r.is_minor
    assert not r.guardian_required            # IE threshold is 16


def test_mature_student_is_not_a_minor():
    r = assess(AgeBand.COLLEGE, birth_year=1990, jurisdiction="GB", today=TODAY)
    assert not r.is_minor


def test_exact_boundary_is_adult():
    r = assess(AgeBand.COLLEGE, birth_year=TODAY.year - MINOR_AGE, jurisdiction="US", today=TODAY)
    assert not r.is_minor


# --- the unknown case must fail strict ---------------------------------------


def test_unknown_birth_year_treats_high_schooler_as_minor():
    r = assess(AgeBand.HIGH_SCHOOL, birth_year=None, jurisdiction=None, today=TODAY)
    assert r.is_minor
    assert r.guardian_required
    assert "until confirmed" in r.reason


@pytest.mark.parametrize("band", [AgeBand.EARLY_CAREER, AgeBand.PROFESSIONAL, AgeBand.GRAD])
def test_unknown_birth_year_treats_working_bands_as_adult(band):
    r = assess(band, birth_year=None, jurisdiction=None, today=TODAY)
    assert not r.is_minor
    assert not r.guardian_required


# --- band vocabulary --------------------------------------------------------


def test_every_band_is_described():
    assert set(BANDS) == set(AgeBand)
    for band, profile in BANDS.items():
        assert profile.evidence_kinds, band
        assert profile.typical_goals, band
        assert profile.proof_forms, band
        assert profile.experience_noun


def test_high_school_language_is_not_corporate():
    """A robotics club is not 'employment history'."""
    hs = BANDS[AgeBand.HIGH_SCHOOL]
    assert hs.experience_noun == "activities"
    assert "club" in hs.evidence_kinds
    assert "science_fair" in hs.evidence_kinds
    assert "work_project" not in hs.evidence_kinds


def test_high_school_goals_exclude_promotion():
    goals = BANDS[AgeBand.HIGH_SCHOOL].typical_goals
    assert Goal.ADMISSIONS in goals
    assert Goal.PROMOTION not in goals
    assert Goal.JOB_CHANGE not in goals


def test_professional_goals_exclude_admissions():
    assert Goal.ADMISSIONS not in BANDS[AgeBand.PROFESSIONAL].typical_goals


def test_evidence_kinds_accepts_strings_and_enums():
    assert evidence_kinds("high_school") == evidence_kinds(AgeBand.HIGH_SCHOOL)


def test_all_evidence_kinds_is_deduplicated():
    kinds = all_evidence_kinds()
    assert len(kinds) == len(set(kinds))
    assert "coursework" in kinds        # shared across several bands
    assert "architecture" in kinds      # professional only
