"""Who the user is, and what that changes.

Two axes, deliberately independent:

  age_band  -> vocabulary, which evidence kinds exist, what "progress" means
  minor     -> consent requirements and which sources are offered at all

They are not the same axis. A 17-year-old college freshman is a minor; a
30-year-old finishing a degree is not. Collapsing them produces either a product
that patronises adults or one that mishandles children's data.

A second threshold sits below "minor": the **digital consent age**, which is
where guardian consent stops being good practice and becomes a legal
requirement. It varies by jurisdiction, so it is looked up, not assumed.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from enum import Enum


class AgeBand(str, Enum):
    HIGH_SCHOOL = "high_school"
    COLLEGE = "college"
    GRAD = "grad"
    EARLY_CAREER = "early_career"
    PROFESSIONAL = "professional"


class Goal(str, Enum):
    DISCOVER = "discover"
    ADMISSIONS = "admissions"
    INTERNSHIP = "internship"
    FIRST_JOB = "first_job"
    JOB_CHANGE = "job_change"
    PROMOTION = "promotion"
    PIVOT = "pivot"


MINOR_AGE = 18

# Age at which a person can consent to data processing without a guardian.
# GDPR Art. 8 sets 16 and lets member states lower it to 13; COPPA sets 13 in
# the US; the UK sets 13. The default is the strictest common value, so an
# unknown jurisdiction errs toward requiring a guardian rather than skipping one.
DEFAULT_DIGITAL_CONSENT_AGE = 16

DIGITAL_CONSENT_AGE: dict[str, int] = {
    "US": 13, "GB": 13, "IE": 16, "DE": 16, "NL": 16, "LU": 16, "LT": 16,
    "FR": 15, "SI": 15, "CZ": 15, "GR": 15, "HR": 16,
    "ES": 14, "AT": 14, "IT": 14, "CY": 14, "BG": 14,
    "SE": 13, "DK": 13, "FI": 13, "EE": 13, "PL": 13, "PT": 13, "BE": 13, "MT": 13,
    "KR": 14, "BR": 18, "CA": 13, "AU": 15, "IN": 18, "SG": 13, "JP": 13, "NZ": 16,
}


@dataclass(frozen=True)
class BandProfile:
    """What a given life stage actually has, and what it is trying to do."""

    band: AgeBand
    label: str
    # Plain-language nouns used in the UI. A high schooler has "activities", not
    # "work experience"; calling their robotics club "employment history" is both
    # wrong and alienating.
    experience_noun: str
    evidence_kinds: tuple[str, ...]
    typical_goals: tuple[Goal, ...]
    # What a 48-hour proof-of-work looks like at this stage.
    proof_forms: tuple[str, ...]
    # Bands below this are usually minors; used only as a default when birth year
    # is unknown, never as a substitute for it.
    usually_minor: bool = False


BANDS: dict[AgeBand, BandProfile] = {
    AgeBand.HIGH_SCHOOL: BandProfile(
        band=AgeBand.HIGH_SCHOOL,
        label="High school",
        experience_noun="activities",
        evidence_kinds=(
            "coursework", "class_project", "science_fair", "competition",
            "club", "leadership_role", "volunteering", "athletics", "arts",
            "certification", "part_time_job", "portfolio", "independent_project",
        ),
        typical_goals=(Goal.DISCOVER, Goal.ADMISSIONS, Goal.INTERNSHIP),
        proof_forms=(
            "a built-and-published project with a write-up",
            "an original analysis of real public data",
            "a taught workshop or tutored session with feedback",
            "a competition entry with a placement or judged score",
        ),
        usually_minor=True,
    ),
    AgeBand.COLLEGE: BandProfile(
        band=AgeBand.COLLEGE,
        label="College / undergraduate",
        experience_noun="experience",
        evidence_kinds=(
            "coursework", "course_project", "research", "internship",
            "org_leadership", "teaching_assistant", "competition", "publication",
            "open_source", "portfolio", "part_time_job", "capstone",
        ),
        typical_goals=(Goal.INTERNSHIP, Goal.FIRST_JOB, Goal.ADMISSIONS, Goal.DISCOVER),
        proof_forms=(
            "a working system with tests and a design write-up",
            "a reproducible analysis on a real dataset",
            "a case study or teardown with defensible recommendations",
            "a published artifact with a public URL",
        ),
    ),
    AgeBand.GRAD: BandProfile(
        band=AgeBand.GRAD,
        label="Graduate / research",
        experience_noun="experience",
        evidence_kinds=(
            "research", "publication", "preprint", "thesis", "grant",
            "conference_talk", "teaching", "peer_review", "collaboration",
            "open_source", "dataset", "coursework",
        ),
        typical_goals=(Goal.FIRST_JOB, Goal.PIVOT, Goal.JOB_CHANGE),
        proof_forms=(
            "a reproducible replication of a published result",
            "a released dataset or benchmark with documentation",
            "an implemented method with an evaluation harness",
        ),
    ),
    AgeBand.EARLY_CAREER: BandProfile(
        band=AgeBand.EARLY_CAREER,
        label="Early career",
        experience_noun="experience",
        evidence_kinds=(
            "work_project", "shipped_feature", "incident_response", "migration",
            "process_improvement", "mentoring", "certification", "open_source",
            "internal_tool", "client_delivery", "portfolio",
        ),
        typical_goals=(Goal.JOB_CHANGE, Goal.PROMOTION, Goal.PIVOT),
        proof_forms=(
            "a production-grade component with hard constraints",
            "a measured before/after on a real process",
            "a public write-up of a system you designed",
        ),
    ),
    AgeBand.PROFESSIONAL: BandProfile(
        band=AgeBand.PROFESSIONAL,
        label="Professional",
        experience_noun="experience",
        evidence_kinds=(
            "work_project", "architecture", "team_leadership", "hiring",
            "strategy", "budget_ownership", "vendor_selection", "incident_command",
            "mentoring", "public_speaking", "publication", "certification",
            "client_delivery", "process_improvement",
        ),
        typical_goals=(Goal.JOB_CHANGE, Goal.PROMOTION, Goal.PIVOT),
        proof_forms=(
            "a reference implementation with production constraints",
            "a strategy memo grounded in sourced market data",
            "a measured organisational or process change",
        ),
    ),
}


def digital_consent_age(jurisdiction: str | None) -> int:
    """Age at which a guardian is no longer legally required, by jurisdiction."""
    if not jurisdiction:
        return DEFAULT_DIGITAL_CONSENT_AGE
    return DIGITAL_CONSENT_AGE.get(
        jurisdiction.strip().upper(), DEFAULT_DIGITAL_CONSENT_AGE
    )


def age_from_birth_year(birth_year: int, today: _dt.date | None = None) -> int:
    """Age this calendar year.

    Year granularity on purpose: the only decisions it drives are threshold
    comparisons, and a full date of birth is more personal data than those
    decisions need.
    """
    today = today or _dt.date.today()
    return today.year - birth_year


@dataclass(frozen=True)
class ConsentRequirement:
    is_minor: bool
    guardian_required: bool
    reason: str
    consent_age: int


def assess(
    band: AgeBand,
    birth_year: int | None,
    jurisdiction: str | None,
    today: _dt.date | None = None,
) -> ConsentRequirement:
    """Decide minor status and whether a guardian must consent.

    With no birth year we fall back to the band's default and, for bands that are
    usually minors, require a guardian. Guessing "adult" to avoid friction is the
    one failure mode with legal consequences, so the unknown case is strict.
    """
    threshold = digital_consent_age(jurisdiction)

    if birth_year is None:
        usually_minor = BANDS[band].usually_minor
        return ConsentRequirement(
            is_minor=usually_minor,
            guardian_required=usually_minor,
            reason=(
                f"No birth year given; {BANDS[band].label} is treated as a minor "
                "until confirmed."
                if usually_minor
                else f"No birth year given; {BANDS[band].label} is treated as an adult."
            ),
            consent_age=threshold,
        )

    age = age_from_birth_year(birth_year, today)
    is_minor = age < MINOR_AGE
    guardian_required = age < threshold

    if guardian_required:
        reason = (
            f"Age ~{age} is below the digital-consent age of {threshold} for "
            f"{(jurisdiction or 'an unspecified jurisdiction').upper()}; a guardian must consent."
        )
    elif is_minor:
        reason = (
            f"Age ~{age} can consent ({threshold}+) but is still under {MINOR_AGE}: "
            "data minimisation applies and sensitive sources stay unavailable."
        )
    else:
        reason = f"Age ~{age} is an adult; all sources are available."

    return ConsentRequirement(
        is_minor=is_minor,
        guardian_required=guardian_required,
        reason=reason,
        consent_age=threshold,
    )


def band_for(band: str | AgeBand) -> BandProfile:
    return BANDS[AgeBand(band)]


def evidence_kinds(band: str | AgeBand) -> tuple[str, ...]:
    return band_for(band).evidence_kinds


def all_evidence_kinds() -> tuple[str, ...]:
    seen: list[str] = []
    for profile in BANDS.values():
        for kind in profile.evidence_kinds:
            if kind not in seen:
                seen.append(kind)
    return tuple(seen)
