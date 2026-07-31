"""Turning "back in March" into an instant the database can be asked about.

The graph is bitemporal — every node and edge carries `valid_from` / `valid_to`
— so "what did my profile look like on any past date" is a real query rather
than a stored snapshot. What stands between the question and that query is this
module: somebody types a month name and Postgres needs a timestamp.

Two decisions worth stating, because both are the kind that quietly produce
off-by-a-month answers nobody notices:

  periods resolve to their END. "In March" means the profile as it stood by the
  end of March, not the morning of the 1st — asking what a month looked like
  and being shown the instant before it began is a bug that reads as data loss.
  A bare instant ("three months ago") is used as-is.

  bare months look BACKWARD. "March", in July, means the March four months ago,
  not the one eight months in the future. A future as-of is not an error, it is
  just the present with extra steps, and it would silently answer the wrong
  question.

`now` is a parameter throughout. A module that reads the clock cannot be tested
against a fixed calendar, and every bug this module can have is a calendar bug.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

MONTHS = {
    name.lower(): number
    for number, name in enumerate(calendar.month_name)
    if name
} | {
    name.lower(): number
    for number, name in enumerate(calendar.month_abbr)
    if name
}

WORD_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "eighteen": 18, "twenty": 20,
}

_ISO_DAY = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_ISO_MONTH = re.compile(r"\b(\d{4})-(\d{2})\b")
_AGO = re.compile(
    r"\b(\d+|" + "|".join(WORD_NUMBERS) + r")\s+"
    r"(day|days|week|weeks|month|months|year|years)\s+ago\b",
    re.I,
)
_LAST_UNIT = re.compile(r"\blast\s+(week|month|year|quarter)\b", re.I)
_MONTH_NAME = re.compile(
    r"\b(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + r")\b"
    r"(?:\s+(\d{4}))?",
    re.I,
)
_BARE_YEAR = re.compile(r"\b(20\d{2})\b")


@dataclass(frozen=True)
class When:
    """A resolved point in time and the words that produced it."""

    at: datetime
    label: str          # "March 2026", "three months ago" — echoed back to the user
    phrase: str         # the literal span matched, so the UI can underline it

    @property
    def iso(self) -> str:
        return self.at.isoformat()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _end_of_day(d: datetime) -> datetime:
    return d.replace(hour=23, minute=59, second=59, microsecond=999999)


def _end_of_month(year: int, month: int) -> datetime:
    last = calendar.monthrange(year, month)[1]
    return datetime(year, month, last, 23, 59, 59, 999999, tzinfo=timezone.utc)


def parse(text: str, *, now: datetime | None = None) -> When | None:
    """Find a past instant in free text, or None if there isn't one.

    Order matters: the most specific form is tried first, so "2026-03-14" is not
    consumed by the bare-year rule sitting underneath it.
    """
    if not text:
        return None
    now = now or _utc_now()

    m = _ISO_DAY.search(text)
    if m:
        year, month, day = (int(g) for g in m.groups())
        try:
            at = _end_of_day(datetime(year, month, day, tzinfo=timezone.utc))
        except ValueError:
            return None                      # 2026-02-31 and friends
        return When(at, at.date().isoformat(), m.group(0))

    m = _ISO_MONTH.search(text)
    if m:
        year, month = int(m.group(1)), int(m.group(2))
        if not 1 <= month <= 12:
            return None
        at = _end_of_month(year, month)
        return When(at, f"{calendar.month_name[month]} {year}", m.group(0))

    m = _AGO.search(text)
    if m:
        raw, unit = m.group(1).lower(), m.group(2).lower().rstrip("s")
        count = int(raw) if raw.isdigit() else WORD_NUMBERS.get(raw, 1)
        days = {"day": 1, "week": 7, "month": 30, "year": 365}[unit] * count
        at = now - timedelta(days=days)
        return When(at, m.group(0).lower(), m.group(0))

    m = _LAST_UNIT.search(text)
    if m:
        unit = m.group(1).lower()
        days = {"week": 7, "month": 30, "quarter": 91, "year": 365}[unit]
        at = now - timedelta(days=days)
        return When(at, f"last {unit}", m.group(0))

    if re.search(r"\byesterday\b", text, re.I):
        at = _end_of_day(now - timedelta(days=1))
        return When(at, "yesterday", "yesterday")

    m = _MONTH_NAME.search(text)
    if m:
        month = MONTHS[m.group(1).lower()]
        if m.group(2):
            year = int(m.group(2))
        else:
            # Backward-looking: this year's instance if it has already ended,
            # otherwise last year's.
            year = now.year if month <= now.month else now.year - 1
        at = _end_of_month(year, month)
        return When(at, f"{calendar.month_name[month]} {year}", m.group(0))

    m = _BARE_YEAR.search(text)
    if m:
        year = int(m.group(1))
        at = datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
        return When(at, str(year), m.group(0))

    return None


def clamp(when: When | None, *, now: datetime | None = None) -> When | None:
    """Drop an as-of that is not in the past.

    A future timestamp answers "what does my profile look like now" while
    labelling itself as history, and that is worse than not answering.
    """
    if when is None:
        return None
    now = now or _utc_now()
    return None if when.at >= now else when
