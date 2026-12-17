"""The period of an item in the customer's words, read by local code before any LLM reading is used.

Customers often give no exact year: "from the 70s", "around 1900", "early 20th century", "between 1950 and 1960",
"before 1950", or "the current one, still in use". Only when nothing here matches is the analyzer's reading used
(CriteriaUpdate.year_from / year_to / era). A bare number without a word like "from" or "year" is left to the
analyzer: "1000" in "1000 rubles" is a face value, not a year.

era: "current" (the newest, still in use), "old" (old, years unknown), "unknown" (the customer does not know).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

Era = str  # "current" | "old" | "unknown"

FIRST_YEAR = 1500
AROUND = 5  # "around 1980": 1975-1985
BEFORE_SPAN = 50  # "before 1950": 1900-1949
CURRENT_SPAN = 25  # "the current one": issued in the last 25 years (series stay in use for a long time)
OLD_AGE = 30  # "old", no years: issued more than 30 years ago

_ORDINALS = {"eighteenth": 18, "nineteenth": 19, "twentieth": 20, "twenty-first": 21, "twenty first": 21,
             "seventeenth": 17, "sixteenth": 16}
_DECADE_WORDS = {"twenties": 20, "thirties": 30, "forties": 40, "fifties": 50, "sixties": 60, "seventies": 70,
                 "eighties": 80, "nineties": 90}
_PART = r"(?:(early|beginning of(?: the)?|mid|mid-|middle of(?: the)?|late|end of(?: the)?)\s*)?"
_YEAR = r"(1[5-9]\d\d|20\d\d)"
_CONTEXT = r"(?:from|in|of|dated|year|issued|printed|minted|made|series|since)"

_CURRENT = re.compile(
    r"\b(?:newest|latest|current(?:ly)?(?: (?:in use|used|valid|in circulation))?|still (?:in use|used|valid|"
    r"in circulation|circulating)|in circulation (?:now|today)|today'?s|nowadays|modern|recent|"
    r"(?:the )?new(?:est)? (?:series|design))\b")
_OLD = re.compile(r"\b(?:old|vintage|antique|historic(?:al)?|out of circulation|no longer (?:in use|valid))\b")
_UNKNOWN = re.compile(r"\b(?:(?:i )?(?:don'?t|do not) know (?:the )?(?:year|when|period|age)|no idea (?:of|about) "
                      r"the (?:year|age)|not sure (?:about|of) the (?:year|age))\b")


@dataclass(frozen=True)
class Period:
    year_from: int | None = None
    year_to: int | None = None
    era: Era | None = None
    approximate: bool = False


def find_period(text: str, this_year: int | None = None) -> Period | None:
    this_year = this_year or date.today().year
    t = re.sub(r"\s+", " ", text.lower().replace("’", "'").replace("–", "-").replace("—", "-"))
    for read in (_range, _around, _before_after, _decade, _century, _context_year):
        period = read(t, this_year)
        if period and _valid(period, this_year):
            return period
    if _UNKNOWN.search(t):
        return Period(era="unknown")
    if _CURRENT.search(t):
        return Period(era="current")
    if _OLD.search(t):
        return Period(era="old")
    return None


def search_years(year_from: int | None, year_to: int | None, era: Era | None,
                 this_year: int | None = None) -> tuple[int | None, int | None]:
    """The years to search: the customer's, or those an era stands for. A start year alone is that year
    ("a banknote from 1961"); an end year alone is an open period ending then ("until 1996" -> 1946-1996)."""
    this_year = this_year or date.today().year
    if year_from and year_to:
        return year_from, year_to
    if year_to:
        return year_to - BEFORE_SPAN, year_to
    if year_from:
        return year_from, year_from
    if era == "current":
        return this_year - CURRENT_SPAN, this_year
    if era == "old":
        return FIRST_YEAR, this_year - OLD_AGE
    return None, None


def _valid(period: Period, this_year: int) -> bool:
    years = [y for y in (period.year_from, period.year_to) if y is not None]
    return all(FIRST_YEAR <= y <= this_year for y in years) and (len(years) < 2 or years[0] <= years[1])


def _range(t: str, this_year: int) -> Period | None:
    m = re.search(rf"(?:between |from )?{_YEAR} ?(?:-|to|and|until|till) ?(\d{{2,4}})\b", t)
    if not m:
        return None
    low, high = int(m.group(1)), m.group(2)
    high_year = int(high) if len(high) == 4 else (low // 100) * 100 + int(high) if len(high) == 2 else None
    return Period(low, high_year) if high_year else None


def _around(t: str, this_year: int) -> Period | None:
    m = re.search(rf"\b(?:around|about|circa|approximately|approx\.?|roughly|c\.|ca\.|~) ?{_YEAR}\b", t)
    if not m:
        return None
    year = int(m.group(1))
    return Period(year - AROUND, min(year + AROUND, this_year), approximate=True)


def _before_after(t: str, this_year: int) -> Period | None:
    if m := re.search(rf"\b(?:before|earlier than|prior to|older than) {_YEAR}\b", t):
        year = int(m.group(1))
        return Period(year - BEFORE_SPAN, year - 1, approximate=True)
    if m := re.search(rf"\b(?:until|till|up to|up until|through|no later than) {_YEAR}\b", t):  # "in use until 1996"
        year = int(m.group(1))
        return Period(year - BEFORE_SPAN, year, approximate=True)
    if m := re.search(rf"\b(?:after|later than|newer than|since) {_YEAR}\b", t):
        year = int(m.group(1))
        return Period(year + (0 if "since" in m.group(0) else 1), this_year, approximate=True)
    return None


def _decade(t: str, this_year: int) -> Period | None:
    m = re.search(rf"\b{_PART}(?:the )?'?(\d{{4}}|\d{{2}})'?s\b", t)
    if m:
        number = int(m.group(2))
        start = number if number >= 100 else (2000 if number < 20 else 1900) + number
        if start % 10:
            return None
    else:
        m = re.search(rf"\b{_PART}(?:the )?({'|'.join(_DECADE_WORDS)})\b", t)
        if not m:
            return None
        start = 1900 + _DECADE_WORDS[m.group(2)]
    low, high = _part_of(m.group(1), start, 10)
    return Period(low, min(high, this_year), approximate=True)


def _century(t: str, this_year: int) -> Period | None:
    m = re.search(rf"\b{_PART}(?:the )?(\d{{1,2}})(?:st|nd|rd|th) century\b", t)
    number = int(m.group(2)) if m else None
    if not m:
        m = re.search(rf"\b{_PART}(?:the )?({'|'.join(_ORDINALS)}) century\b", t)
        number = _ORDINALS[m.group(2)] if m else None
    if not m or not 15 <= number <= 21:
        return None
    low, high = _part_of(m.group(1), (number - 1) * 100, 100)
    return Period(max(low, FIRST_YEAR), min(high, this_year), approximate=True)


def _context_year(t: str, this_year: int) -> Period | None:
    m = re.search(rf"\b{_CONTEXT} (?:the year )?{_YEAR}\b", t) or re.search(rf"\b{_YEAR} (?:year|series|issue)\b", t)
    if not m:
        return None
    year = int(m.group(1))
    return Period(year, this_year if m.group(0).startswith("since") else year,
                  approximate=m.group(0).startswith("since"))


def _part_of(part: str | None, start: int, length: int) -> tuple[int, int]:
    """"early" / "mid" / "late" part of a decade or century (a little overlap: customers are not exact)."""
    part = (part or "").strip()
    if part.startswith(("early", "beginning")):
        return start, start + length * 4 // 10
    if part.startswith(("mid", "middle")):
        return start + length * 3 // 10, start + length * 7 // 10
    if part.startswith(("late", "end")):
        return start + length * 6 // 10, start + length - 1
    return start, start + length - 1
