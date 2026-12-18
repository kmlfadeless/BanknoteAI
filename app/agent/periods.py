"""The years to search, from the period the analyzer read (CriteriaUpdate.year_from / year_to / era).

Reading "the 70s", "around 1900" or "the newest one" is the analyzer's job (one structured LLM call per message);
this module only validates the reading and turns an era into years. era: "current" (the newest, still in use),
"old" (old, years unknown), "unknown" (the customer does not know).

An era is an approximate SEARCH criterion, not proof of when an item circulated: "Modern" means issued in the last
CURRENT_SPAN years, "Historical" first issued before that. The two meet without a gap. Years the customer gives
always win over the era.
"""

from __future__ import annotations

from datetime import date

Era = str  # "current" | "old" | "unknown"

FIRST_YEAR = 1500
BEFORE_SPAN = 50  # "until 1996", no start: 1946-1996
CURRENT_SPAN = 25  # "Modern": issued in the last 25 years (this year - 25 .. this year)
OLD_AGE = CURRENT_SPAN + 1  # "Historical", no years: up to this year - 26, the year before "Modern" starts


def valid_years(year_from: int | None, year_to: int | None,
                this_year: int | None = None) -> tuple[int | None, int | None]:
    """The analyzer's years, checked: impossible years are dropped, a reversed range is turned round."""
    this_year = this_year or date.today().year
    years = [y if y is not None and FIRST_YEAR <= y <= this_year else None for y in (year_from, year_to)]
    if years[0] and years[1] and years[0] > years[1]:
        years.reverse()
    return years[0], years[1]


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
