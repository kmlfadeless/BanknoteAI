"""Periods: the analyzer reads the customer's words into years or an era (one structured LLM call per message);
local code validates that reading and turns an era into years to search.

The former tests of the local period parser (find_period: "the sixties", "mid-80s", "late 19th century") were
removed with the parser: reading such phrases is now the analyzer's job, and a regex reading of them competed with
the analyzer's. What local code still guarantees is tested here and in tests/test_simplification.py (the years the
analyzer gives are applied, validated, and a later period replaces an earlier one).
"""

from app.agent import countries
from app.agent.periods import search_years, valid_years


def test_the_analyzers_years_are_validated():
    assert valid_years(1990, 1999, this_year=2026) == (1990, 1999)
    assert valid_years(1999, 1990, this_year=2026) == (1990, 1999)  # reversed: turned round
    assert valid_years(3000, None, this_year=2026) == (None, None)  # impossible: dropped, never guessed
    assert valid_years(1200, 1961, this_year=2026) == (None, 1961)


def test_eras_stand_for_years_when_searching():
    assert search_years(None, None, "current", this_year=2026) == (2001, 2026)
    assert search_years(None, None, "old", this_year=2026) == (1500, 2000)  # Historical ends where Modern starts
    assert search_years(1961, None, "old", this_year=2026) == (1961, 1961)  # the customer's years win
    assert search_years(None, None, "unknown") == (None, None)


def test_modern_and_historical_meet_without_a_gap_and_customer_years_win():
    for this_year in (2026, 2031):
        _, old_end = search_years(None, None, "old", this_year=this_year)
        modern_start, _ = search_years(None, None, "current", this_year=this_year)
        assert old_end + 1 == modern_start  # every year is either Modern or Historical
    assert search_years(2003, 2005, "old", this_year=2026) == (2003, 2005)  # explicit years beat the era
    assert search_years(1950, 1960, "current", this_year=2026) == (1950, 1960)


def test_related_countries_only_when_they_existed_then():
    assert countries.related_for(["soviet_union"], 1961, 1961) == []  # no Baltic states in 1961
    assert countries.related_for(["soviet_union"], 1925, 1930) == ["lt", "lv", "ee"]
    assert "ua" in countries.related_for(["soviet_union"], 1995, 1995)


def test_one_end_of_a_period_means_open_not_one_exact_year():
    assert search_years(None, 1996, None, 2026) == (1946, 1996)  # "until 1996" from the analyzer
    assert search_years(1961, None, None, 2026) == (1961, 1961)  # "a banknote from 1961"
    assert search_years(1961, 1961, None, 2026) == (1961, 1961)  # one exact year: both ends
