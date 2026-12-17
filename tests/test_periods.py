"""Periods in the customer's words (local, no LLM)."""

import pytest

from app.agent import countries
from app.agent.periods import Period, find_period, search_years


@pytest.mark.parametrize("text, expected", [
    ("A Soviet 1 ruble note from 1961", Period(1961, 1961)),
    ("year 2003", Period(2003, 2003)),
    ("between 1950 and 1960", Period(1950, 1960)),
    ("1950-60", Period(1950, 1960)),
    ("around 1900", Period(1895, 1905, approximate=True)),
    ("from the 70s", Period(1970, 1979, approximate=True)),
    ("the sixties", Period(1960, 1969, approximate=True)),
    ("mid-80s", Period(1983, 1987, approximate=True)),
    ("early 1960s", Period(1960, 1964, approximate=True)),
    ("late 19th century", Period(1860, 1899, approximate=True)),
    ("early twentieth century", Period(1900, 1940, approximate=True)),
    ("before 1950", Period(1900, 1949, approximate=True)),
    ("after 1990", Period(1991, 2026, approximate=True)),
    ("the newest one, still in use", Period(era="current")),
    ("an old Soviet note", Period(era="old")),
    ("I don't know the year", Period(era="unknown")),
])
def test_periods(text, expected):
    assert find_period(text, this_year=2026) == expected


@pytest.mark.parametrize("text", ["1000 rubles 1961", "100 dollars", "a green note with an eagle", "around 3000"])
def test_numbers_that_may_be_face_values_are_left_to_the_analyzer(text):
    assert find_period(text, this_year=2026) is None


def test_eras_stand_for_years_when_searching():
    assert search_years(None, None, "current", this_year=2026) == (2001, 2026)
    assert search_years(None, None, "old", this_year=2026) == (1500, 1996)
    assert search_years(1961, None, "old", this_year=2026) == (1961, 1961)  # the customer's years win
    assert search_years(None, None, "unknown") == (None, None)


def test_related_countries_only_when_they_existed_then():
    assert countries.related_for(["soviet_union"], 1961, 1961) == []  # no Baltic states in 1961
    assert countries.related_for(["soviet_union"], 1925, 1930) == ["lt", "lv", "ee"]
    assert "ua" in countries.related_for(["soviet_union"], 1995, 1995)


def test_until_a_year_is_an_open_period_ending_then():
    assert find_period("Ukrainian Karbovanets, was in use up until 1996 (or 1995)", 2026) == \
        Period(1946, 1996, approximate=True)
    assert find_period("it was used till 1961", 2026) == Period(1911, 1961, approximate=True)


def test_one_end_of_a_period_means_open_not_one_exact_year():
    from app.agent.periods import search_years

    assert search_years(None, 1996, None, 2026) == (1946, 1996)  # "until 1996" from the analyzer
    assert search_years(1961, None, None, 2026) == (1961, 1961)  # "a banknote from 1961"
    assert search_years(1961, 1961, None, 2026) == (1961, 1961)  # one exact year: both ends
