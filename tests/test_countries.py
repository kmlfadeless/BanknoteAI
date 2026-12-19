"""The local country finder: keywords, old and unrecognised countries, related countries, regions."""

import pytest

from app.agent.countries import countries, countries_in_regions, find_places, identify_issuer


@pytest.mark.parametrize("text, expected", [
    ("a soviet banknote", ["soviet_union"]),
    ("USSR 1 ruble", ["soviet_union"]),
    ("C.C.C.P. is written on it", ["soviet_union"]),
    ("СССР", ["soviet_union"]),
    ("not sure if it is Soviet or Russian", ["soviet_union", "ru"]),
    ("from Russia or Belarus", ["ru", "by"]),
    ("Transnistrian rubles", ["transnistria"]),
    ("a zero euro souvenir note", ["zero_euro"]),
    ("Yugoslav dinar", ["yugoslavia"]),
    ("Russian Empire, 1898", ["russian_empire"]),  # not also "Russia"
    ("from Turkey", ["tr"]),
])
def test_keywords(text, expected):
    assert find_places(text).countries == expected


@pytest.mark.parametrize("text", ["a turkey on the note", "the text is in English", "a kiwi bird", "send it to us"])
def test_common_words_are_not_countries(text):
    assert not find_places(text)


def test_russian_may_also_mean_soviet_or_imperial_depending_on_the_years():
    assert find_places("Russian").related == ["soviet_union", "russian_empire", "rsfsr"]
    assert find_places("a Russian note", 1961, 1961).related == ["soviet_union"]
    assert find_places("a Russian note", 1910, 1910).related == ["russian_empire"]


def test_an_old_country_searches_its_successors_only_when_the_years_fit():
    assert find_places("a soviet banknote").related == []
    assert "ua" not in find_places("soviet", 1961, 1961).related
    assert "ua" in find_places("soviet", 1993, 1993).related


def test_regions():
    assert find_places("some country in Europe").regions == ["europe"]
    assert find_places("from the Balkans").regions == ["balkans"]
    assert set(countries_in_regions(["baltics"], 2000, 2000)) == {"ee", "lv", "lt"}


def test_catalog_issuer_names():
    assert identify_issuer("Soviet Union") == "soviet_union"
    assert identify_issuer("Russia > Russian Empire") == "russian_empire"
    assert identify_issuer("Somewhere unknown") is None


def test_data_is_consistent():
    entries = countries()
    assert len(entries) > 250
    for entry in entries.values():
        assert entry.aliases, entry.code
        assert all(code in entries for code in entry.related), entry.code
    assert {e.status for e in entries.values()} == {"current", "historical", "unrecognized", "fantasy"}
