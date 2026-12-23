"""Reference data and the hybrid retriever (app/knowledge): local, multilingual, with sources."""

import pytest

from app.agent import countries
from app.knowledge import validate
from app.knowledge.retriever import Retriever, normalize, transliterate


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


def test_the_reference_data_is_valid_and_complete():
    country_data, knowledge = validate.validate()
    assert len(country_data.countries) == 285  # 282 + Zanzibar, the Free City of Danzig and Spitsbergen as their own issuers
    assert sum(len(c.aliases) for c in country_data.countries) == 998  # + Zanzibar and Danzig, + 4 zero euro note names
    assert all(record.sources for record in knowledge.records)


def test_a_keyword_belongs_to_one_country_manchukuo_fixed():
    assert countries.find_places("a Manchukuo note").countries == ["manchukuo"]
    data = validate.load_countries()
    data.countries[0].aliases.append(data.countries[1].aliases[0])
    assert any("claimed by" in p for p in validate.problems_in_countries(data))


def test_bad_data_is_refused():
    data = validate.load_countries()
    data.countries[0].related.append("atlantis")
    assert validate.problems_in_countries(data) == [f"{data.countries[0].code}: unknown related code atlantis"]


def test_countries_still_load_with_the_same_api():
    assert countries.name_of("ua") == "Ukraine" and countries.country("soviet_union").year_to == 1991
    assert countries.find_places("USSR").countries == ["soviet_union"]


@pytest.mark.parametrize("query, expected", [
    ("100 hryvnias 2014", "ua_hryvnia"),
    ("гривня Шевченко", "ua_hryvnia"),
    ("100 гривен", "ua_hryvnia"),
    ("grivna", "ua_hryvnia"),
    ("карбованців 1995", "ua_karbovanets"),
    ("karbovanez coupon", "ua_karbovanets"),
    ("рубль СССР 1961 Ленин", "su_ruble_1961"),
    ("zaichik", "by_ruble_1992"),
    ("Notgeld 1923 Milliarden Mark", "de_papiermark_1923"),
    ("Reichsbanknote hyperinflation", "de_papiermark_1923"),
    ("100 trillion dollars Zimbabwe", "zw_dollar"),
    ("Zimbabwe bearer cheque", "zw_dollar"),
    ("Banco Nacional", "banco_nacional"),
    ("billete del Banco Nacional de Cuba", "banco_nacional"),
    ("Mark der DDR", "ddr_mark"),
    ("teңге", "kz_tenge"),
])
def test_multilingual_queries_find_the_right_record(retriever, query, expected):
    hits = retriever.search(query, limit=3)
    assert hits and hits[0].id == expected, [h.id for h in hits]
    assert hits[0].sources or hits[0].kind == "country"


def test_years_move_records_down_without_dropping_them(retriever):
    soviet = retriever.search("рубль ссср", year_from=1950, year_to=1955, limit=5)
    assert soviet[0].id == "su_ruble_1947"
    assert "su_ruble_1961" in [h.id for h in soviet]


def test_countries_are_documents_too(retriever):
    assert retriever.search("Transnistria", limit=1)[0].id == "country:transnistria"


def test_normalizing_and_transliterating():
    assert normalize("Banco Nacional de México") == "banco nacional de mexico"
    assert transliterate("гривня") == "hryvnia"


def test_nothing_for_nothing(retriever):
    assert retriever.search("  ") == []
    assert retriever.backend == "char-ngrams"  # no model download: the local fallback in tests
