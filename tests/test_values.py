"""Face values as people and catalogues write them: number words in several languages, values that look like years,
decimals, and the unit next to the number (app/domain/denomination.py and its users)."""

import pytest

from app.agent import countries, evidence, lookup, pictures
from app.agent.schemas import CatalogIds, Identification, ItemDetails, SearchCriteria
from app.domain.denomination import compare_denominations, face_value, factors, item_value, stated_value, unit_of
from app.services import evaluation


@pytest.mark.parametrize("text, value", [
    ("10 Millionen Mark", 1e7), ("1 Million Mark", 1e6), ("5 Milliarden Mark", 5e9), ("1 Milliarde Mark", 1e9),
    ("10 Billionen Mark", 1e13), ("50 Tausend Mark", 5e4), ("2 Lakh Rupees", 2e5), ("5 crore Rupees", 5e7),
    ("10 Milionów Złotych", 1e7), ("5 miliardów złotych", 5e9), ("2 miliardi di lire", 2e9), ("10 mille lire", 1e4),
    ("5 millones de pesos", 5e6), ("10 mil millones", 1e10), ("5 bilhões de cruzeiros", 5e9),
    ("10 billion Dinara", 1e10), ("10 Trillion Dollars", 1e13), ("100 thousand million dollars", 1e11),
    ("1 mil 1863", 1), ("5 mils", 5)])
def test_number_words_follow_their_language(text, value):
    assert face_value(text) == value


def test_a_word_with_two_meanings_is_not_guessed():
    # An English text and a German note both write "1 Billion Mark": a thousand millions, or a million millions.
    assert face_value("1 Billion Mark") is None and factors(" Billion Mark") == (1e9, 1e12)
    assert compare_denominations("1 Billion Mark", "1 Milliarde Mark") is None  # unknown, not a contradiction
    assert face_value("1 Billion Mark", long_scale=True) == 1e12 and face_value("1 Billion Dollars") == 1e9


@pytest.mark.parametrize("issuer, value", [("Weimar Republic", 1e12), ("Germany", 1e12), ("Zimbabwe", 1e9)])
def test_a_catalog_record_is_read_in_its_issuers_language(issuer, value):
    scale = countries.long_scale(issuer)
    assert item_value("1 Billion", "1 Billion", scale) == value


def test_a_picture_name_with_two_readings_fits_both():
    assert pictures.values_in("Germany 1 Billion Mark 1923") >= {1e9, 1e12}
    assert 1e7 in pictures.values_in("10 Millionen Mark 1923")


@pytest.mark.parametrize("text", ["10 Millionen Mark", "2 crore rupees", "5 tysięcy złotych"])
def test_the_unit_is_the_word_after_the_number_word(text):
    assert unit_of(text).casefold() in ("mark", "rupees", "złotych")


@pytest.mark.parametrize("text, value", [("0.500", 0.5), ("0,250 Dinar", 0.25), ("0.5", 0.5), ("1.000 Lire", 1000),
                                         ("5 000", 5000), ("10.000", 10000)])
def test_a_leading_zero_is_a_decimal(text, value):
    assert face_value(text) == value


def test_a_bare_number_in_a_value_field_is_a_value_also_when_it_looks_like_a_year():
    assert stated_value("2000") == 2000 and stated_value(" 1923 ") == 1923
    assert face_value("Notgeld 1923") is None and stated_value("Notgeld 1923") is None  # in a text it is a year
    assert item_value("2000", "2000 Rupees") == 2000 and compare_denominations("2000 rupees", "2000") == "amount"
    assert compare_denominations("500 rupees", "2000") == "conflict"


def record(denomination, title):
    return ItemDetails(id="n1", kind="banknote", title=title, country="India", years="2016", catalog_ids=CatalogIds(),
                       denomination=denomination, currency="", short_description="", obverse="", reverse="")


def test_ranking_reads_a_value_of_2000():
    assert evaluation.record_from(record("2000", "2000 Rupees")).value == 2000
    assert evaluation.record_from(record("", "2000 Rupees")).value == 2000  # a summary without one: its title
    assert evaluation.customer_from(SearchCriteria(denomination="2000")).value == 2000


@pytest.mark.parametrize("a, b, same", [
    ("5 rubles", "5 kopeks", False), ("1/2 penny", "1 penny", False), ("1 million mark", "1000000 Mark", True),
    ("1.000 lire", "1000 lire", True), ("5", "5 kopeks", True), ("2000", "2000 rupees", True), ("2.5", "25", False),
    (None, "5", True)])
def test_one_item_has_one_value_and_unit(a, b, same):
    assert evidence.compatible(a, "Russia", b, "Russia") is same


def test_the_unit_kept_apart_from_the_number_counts():
    rubles, kopeks = (Identification(title="5", country="Russia", denomination="5", unit=u, description="")
                      for u in ("ruble", "kopek"))
    assert not evidence.same_claim(rubles, kopeks) and evidence.same_claim(rubles, rubles)


def test_a_page_is_never_narrowed_to_a_number_that_needs_its_word():
    def value(text):
        return lookup.shared_face_value([Identification(title="x", country="x", denomination=text, description="")])
    assert value("2000") == "2000" and value("10 hryven") == "10"
    assert [value(t) for t in ("5 crore Rupees", "10 Milliarden Mark", "1 Billion Mark", "0.500")] == [None] * 4
