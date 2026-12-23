"""Do two texts name the same money? Measured on tests/fixtures/currency_names.json: currencies of all times and continents with
their spellings, written without knowledge of the code (do not adapt the set to a result). Offline."""

import json
from itertools import combinations
from pathlib import Path

import pytest

from app.agent import countries
from app.domain.denomination import currency_names, other_currency

SET = json.loads((Path(__file__).parent / "fixtures/currency_names.json").read_text(encoding="utf-8"))


def names(text):
    return currency_names(text, lambda word: countries.find_places(word).countries)


def differ(a, b):
    return other_currency(names(a), names(b), units=True)


def test_the_independent_set_is_told_apart():
    read = {key: [names(text) for text in texts] for key, texts in SET.items()}
    same = [other_currency(a, b, units=True) for texts in read.values() for a, b in combinations(texts, 2)]
    # Every currency against every other one, by the first name of each.
    other = [other_currency(a[0], b[0], units=True) for a, b in combinations(read.values(), 2)]
    needless, missed = sum(same) / len(same), 1 - sum(other) / len(other)
    assert len(SET) > 150 and needless < 0.08 and missed < 0.03, (needless, missed)


@pytest.mark.parametrize("a, b", [
    ("pengő", "forint"), ("Hungarian pengő", "Hungarian forint"), ("bolivar", "boliviano"), ("dinar", "denar"), ("real", "rial"),
    ("mark", "markka"), ("thaler", "tolar"), ("won", "yen"), ("10 zlotych", "10 hryvnia"), ("birr", "USD"), ("zaire", "franc")])
def test_different_money(a, b):
    assert differ(a, b) and differ(b, a)


@pytest.mark.parametrize("a, b", [
    ("pengő", "Pengo"), ("złotych", "Polish zloty"), ("koruna", "crowns"), ("yuan", "renminbi"), ("USD", "bucks"),
    ("ducat", "Dukat"), ("kip", "kips"), ("so'm", "som"), ("piastres", "piasters"), ("zaïre", "zaires"),
    # nothing to compare: no name, another script, a code we do not know
    ("old money", "ruble"), ("Ukrainian", "ruble"), ("рубль", "dollar"), ("XYZ", "dollar"), ("", "dollar"), (None, "dollar")])
def test_the_same_money_or_nothing_to_compare(a, b):
    assert not differ(a, b) and not differ(b, a)
