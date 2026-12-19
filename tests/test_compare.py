"""Local comparison of the LLM identification with catalog items."""

import pytest

from app.agent.catalog import DemoCatalog
from app.agent.catalog import catalog_number
from app.agent.compare import AGREEMENT_THRESHOLD, LocalComparator
from app.agent.schemas import Identification

catalog = DemoCatalog()


def ident(**kwargs):
    return Identification(**{"title": "x", "country": "Demo Republic", "description": "d"} | kwargs)


def test_catalog_numbers_are_compared_without_prefix_and_variant():
    assert catalog_number("P-222a") == "222a" and catalog_number("Pick 222") == "222"
    assert catalog_number("KM# 129.1") == "129.1" and catalog_number(None) is None


def test_the_matching_item_is_linked_to_its_identification():
    items = [catalog.get("demo-bn-20"), catalog.get("demo-bn-50")]
    guesses = [ident(title="50 Demo Dollars", denomination="50", year_from=2010, obverse="castle")]
    results = {c.item_id: c for c in LocalComparator().compare(guesses, items)}
    assert results["demo-bn-50"].identification == 0
    assert results["demo-bn-50"].agreement >= AGREEMENT_THRESHOLD
    assert results["demo-bn-20"].identification is None


def test_same_pick_number_is_strong_evidence():
    agreement, reasons = LocalComparator.agreement(ident(pick="P-D2"), catalog.get("demo-bn-20"))
    assert "same Pick number" in reasons and agreement >= 3


def test_related_country_counts_less_than_the_same_country():
    from app.agent.schemas import ItemDetails

    item = ItemDetails(id="x", kind="banknote", title="1 Ruble", country="Soviet Union", years="1961",
                       denomination="1", currency="Ruble", short_description="", obverse="", reverse="")
    same, _ = LocalComparator.agreement(ident(country="USSR"), item)
    related, reasons = LocalComparator.agreement(ident(country="Russia"), item)
    assert same == 2 and related == 1 and reasons == ["related country"]


def test_a_different_face_value_is_never_linked():
    agreement, reasons = LocalComparator.agreement(ident(denomination="1", pick="P-D2"), catalog.get("demo-bn-20"))
    assert agreement == 0 and reasons == ["different face value"]


@pytest.mark.parametrize("text, value", [
    ("1000000", 1e6), ("1,000,000 Karbovantsiv", 1e6), ("1 000 000 Karbovantsiv", 1e6), ("1.000.000 Mark", 1e6),
    ("1 000 000", 1e6), ("500,000", 5e5), ("10 Trillion Dollars", 1e13), ("10000000000000", 1e13),
    ("1 Ruble 1961", 1), ("20 Demo Dollars", 20), ("0.5 Dollar", 0.5), ("2,5 Euro", 2.5), ("1/2 Penny", 0.5),
    ("5 Million Mark", 5e6), ("Dollar", None), (None, None),
])
def test_face_values_are_read_with_separators_and_number_words(text, value):
    from app.domain.denomination import face_value as _number

    assert _number(text) == value
