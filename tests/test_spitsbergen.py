"""Spitsbergen as an issuer of its own: both spellings, whichever the catalog uses, and no conflict with the countries whose
money was used there. The catalog's answers are synthetic. As Numista has it (checked on 2026-12-23): the issuer's name is
"Spitsbergen", its code "spitzbergen", and its 25 roubles are filed under Coins."""
import pytest

from app.agent import countries, evidence
from app.agent.compare import LocalComparator
from app.agent.numista import NumistaCatalog
from app.agent.schemas import Identification, ItemDetails, SearchCriteria
from app.domain.objective import SearchObjective
from app.services import evaluation, search_results

COINS, EXONUMIA = 147, 143
TYPES = [{"id": COINS, "name": "Coins"}, {"id": EXONUMIA, "name": "Exonumia"}]
ISSUERS = [{"code": "norway", "name": "Norway", "level": 1}, {"code": "russia", "name": "Russia", "level": 1}]


class Transport:
    """/types filters by object type (or category), issuer, years and title words, as the real one does."""

    def __init__(self, name, filed_under="coin"):
        self.filed_under = filed_under
        self.issuers = [*ISSUERS, {"code": "spitzbergen", "name": name, "level": 2}]
        self.sent = []

    def get(self, path, params, family):
        self.sent.append((path, dict(params or {})))
        if path == "/issuers":
            return {"issuers": self.issuers}
        if path == "/object_types":
            return {"object_types": TYPES}
        token = {"id": 1, "title": "25 Roubles (Arktikugol)", "category": self.filed_under, "min_year": 1993,
                 "max_year": 1993, "issuer": self.issuers[2],
                 "object_type": TYPES[0] if self.filed_under == "coin" else TYPES[1]}
        low, _, high = params.get("date", "1-9999").partition("-")
        fits = (params.get("object_type", token["object_type"]["id"]) == token["object_type"]["id"]
                and params.get("category", self.filed_under) == self.filed_under
                and params.get("issuer", "spitzbergen") == "spitzbergen" and int(low) <= 1993 <= int(high or low)
                and set(params.get("q", "").lower().split()) <= {"25", "roubles", "arktikugol"})
        return {"types": [token] if fits else [], "count": int(fits)}


@pytest.mark.parametrize("name", ["Spitsbergen", "Spitzbergen", "Svalbard"])
@pytest.mark.parametrize("said", ["Spitsbergen", "Spitzbergen", "Svalbard", "Arktikugol", "АРКТИКУГОЛЬ"])
def test_every_spelling_leads_to_the_catalogs_issuer(name, said):
    place = countries.find_places(said, 1993, 1993)
    assert place.countries == ["spitsbergen"]
    transport = Transport(name)
    catalog = NumistaCatalog("k", transport=transport)
    found = catalog.browse("coin", place.countries, "Spitsbergen", 1993, 1993, [])
    assert [i.id for i in found] == ["numista-1"]
    [query] = [p for path, p in transport.sent if path == "/types"]
    assert query["issuer"] == "spitzbergen" and query["object_type"] == COINS
    transport.sent.clear()
    found = catalog.search("coin", SearchCriteria(countries=place.countries, related_countries=place.related, denomination="25",
                                                  year_from=1993, year_to=1993))
    assert [i.id for i in found] == ["numista-1"]
    assert [p["issuer"] for path, p in transport.sent if path == "/types"] == ["spitzbergen"]


@pytest.mark.parametrize("kind, filed_under, listed", [("coin", "coin", 1), ("coin", "exonumia", 0), ("banknote", "coin", 0)])
def test_the_synthetic_catalog_keeps_to_the_type_asked_for(kind, filed_under, listed):
    """A coin search returns nothing filed elsewhere: a record of another type here would hide a wrong filter."""
    catalog = NumistaCatalog("k", transport=Transport("Spitsbergen", filed_under))
    assert len(catalog.browse(kind, ["spitsbergen"], "Spitsbergen", 1993, 1993, [], value="25")) == listed


TOKEN = Identification(title="25 Rubles 1993, Spitsbergen (Arktikugol)", country="Spitsbergen (Arktikugol)",
                       denomination="25 rubles", currency="ruble", year_from=1993, year_to=1993, description="x")
RECORD = ItemDetails(id="1", kind="coin", title="25 Roubles (Arktikugol)", country="Spitsbergen", years="1993",
                     denomination="25 Roubles", currency="", short_description="", obverse="", reverse="")


@pytest.mark.parametrize("place, conflicts", [("ru", []), ("no", []), ("spitsbergen", []), ("ua", ["country"])])
def test_a_token_of_spitsbergen_may_be_called_russian_or_norwegian(place, conflicts):
    criteria = SearchCriteria(countries=[place], denomination="25 rubles", year_from=1993, year_to=1993)
    assert search_results.candidate_conflicts(TOKEN, criteria, SearchObjective(), "coin") == conflicts
    [ranked], _ = evaluation.evaluate([(RECORD, None, 0)], criteria, [], "coin")
    assert evaluation.claim_check(ranked)[1] == conflicts
    assert evidence.compatible("25", "Spitsbergen", "25", countries.name_of(place)) is not bool(conflicts)


def test_the_hypothesis_is_linked_to_the_record_under_either_name():
    [comparison] = LocalComparator().compare([TOKEN], [RECORD.model_copy(update={"country": "Spitzbergen"})])
    assert comparison.identification == 0 and "same country" in comparison.reasons


def test_two_countries_still_disagree():
    assert countries.may_be_one_place(["ru"], ["spitsbergen"]) and countries.may_be_one_place(["spitsbergen"], ["ru"])
    for pair in (["ru", "ua"], ["soviet_union", "ru"], ["ru", "no"], ["spitsbergen", "de"]):
        assert not countries.may_be_one_place(pair[:1], pair[1:]), pair
