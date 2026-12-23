"""Spitsbergen as an issuer of its own: both spellings, whichever the catalog uses, and no conflict with the countries whose
money was used there. The catalog's answers are synthetic; the issuer code "spitzbergen" is the one Numista uses."""
import pytest

from app.agent import countries, evidence
from app.agent.compare import LocalComparator
from app.agent.numista import NumistaCatalog
from app.agent.schemas import Identification, ItemDetails, SearchCriteria
from app.domain.objective import SearchObjective
from app.services import evaluation, search_results

ISSUERS = [{"code": "norway", "name": "Norway", "level": 1}, {"code": "russia", "name": "Russia", "level": 1}]


class Transport:
    def __init__(self, name):
        self.issuers = [*ISSUERS, {"code": "spitzbergen", "name": name, "level": 2}]
        self.sent = []

    def get(self, path, params, family):
        self.sent.append((path, dict(params or {})))
        if path == "/issuers":
            return {"issuers": self.issuers}
        found = [{"id": 1, "title": "25 Roubles (Arktikugol)", "category": "exonumia", "min_year": 1993, "max_year": 1993,
                  "issuer": self.issuers[2]}]
        return {"types": found if (params or {}).get("issuer") == "spitzbergen" else [], "count": 1}


@pytest.mark.parametrize("name", ["Spitsbergen", "Spitzbergen", "Svalbard"])
@pytest.mark.parametrize("said", ["Spitsbergen", "Spitzbergen", "Svalbard", "Arktikugol", "АРКТИКУГОЛЬ"])
def test_every_spelling_leads_to_the_catalogs_issuer(name, said):
    place = countries.find_places(said, 1993, 1993)
    assert place.countries == ["spitsbergen"]
    transport = Transport(name)
    catalog = NumistaCatalog("k", transport=transport)
    found = catalog.browse("coin", place.countries, "Spitsbergen", 1993, 1993, [])
    assert [i.id for i in found] == ["numista-1"]
    assert [p["issuer"] for path, p in transport.sent if path == "/types"] == ["spitzbergen"]
    transport.sent.clear()
    catalog.search("coin", SearchCriteria(countries=place.countries, related_countries=place.related, denomination="25",
                                          year_from=1993, year_to=1993))
    assert [p["issuer"] for path, p in transport.sent if path == "/types"] == ["spitzbergen"]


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
