"""NumistaCatalog against canned answers in the format of the Numista API v3 documentation (no network)."""

import pytest

from app.agent.catalog import CatalogError
from app.agent.numista import NumistaCatalog
from app.agent.schemas import SearchCriteria, SideDescription

TYPE_420 = {
    "id": 420, "url": "https://en.numista.com/420", "title": "5 Cents - Victoria",
    "issuer": {"code": "canada", "name": "Canada"}, "min_year": 1858, "max_year": 1901,
    "value": {"text": "5 Cents", "numeric_value": 0.05, "currency": {"id": 44, "name": "Canadian dollar"}},
    "demonetization": {"is_demonetized": False}, "shape": "Round",
    "composition": {"text": "Silver (.925)"},
    "obverse": {"description": "Head of the very young Queen Victoria wearing a laurel wreath, facing left.",
                "lettering": "VICTORIA DEI GRATIA REGINA.\r\nCANADA",
                "picture": "https://en.numista.com/catalogue/photos/canada/1009-original.jpg"},
    "reverse": {"description": "The face value surrounded by two maple boughs and the crown of Queen Victoria",
                "lettering": "5\r\nCENTS\r\n1858",
                "picture": "https://en.numista.com/catalogue/photos/canada/1010-original.jpg"},
    "references": [{"catalogue": {"id": 3, "code": "KM"}, "number": "2"},
                   {"catalogue": {"id": 24, "code": "Schön"}, "number": "2"}],
    "weight": 1.167, "size": 15.494, "category": "coin", "type": "Standard circulation coin",
}
TYPE_419 = {**TYPE_420, "id": 419, "title": "5 Cents - Edward VII", "min_year": 1902, "max_year": 1902,
            "obverse": {"description": "Crowned bust of King Edward VII"}, "reverse": {"description": "Value in wreath"},
            "references": [{"catalogue": {"id": 3, "code": "KM"}, "number": "9"}]}
ISSUES_420 = [{"id": 1, "year": 1858, "mintage": 1500000}, {"id": 2, "year": 1870, "mint_letter": "H", "mintage": 2800000}]


def hit(data):
    return {k: data[k] for k in ("id", "title", "issuer", "min_year", "max_year", "category")}


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body
        self.ok = status < 400

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, search_results=None):
        self.headers = {}
        self.calls = []
        self.search_results = search_results if search_results is not None else [[hit(TYPE_420), hit(TYPE_419)]]

    def get(self, url, params=None, timeout=None):
        path = url.removeprefix("https://api.numista.com/v3")
        self.calls.append((path, dict(params or {})))
        if path == "/object_types":
            return FakeResponse(200, {"object_types": [{"id": 147, "name": "Coins"}, {"id": 1, "name": "Standard",
                                                       "parent": {"id": 147}}, {"id": 200, "name": "Banknotes"}]})
        if path == "/issuers":
            return FakeResponse(200, {"issuers": [{"code": "canada", "name": "Canada", "level": 1},
                                                  {"code": "canada_prov", "name": "Canada, provinces", "level": 2}]})
        if path == "/types":
            types = self.search_results.pop(0) if self.search_results else []
            return FakeResponse(200, {"count": len(types), "types": types})
        types = {"/types/420": TYPE_420, "/types/419": TYPE_419}
        if path in types:
            return FakeResponse(200, types[path])
        if path == "/types/420/issues":
            return FakeResponse(200, ISSUES_420)
        if path == "/types/419/issues":
            return FakeResponse(200, [])
        return FakeResponse(404, {"error_message": "not found"})


def catalog(session):
    return NumistaCatalog("test-key", session=session)


def test_description_search_uses_issuer_years_and_kind_and_fetches_no_details():
    session = FakeSession()
    criteria = SearchCriteria(countries=["ca"], denomination="5", currency="Cents", year_from=1858, year_to=1901,
                              sides=[SideDescription(claimed_side="reverse", features=["laurel wreath"])])
    results = catalog(session).search("coin", criteria, limit=5, trace=[])
    params = next(p for path, p in session.calls if path == "/types")
    assert params["issuer"] == "canada" and params["date"] == "1858-1901" and params["object_type"] == 147
    assert params["q"] == "5 Cents"
    assert results[0].id == "numista-420"
    assert not [path for path, _ in session.calls if path.startswith("/types/")]  # details only for a card
    assert session.headers["Numista-API-Key"] == "test-key"


def test_number_lookup_is_one_request_with_catalogue_number_and_issuer():
    session = FakeSession(search_results=[[hit(TYPE_420)]])
    trace = []
    [item] = catalog(session).find_by_number("coin", ["ca"], "Canada", "KM#2", trace)
    params = [p for path, p in session.calls if path == "/types"]
    assert params == [{"lang": "en", "count": 50, "object_type": 147, "catalogue": 3, "issuer": "canada", "number": "2"}]
    assert item.id == "numista-420" and item.catalog_ids.krause == "KM#2" and not item.short_description
    assert trace == [{"query": {k: v for k, v in params[0].items() if k != "lang"}, "hits": 1}]


def test_number_variant_retries_without_the_letter():
    session = FakeSession(search_results=[[], [hit(TYPE_420)]])
    catalog(session).find_by_number("banknote", ["ca"], "Canada", "P-222a", [])
    numbers = [(p["catalogue"], p["number"]) for path, p in session.calls if path == "/types"]
    assert numbers == [(931, "222a"), (931, "222")]


def test_browse_is_one_request_per_country_and_needs_a_country():
    session = FakeSession(search_results=[[hit(TYPE_420), hit(TYPE_419)]])
    items = catalog(session).browse("coin", ["ca"], "Canada", 1858, 1910, [])
    [params] = [p for path, p in session.calls if path == "/types"]
    assert params["issuer"] == "canada" and params["date"] == "1858-1910" and "q" not in params
    assert [i.id for i in items] == ["numista-420", "numista-419"]
    assert catalog(FakeSession()).browse("coin", [], "", None, None, []) == []


def test_text_too_narrow_retries_with_issuer_only():
    session = FakeSession(search_results=[[], [hit(TYPE_420)]])
    results = catalog(session).search("coin", SearchCriteria(countries=["ca"], denomination="7 Shillings"), limit=5)
    searches = [p for path, p in session.calls if path == "/types"]
    assert "q" in searches[0] and "q" not in searches[1]
    assert [r.id for r in results] == ["numista-420"]


def test_details_card_fields_and_no_cache():
    session = FakeSession()
    numista = catalog(session)
    item = numista.get("numista-420")
    assert item.kind == "coin" and item.country == "Canada" and item.years == "1858-1901"
    assert item.catalog_ids.numista == "N#420" and item.catalog_ids.krause == "KM#2"
    assert item.catalog_ids.others == ["Schön 2"]
    assert item.mintage is None  # the issues (printed / minted numbers) would be a second request: not asked
    assert [path for path, _ in session.calls] == ["/types/420"]  # the card: one request
    assert "VICTORIA DEI GRATIA REGINA. CANADA" in item.obverse
    assert item.currency == "Canadian dollar" and item.dimensions == "15.494 mm, 1.167 g"
    numista.get("numista-420")
    assert len(session.calls) == 2  # no cache here (Numista's terms): reuse is the chat's short-term memory


def test_issuers_are_matched_to_our_countries_locally_and_kept_short_term():
    session = FakeSession(search_results=[[hit(TYPE_420)], [hit(TYPE_420)]])
    numista = catalog(session)
    numista.search("coin", SearchCriteria(countries=["ca"]), limit=5)
    numista.search("coin", SearchCriteria(countries=["ca"]), limit=5)
    assert [path for path, _ in session.calls].count("/issuers") == 1


def test_region_without_country_filters_issuers_locally():
    session = FakeSession(search_results=[[hit(TYPE_420)]])
    assert catalog(session).search("coin", SearchCriteria(regions=["europe"], year_from=1860), limit=5) == []
    session = FakeSession(search_results=[[hit(TYPE_420)]])
    found = catalog(session).search("coin", SearchCriteria(regions=["north_america"], year_from=1860), limit=5)
    assert [r.id for r in found] == ["numista-420"]


def test_unknown_ids_and_errors():
    numista = catalog(FakeSession())
    assert numista.get("numista-999") is None
    assert numista.get("demo-bn-10") is None

    class QuotaSession(FakeSession):
        def get(self, url, params=None, timeout=None):
            return FakeResponse(429, {"error_message": "quota"})

    with pytest.raises(CatalogError, match="quota"):
        catalog(QuotaSession()).get("numista-420")


def test_several_printings_in_one_year_are_added_up():
    issues = [{"year": 1961, "mintage": 100}, {"year": 1961, "mintage": 50}, {"year": 1991, "mintage": 10}]
    assert NumistaCatalog._mintage(issues) == "1961: 150 (2 printings); 1991: 10; total 160"


def test_the_issuer_period_is_not_shown_as_the_items_years():
    from app.agent.numista import _display_issuer

    assert _display_issuer({"issuer": {"name": "Zimbabwe (1980-date)"}}) == "Zimbabwe"
    assert _display_issuer({"issuer": {"name": "Germany (1871-1918)"}}) == "Germany"
    assert _display_issuer({"issuer": {"name": "Saint Helena (British)"}}) == "Saint Helena (British)"
    assert _display_issuer({}) == ""
