"""NumistaCatalog against canned answers in the format of the Numista API v3 documentation (no network)."""

import pytest

from app.agent import countries
from app.agent.catalog import CatalogError
from app.agent.numista import NumistaCatalog
from app.agent.schemas import SearchCriteria, SideDescription
from app.services import budget
from app.services.budget import BudgetLimits, NoActiveBudget, TurnBudget
from app.services.quota import InMemoryQuota, QuotaPolicy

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
        self.redirects = []
        self.search_results = search_results if search_results is not None else [[hit(TYPE_420), hit(TYPE_419)]]

    def get(self, url, params=None, timeout=None, allow_redirects=True):
        self.redirects.append(allow_redirects)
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


def catalog(session, quota=None):
    return NumistaCatalog("test-key", session=session, quota=quota)


@pytest.fixture(autouse=True)
def turn():
    """Every catalog call needs an open turn budget; this one is generous (the budget tests open their own)."""
    limits = BudgetLimits(catalog_search=20, catalog_metadata=20, catalog_details=20, catalog_figures=20)
    with budget.opened(TurnBudget(limits)) as opened:
        yield opened


def test_description_search_is_one_request_by_issuer_and_years_and_fetches_no_details():
    session = FakeSession()
    criteria = SearchCriteria(countries=["ca"], denomination="5", currency="Cents", year_from=1858, year_to=1901,
                              sides=[SideDescription(claimed_side="reverse", features=["laurel wreath"])])
    results = catalog(session).search("coin", criteria, limit=5, trace=[])
    [params] = [p for path, p in session.calls if path == "/types"]
    assert params["issuer"] == "canada" and params["date"] == "1858-1901" and params["object_type"] == 147
    assert "q" not in params  # a known issuer: its page for the years, ranked locally (no narrow text first)
    assert results[0].id == "numista-420" and results[0].record == "summary"
    assert results[0].denomination == "5" and not results[0].obverse  # summary: face value from the title only
    assert not [path for path, _ in session.calls if path.startswith("/types/")]  # details only for a card
    assert session.headers["Numista-API-Key"] == "test-key"


def test_without_a_known_issuer_the_description_is_the_text_query():
    session = FakeSession(search_results=[[hit(TYPE_420)]])
    catalog(session).search("coin", SearchCriteria(denomination="5", currency="Cents"), limit=5)
    [params] = [p for path, p in session.calls if path == "/types"]
    assert params["q"] == "5 Cents" and "issuer" not in params


def test_number_lookup_is_one_request_and_never_copies_the_number_onto_the_hit():
    session = FakeSession(search_results=[[hit(TYPE_420)]])
    trace = []
    [item] = catalog(session).find_by_number("coin", ["ca"], "Canada", "KM#2", trace)
    params = [p for path, p in session.calls if path == "/types"]
    assert params == [{"lang": "en", "count": 50, "object_type": 147, "catalogue": 3, "issuer": "canada", "number": "2"}]
    assert item.id == "numista-420" and not item.short_description
    assert item.catalog_ids.krause is None and item.requested_number == "2"  # asked, not verified
    # The trace: our parameters (our country code), never Numista's issuer code or object type id.
    assert trace == [{"query": {"number": "2", "count": 50, "countries": ["ca"]}, "hits": 1, "coverage": "complete",
                      "total": 1}]


def test_a_number_variant_is_looked_up_exactly_once():
    session = FakeSession(search_results=[[], [hit(TYPE_420)]])
    assert catalog(session).find_by_number("banknote", ["ca"], "Canada", "P-222a", []) == []
    numbers = [(p["catalogue"], p["number"]) for path, p in session.calls if path == "/types"]
    assert numbers == [(931, "222a")]  # no hidden retry with "222": that is another note


def test_browse_is_one_request_per_country_and_needs_a_country():
    session = FakeSession(search_results=[[hit(TYPE_420), hit(TYPE_419)]])
    items = catalog(session).browse("coin", ["ca"], "Canada", 1858, 1910, [])
    [params] = [p for path, p in session.calls if path == "/types"]
    assert params["issuer"] == "canada" and params["date"] == "1858-1910" and "q" not in params
    assert [i.id for i in items] == ["numista-420", "numista-419"]
    empty = FakeSession()
    assert catalog(empty).browse("coin", [], "", None, None, []) == [] and empty.calls == []


def test_browse_with_a_face_value_asks_only_for_that_value_in_the_same_one_request():
    session = FakeSession(search_results=[[hit(TYPE_420)]])
    trace = []
    catalog(session).browse("banknote", ["ca"], "Canada", None, None, trace, value="10")
    [params] = [p for path, p in session.calls if path == "/types"]
    assert params["issuer"] == "canada" and params["q"] == "10" and "date" not in params
    assert trace[-1]["query"]["q"] == "10"  # our own parameter, in the developer log


def test_a_search_sends_one_request_even_when_nothing_is_found():
    session = FakeSession(search_results=[[], [hit(TYPE_420)]])
    assert catalog(session).search("coin", SearchCriteria(countries=["ca"], denomination="7 Shillings"), limit=5) == []
    assert len([p for path, p in session.calls if path == "/types"]) == 1


def test_details_card_fields_and_no_cache():
    session = FakeSession()
    numista = catalog(session)
    item = numista.get("numista-420")
    assert item.kind == "coin" and item.country == "Canada" and item.years == "1858-1901" and item.record == "full"
    assert item.catalog_ids.numista == "N#420" and item.catalog_ids.krause == "KM#2"
    assert item.catalog_ids.others == ["Schön 2"]
    assert item.mintage is None  # the issues (printed / minted numbers) would be a second request: not asked
    assert [path for path, _ in session.calls] == ["/types/420"]  # the card: one request
    assert "VICTORIA DEI GRATIA REGINA. CANADA" in item.obverse
    assert item.currency == "Canadian dollar" and item.dimensions == "15.494 mm, 1.167 g"


def test_issuers_are_matched_to_our_countries_locally_and_kept_short_term():
    session = FakeSession(search_results=[[hit(TYPE_420)], [hit(TYPE_420)]])
    numista = catalog(session)
    numista.search("coin", SearchCriteria(countries=["ca"]), limit=5)
    numista.search("coin", SearchCriteria(countries=["ca"], year_from=1900), limit=5)
    assert [path for path, _ in session.calls].count("/issuers") == 1


def test_region_without_country_filters_issuers_locally():
    session = FakeSession(search_results=[[hit(TYPE_420)]])
    assert catalog(session).search("coin", SearchCriteria(regions=["europe"], year_from=1860), limit=5) == []
    session = FakeSession(search_results=[[hit(TYPE_420)]])
    found = catalog(session).search("coin", SearchCriteria(regions=["north_america"], year_from=1860), limit=5)
    assert [r.id for r in found] == ["numista-420"]


def test_the_issuer_is_chosen_by_the_search_period():
    # Two Numista issuers for one country: the search period picks the one whose years overlap it.
    issuers = {"de": [{"code": "old-issuer", "level": 1, "years": (1871, 1948), "named": True},
                      {"code": "new-issuer", "level": 1, "years": (1990, None), "named": True}]}
    assert NumistaCatalog._issuer_of("de", issuers, {}, 1995, 2000) == "new-issuer"
    assert NumistaCatalog._issuer_of("de", issuers, {}, 1923, 1923) == "old-issuer"


def test_the_countrys_own_issuer_stays_while_our_data_says_it_existed():
    # The catalog names its issuer with years that end a year before our data does (a state's dates, not its
    # notes'): within our data's years, the own issuer and not the related one; after them, the related one.
    issuers = {"rsfsr": [{"code": "own-issuer", "level": 3, "years": (1917, 1922), "named": True}],
               "soviet_union": [{"code": "related-issuer", "level": 3, "years": None, "named": True}]}
    assert countries.country("rsfsr").active_in(1923, 1923)
    assert NumistaCatalog._issuer_of("rsfsr", issuers, {}, 1923, 1923) == "own-issuer"
    assert NumistaCatalog._issuer_of("rsfsr", issuers, {}, 1925, 1925) == "related-issuer"
    assert NumistaCatalog._issuer_of("soviet_union", issuers, {}, 1923, 1923) == "related-issuer"  # the fallback


def test_unknown_ids_and_errors():
    numista = catalog(FakeSession())
    assert numista.get("numista-999") is None
    assert numista.get("demo-bn-10") is None

    class QuotaSession(FakeSession):
        def get(self, url, params=None, timeout=None, allow_redirects=True):
            self.calls.append(url)
            return FakeResponse(429, {"error_message": "quota"})

    session = QuotaSession()
    numista = catalog(session)
    with pytest.raises(CatalogError) as error:
        numista.get("numista-420")
    assert error.value.reason == "rate_limited"
    with pytest.raises(CatalogError):  # paused after a 429: nothing more is sent
        numista.get("numista-419")
    assert len(session.calls) == 1


# --- The metered transport: budgets, quota, no retries ---------------------------------------------------------
def test_no_request_without_an_open_turn_budget():
    session = FakeSession()
    numista = catalog(session)
    with budget.opened(None), pytest.raises(NoActiveBudget):
        numista.get("numista-420")
    assert session.calls == []


def test_one_search_per_turn_and_at_most_one_details_preload():
    session = FakeSession(search_results=[[hit(TYPE_420)], [hit(TYPE_419)]])
    numista = catalog(session)
    with budget.opened(TurnBudget(BudgetLimits())):
        numista.browse("coin", ["ca"], "Canada", 1858, 1910, [])
        with pytest.raises(CatalogError) as error:  # a second search in the same turn
            numista.browse("coin", ["ca"], "Canada", 1900, 1910, [])
        assert error.value.reason == "budget_catalog_search"
        assert numista.get("numista-420").id == "numista-420"  # one confident match may be preloaded
        with pytest.raises(CatalogError):  # but never a second one in the same turn
            numista.get("numista-419")
    assert [path for path, _ in session.calls].count("/types") == 1
    with budget.opened(TurnBudget(BudgetLimits().for_details())):
        assert numista.get("numista-420").id == "numista-420"


def test_identical_requests_in_one_turn_are_sent_once():
    session = FakeSession()
    numista = catalog(session)
    assert numista.get("numista-420").id == numista.get("numista-420").id
    assert [path for path, _ in session.calls] == ["/types/420"]


def test_the_quota_refuses_before_anything_is_sent():
    session = FakeSession()
    quota = InMemoryQuota(QuotaPolicy(monthly_limit=101, safety_reserve=100, user_daily_limit=40))
    numista = catalog(session, quota)
    numista.get("numista-420")
    with pytest.raises(CatalogError) as error:
        numista.get("numista-419")
    assert error.value.reason == "quota_monthly" and [p for p, _ in session.calls] == ["/types/420"]


def test_the_usage_offset_counts_requests_used_elsewhere():
    from app.services.quota import period_of
    from config import NumistaLimits
    from datetime import UTC, datetime

    period = period_of(datetime.now(UTC))
    limits = NumistaLimits(monthly=2000, safety_reserve=100, customer_daily=40)
    policy = QuotaPolicy.from_settings(limits, f"{period}:1900")
    assert policy.usable(period) == 0
    with pytest.raises(ValueError):
        QuotaPolicy.from_settings(limits, "300")


def test_timeouts_and_errors_are_not_retried():
    import requests

    class Broken(FakeSession):
        def get(self, url, params=None, timeout=None, allow_redirects=True):
            self.calls.append(url)
            raise requests.Timeout("slow")

    session = Broken()
    with pytest.raises(CatalogError) as error:
        catalog(session).get("numista-420")
    assert error.value.reason == "timeout" and len(session.calls) == 1


def test_redirects_are_never_followed():
    session = FakeSession()
    catalog(session).get("numista-420")
    assert session.redirects == [False]


def test_several_printings_in_one_year_are_added_up():
    issues = [{"year": 1961, "mintage": 100}, {"year": 1961, "mintage": 50}, {"year": 1991, "mintage": 10}]
    assert NumistaCatalog._mintage(issues) == "1961: 150 (2 printings); 1991: 10; total 160"


def test_the_issuer_period_is_not_shown_as_the_items_years():
    from app.agent.numista import _display_issuer

    assert _display_issuer({"issuer": {"name": "Zimbabwe (1980-date)"}}) == "Zimbabwe"
    assert _display_issuer({"issuer": {"name": "Germany (1871-1918)"}}) == "Germany"
    assert _display_issuer({"issuer": {"name": "Saint Helena (British)"}}) == "Saint Helena (British)"
    assert _display_issuer({}) == ""
