"""Regressions for results dropped or misrouted in manual testing (offline; no network, no paid model).

Synthetic records and scripted model answers only: a kopek spelling that did not count as a smaller unit, zero euro
notes read as the Eurozone, an overview that threw away the country's whole page, one uncertain year searched alone,
and a currency's plastic tokens listed as its ordinary coins.
"""

import pytest

from app.agent.schemas import CriteriaUpdate, CurrencyOverview, Identification, ResultRef, SearchCriteria
from app.domain.denomination import compare_denominations
from app.domain.objective import SearchMode, SearchObjective
from app.services import dialogue
from tests import manual_cases as m
from tests.test_behaviour import side_note
from tests.test_numista import turn as open_budget  # noqa: F401 (autouse fixture: an open turn budget)
from tests.test_scenarios import FixtureCatalog


# --- 1. Kopek spellings ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ours, theirs, verdict", [
    ("1 kopeika", "1 Ruble", "conflict"),
    ("1 kopeika", "1 Kopek", "match"),
    ("3 kopeiki", "3 Kopeks", "match"),
    ("1 rubleu", "1 Ruble", "match"),
])
def test_kopeika_is_a_kopek_and_never_a_ruble(ours, theirs, verdict):
    assert compare_denominations(ours, theirs) == verdict


# --- 2. Zero euro notes ------------------------------------------------------------------------------------------
@pytest.fixture
def catalog_of(chat):
    def use(items):
        catalog = FixtureCatalog(items)
        chat.graph_deps.catalog = catalog
        chat.service._catalog = catalog
        return catalog
    return use


def zero_euro_suggestion(landmark: str) -> Identification:
    return Identification(title=f"0 Euro - {landmark}", country="Zero euro souvenir notes", denomination="0",
                          currency="Euro", year_from=2018, year_to=2018, obverse=landmark, description="Scripted.")


@pytest.mark.parametrize("text, update, landmark, countries", [
    ("0 euro banknote with Brandenburger Tor",
     {"place": "euro banknote", "denomination": "0 euro", "currency": "euro",
      "sides": [{"features": ["Brandenburger Tor"]}]}, "Brandenburger Tor", ["zero_euro"]),
    ("Zero euro banknote about Ukraine",
     {"place": "Ukraine", "denomination": "0 euro", "currency": "euro"}, "Kyiv Pechersk Lavra Ukraine",
     ["zero_euro", "ua"]),
])
def test_a_zero_euro_note_is_the_souvenir_issuer_and_its_suggestions_stay(chat, catalog_of, text, update, landmark,
                                                                          countries):
    catalog_of([])  # the catalog has nothing for it
    chat.start()
    chat.brain.identifications = [zero_euro_suggestion(landmark)]
    chat.say(text, intent="describe", search_mode="identification", criteria_update=update)
    criteria = SearchCriteria(**chat.state()["criteria"])
    assert criteria.countries == countries and "eu" not in criteria.related_countries
    refs = [ResultRef(**r) for r in chat.state()["results"]]
    assert [r.source for r in refs] == ["ai"]  # never dropped as a country conflict
    assert refs[0].identification.title == f"0 Euro - {landmark}"


def test_zero_euro_note_names_beat_the_eurozones_euro_banknote():
    from app.agent import countries
    assert countries.find_places("0 euro banknote", None, None).countries == ["zero_euro"]
    assert countries.find_places("zero euro note", None, None).countries == ["zero_euro"]
    assert countries.find_places("euro banknote", None, None).countries == ["eu"]


def test_browsing_zero_euro_notes_is_one_search_of_their_own_object_type():
    catalog, session = m.zero_euro_numista()
    trace: list[dict] = []
    found = catalog.browse("banknote", ["zero_euro"], "Zero euro souvenir notes", 2015, 2026, trace)
    [params] = session.types_queries()
    assert params["object_type"] == m.ZERO_EUROS and "issuer" not in params and "q" not in params
    assert params["date"] == "2015-2026" and len(found) == len(m.ZERO_EURO_PAGE)
    assert {i.kind for i in found} == {"banknote"} and {i.denomination for i in found} == {"0"}
    assert trace[-1]["hits"] == len(found)


@pytest.mark.parametrize("country, about", [("Zero euro souvenir notes", []), ("Germany", ["de"])])
def test_a_zero_euro_suggestion_is_looked_up_as_a_souvenir_whatever_country_our_model_names(country, about):
    from app.agent import countries, lookup
    guess = zero_euro_suggestion("Brandenburger Tor").model_copy(update={"country": country})
    criteria = SearchCriteria(countries=["zero_euro"], denomination="0 euro")
    plan = lookup.plan_searches("banknote", [guess], criteria,
                                lambda text, *_: countries.find_places(text).countries, [])[0]
    assert plan.method == lookup.BY_COUNTRY and plan.codes == ["zero_euro", *about]
    assert plan.words == "Brandenburger Tor"  # the customer named nothing on it: our only hypothesis does


def test_a_landmark_the_customer_named_wins_and_several_hypotheses_name_none():
    from app.agent.lookup import _landmark
    guesses = [zero_euro_suggestion("Eiffel Tower"), zero_euro_suggestion("Louvre")]
    assert _landmark(SearchCriteria(), guesses) == ""
    said = SearchCriteria(sides=[{"features": ["the portrait of a very long description here", "Louvre pyramid"]}])
    assert _landmark(said, guesses) == "Louvre pyramid"


# --- 3. Currency overviews ---------------------------------------------------------------------------------------
BELARUS = [side_note(f"by-{i}", "Belarus", value, "Rubles", year, title=f"{value} Rubles {year}")
           for i, (value, year) in enumerate([("1", "1992"), ("5", "2000"), ("100", "2009"), ("50", "2016")])]


def overview_of_belarus(chat, catalog_of, words, **update):
    catalog_of(BELARUS)
    chat.brain.overview_info = CurrencyOverview(country="Belarus", currency="Zaichik", catalog_words=words)
    chat.start()
    chat.say("Belarusian banknotes from 1966 to 2016", intent="describe", search_mode="currency_overview",
             criteria_update={"place": "Belarus", "year_from": 1966, "year_to": 2016, **update})
    return chat.state()


def test_an_overview_keeps_the_countrys_page_when_no_currency_word_fits(chat, catalog_of):
    state = overview_of_belarus(chat, catalog_of, ["Zaichik"])  # our model's word for it: no title uses it
    assert {r["id"] for r in state["results"]} == {i.id for i in BELARUS}
    assert state["last_search"]["currency_filter"]


def test_a_currency_the_customer_named_still_filters_the_overview(chat, catalog_of):
    state = overview_of_belarus(chat, catalog_of, ["Zaichik"], currency="Zloty")
    assert not state.get("results")  # their own currency: nothing of another one is shown instead


def test_an_uncertain_single_year_is_searched_with_years_around_it(chat, catalog_of):
    catalog_of(BELARUS)
    chat.brain.overview_info = CurrencyOverview(country="Belarus", currency="Belarusian ruble",
                                                catalog_words=["Rubles"])
    chat.start()
    chat.say("Belarusian banknotes from approximately 2015", intent="describe", search_mode="currency_overview",
             criteria_update={"place": "Belarus", "year_from": 2015, "year_to": 2015,
                              "uncertain_fields": ["period"]})
    state = chat.state()
    assert state["last_search"]["years"] == [2010, 2020]
    assert {r["id"] for r in state["results"]} == {"by-3"}  # 2016: not lost to the single year 2015


# --- 4. A material or category within a currency -----------------------------------------------------------------
TRANSNISTRIA = SearchCriteria(countries=["transnistria"], material="plastic", category="tokens")


@pytest.mark.parametrize("proposed, objective", [
    (SearchMode.CURRENCY_OVERVIEW, SearchObjective()),
    (None, SearchObjective(mode=SearchMode.CURRENCY_OVERVIEW)),  # said while a currency's list is shown
])
def test_a_material_or_category_of_a_currency_is_a_thematic_search(proposed, objective):
    result = dialogue.apply_turn(objective, SearchCriteria(), TRANSNISTRIA, CriteriaUpdate(
        place="Transnistria", material="plastic", category="tokens"), "Transnistria, plastic tokens which served "
        "as coins", proposed, lambda _: [])
    assert result.objective.mode == SearchMode.THEMATIC_SEARCH
    assert result.objective.required_themes() == ["plastic", "tokens"]
    assert "material_narrows_overview" in result.changes["codes"]


def test_a_currency_overview_without_a_material_stays_an_overview():
    result = dialogue.apply_turn(SearchObjective(), SearchCriteria(), SearchCriteria(countries=["transnistria"]),
                                 CriteriaUpdate(place="Transnistria"), "Transnistrian coins in general",
                                 SearchMode.CURRENCY_OVERVIEW, lambda _: [])
    assert result.objective.mode == SearchMode.CURRENCY_OVERVIEW and not result.objective.themes
