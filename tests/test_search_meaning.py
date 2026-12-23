"""What the customer meant: a typing slip is corrected but no word is turned into another motif or country, more
precise details do not undo a rejection, and one request has one key whatever the wording."""

from types import SimpleNamespace

import pytest

from app.agent.nodes import messages
from app.agent.schemas import CatalogIds, CriteriaUpdate, CurrencyOverview, Identification, SearchCriteria
from app.tools.graph import make_graph_tools
from app.domain.objective import ConstraintStatus, SearchObjective
from app.knowledge.themes import expand, stems
from app.services import search_flow
from tests.test_graph import OUR_50
from tests.test_review_agent import FIVE


# --- Motifs -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("word, theme", [
    ("squarrel", "squirrel"), ("squirel", "squirrel"), ("elefant", "elephant"), ("elephnat", "elephant"),
    ("tigre", "tiger"), ("hrose", "horse"), ("aeroplne", "aircraft"), ("moutain", "mountain"),
    ("steam locomotve", "steam_locomotive"), ("churches", "church")])
def test_a_typing_slip_finds_its_motif(word, theme):
    found, right = expand(word), expand(theme.replace("_", " "))
    assert found.theme_id == right.theme_id is not None


@pytest.mark.parametrize("word", [
    "house", "bride", "plant", "planet", "place", "plate", "panel", "trigger", "timer", "shake", "share", "trail",
    "twain", "burst", "boast", "bully", "bullet", "eager", "elegant", "airline", "maintain", "heard", "steam trail"])
def test_another_word_keeps_its_own_meaning(word):
    found = expand(word)
    assert (found.theme_id, found.matched_by) == (None, "none") and found.alternatives() == [frozenset(word.split())]


def test_the_customers_own_spelling_still_counts():
    assert frozenset({"squarrel"}) in expand("squarrel").alternatives() and "squarrel" not in expand("squirrel").same
    assert "church" in stems("two churches")


# --- Places -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("said, found", [
    ("Ukrane", ["ua"]), ("a note from Ukrane", ["ua"]), ("it is from the Ukrane, 1961", ["ua"]),
    ("a finlend house on the front", []), ("mostly polandish columns", []), ("green, a germen shepherd", [])])
def test_a_misspelt_country_is_guessed_only_where_a_place_is_said(said, found):
    deps = SimpleNamespace(tools=make_graph_tools(None))
    assert messages.named_places(deps, SearchCriteria(), CriteriaUpdate(), said)["countries"] == found


def test_an_uncertain_period_does_not_rule_out_the_place_of_a_hypothesis():
    deps = SimpleNamespace(tools=make_graph_tools(None))
    guess = Identification(title="5 Rubles 1961", country="Soviet Union", denomination="5 rubles", description="")
    said = SearchCriteria(year_from=2005, year_to=2005)
    unsure = SearchObjective(statuses={"period": ConstraintStatus.UNCERTAIN})
    planning, place_from = search_flow.planning_criteria(deps, said, [guess], unsure)
    assert (planning.countries, planning.year_from, place_from) == (["soviet_union"], None, "hypotheses")


# --- Rejections -------------------------------------------------------------------------------------------------------
def comes_back(before: dict, after: dict) -> bool:
    basis = search_flow.rejection_basis(SearchCriteria(**before))
    state = {"rejected_item_ids": ["n1"], "rejected_under": {"n1": basis}}
    old = {"rejected_item_ids": ["n1"], "rejected_under": {"n1": {k: v for k, v in basis.items() if k != "years"}}}
    found = bool(search_flow.reconsidered(state, SearchCriteria(**after)))
    assert bool(search_flow.reconsidered(old, SearchCriteria(**after))) == found  # a chat saved earlier: the same
    return found


@pytest.mark.parametrize("before, after", [
    ({"era": "current"}, {"year_from": 2010, "year_to": 2010}), ({"era": "old"}, {"year_from": 1923, "year_to": 1923}),
    ({"year_from": 1920, "year_to": 1929}, {"year_from": 1923, "year_to": 1923}),
    ({"year_from": 1923, "year_to": 1923}, {"year_from": 1920, "year_to": 1929}),
    ({"era": "unknown"}, {"year_from": 1923, "year_to": 1923}),
    ({"denomination": "100"}, {"denomination": "100 mark"}), ({"denomination": "1000 mark"}, {"denomination": "1.000"}),
    ({"currency": "mark"}, {"currency": "German mark"}), ({"regions": ["europe"]}, {"countries": ["de"]}),
    ({"catalog_number": "P-222"}, {"catalog_number": "P-222a"}), ({"countries": ["de", "at"]}, {"countries": ["de"]})])
def test_a_more_precise_detail_does_not_undo_a_rejection(before, after):
    assert not comes_back(before, after)


@pytest.mark.parametrize("before, after", [
    ({"era": "current"}, {"year_from": 1950, "year_to": 1950}), ({"era": "current"}, {"era": "old"}),
    ({"year_from": 1961, "year_to": 1961}, {"year_from": 1991, "year_to": 1991}),
    ({"denomination": "100 mark"}, {"denomination": "50 mark"}), ({"denomination": "5 rubles"},
                                                               {"denomination": "5 kopeks"}),
    ({"currency": "mark"}, {"currency": "ruble"}), ({"countries": ["de"]}, {"countries": ["at"]}),
    ({"regions": ["europe"]}, {"countries": ["in"]}), ({"catalog_number": "P-22"}, {"catalog_number": "P-222"})])
def test_a_corrected_detail_does(before, after):
    assert comes_back(before, after)


def test_until_a_year_is_a_period():
    basis = search_flow.rejection_basis(SearchCriteria(year_to=1996))
    state = {"rejected_item_ids": ["n1"], "rejected_under": {"n1": basis}}
    assert not search_flow.reconsidered(state, SearchCriteria(year_from=1980, year_to=1980))
    assert search_flow.reconsidered(state, SearchCriteria(year_from=2005, year_to=2005))


def test_a_checked_suggestion_is_rejected_with_its_catalog_record(chat):
    own = OUR_50.model_copy(update={"pick": "P-D99"})
    chat.brain.identifications = [own]
    items = dict(chat.catalog._items)
    chat.catalog._items.clear()
    chat.start()
    chat.say(intent="describe", criteria_update={**FIVE, "denomination": "50"})
    [suggestion] = chat.state()["results"]
    record = items["demo-bn-50"]
    chat.catalog._items["demo-bn-50"] = record.model_copy(
        update={"catalog_ids": CatalogIds(numista=record.catalog_ids.numista, pick="P-D99")})
    chat.memory.forget(chat.id)
    chat.service.verify("user-1", chat.id, 1)
    assert chat.state()["results"][0]["catalog_item"] == "demo-bn-50"
    reply = chat.service.not_mine("user-1", chat.id, 1)
    assert chat.state()["rejected_item_ids"] == [suggestion["id"], "demo-bn-50"] and reply["not_mine"] == [1]
    chat.memory.forget(chat.id)
    chat.say(intent="refine", criteria_update={"material": "paper"})
    state = chat.state()  # found again and left out: nothing new to list
    assert state["last_search"]["left_out"] == 1 and state["catalog_hits"] == []


# --- One request, one key ---------------------------------------------------------------------------------------------
def test_an_overview_asked_in_other_words_is_one_request(chat, monkeypatch):
    asked, browse = [], chat.catalog.browse
    monkeypatch.setattr(chat.catalog, "browse", lambda *a, **k: (asked.append(a[1:5]), browse(*a, **k))[1])
    chat.start()
    for country in ("Ukraine", "Ukraine (UNR)"):
        chat.brain.overview_info = CurrencyOverview(country=country, currency="hryvnia", catalog_words=["hryven"],
                                                    year_from=1996)
        chat.say(intent="describe", search_mode="currency_overview",
                 criteria_update={"place": "Ukraine", "currency": "hryvnia"})
    assert len(asked) == 1
