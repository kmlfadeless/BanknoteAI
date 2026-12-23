"""General invariants of conversation state, extraction and normalization (offline: scripted analyzer, demo catalog).

- A message may select, ask, compare or ask for more AND state facts: the facts are never lost to the routing.
- Confirmed, uncertain, preferred, withdrawn and unrestricted values are kept apart (constraint statuses).
- A correction replaces; omitted fields keep their values; an explicit face value narrows an overview.
- Rejecting a whole list is respected; a rejected item comes back only after a correction, and the list says why.
- The customer's place wording is kept next to the codes; a region restricts an issuer without replacing it.
- Every structured model answer is read leniently: valid decimal / fractional / zero values never raise.
"""

import pytest

from app.agent import countries, replies
from app.agent.llm import criteria_facts
from app.agent.overview import of_currency, of_value
from app.agent.schemas import (
    CriteriaUpdate,
    CurrencyOverview,
    FirstDescription,
    Identification,
    InputAnalysis,
    ItemDetails,
    NoteName,
    ResultRef,
    SearchCriteria,
    SideDescription,
)
from app.domain.denomination import face_value, same_name, same_unit
from app.domain.objective import ConstraintStatus as S
from app.domain.objective import SearchMode, SearchObjective
from app.domain.ranking import Code
from app.services import dialogue, evaluation, search_flow

LIST = {"place": "Demo Republic", "denomination": "Dollar", "currency": "Demo Dollar", "era": "unknown"}
DEMO_DOLLAR = CurrencyOverview(country="Demo Republic", currency="Demo Dollar", catalog_words=["Demo Dollars"],
                               year_from=2001, year_to=2015)


def texts(reply):
    return [m["text"] for m in reply["messages"]]


def turn(update: dict, before: SearchCriteria | None = None, objective: SearchObjective | None = None,
         text: str = "a longer message with several words", proposed=None, intent="describe"):
    before = before or SearchCriteria()
    update = CriteriaUpdate(**update)
    after = before.merged(update, correction=intent == "correct")
    if update.year_from or update.year_to or update.era:
        after = after.with_period(update.year_from, update.year_to, update.era, False)
    return dialogue.apply_turn(objective or SearchObjective(), before, after, update, text, proposed,
                               lambda words: countries.find_places(words).countries, intent)


# --- Lenient, validated reading of every structured answer ------------------------------------------------------
def test_decimal_fractional_and_zero_values_are_read_without_exceptions():
    assert CriteriaUpdate(denomination=0.5).denomination == "0.5"
    assert CriteriaUpdate(denomination=0).denomination == "0"  # zero is a value, not a missing one
    assert FirstDescription(denomination=2.5).to_analysis().criteria_update.denomination == "2.5"
    assert NoteName(title="Quarter", denomination=0.25).denomination == "0.25"
    assert Identification(title="t", country="c", description="", denomination=1e13).denomination == "10000000000000"
    for text, value in [("0 Euro", 0), ("1/2 Penny", 0.5), ("2½ Shillings", 2.5), ("0.5", 0.5), ("2,5", 2.5),
                        ("1/0 Dollar", None), ("½", 0.5), ("", None)]:
        assert face_value(text) == value


def test_years_are_validated_in_every_structured_answer():
    assert (CriteriaUpdate(year_from="1980", year_to=3000).year_from, CriteriaUpdate(year_to=3000).year_to) \
        == (1980, None)
    reversed_range = CriteriaUpdate(year_from=1995, year_to=1990)
    assert (reversed_range.year_from, reversed_range.year_to) == (1990, 1995)
    overview = CurrencyOverview(country="c", currency="x", year_from=0, year_to="2001",
                                notes=[NoteName(title="n", denomination="1", year_from=1999.0, year_to=12)])
    assert (overview.year_from, overview.year_to) == (None, 2001)
    assert (overview.notes[0].year_from, overview.notes[0].year_to) == (1999, None)
    found = Identification(title="t", country="c", description="", year_from=2010, year_to=1990,
                           unit_aliases=["a", "b", "c", "d", "e"])
    assert (found.year_from, found.year_to, found.unit_aliases) == (1990, 2010, ["a", "b", "c", "d"])


def test_list_numbers_and_field_names_from_the_model_are_read_leniently():
    analysis = InputAnalysis(intent="select", selected_numbers=["#3", 2.0, "two"],
                             criteria_update={"unknown_fields": ["year", "period"]})
    assert analysis.selected_numbers == [3, 2] and analysis.criteria_update.unknown_fields == ["period"]


def test_first_description_keeps_materials_categories_and_other_traits():
    update = FirstDescription(material="polymer", category="commemorative", other=["small", "round window"],
                              uncertain_fields=["country", "nonsense"]).to_analysis().criteria_update
    merged = SearchCriteria().merged(update)
    assert (merged.material, merged.category, merged.other) == ("polymer", "commemorative", ["small", "round window"])
    assert update.uncertain_fields == ["country"]


# --- Merging: corrections replace, omitted fields stay --------------------------------------------------------------
def test_omitted_fields_keep_their_values_and_a_correction_replaces():
    before = SearchCriteria(countries=["ua"], denomination="100 rubles", year_from=1961, year_to=1961,
                            material="paper", sides=[SideDescription(colors=["green"], features=["lion"])])
    after = before.merged(CriteriaUpdate(denomination="50"), correction=True)
    assert after.denomination == "50 rubles"  # a corrected amount keeps the unit given before
    assert (after.countries, after.year_from, after.material) == (["ua"], 1961, "paper")
    recoloured = before.merged(CriteriaUpdate(sides=[{"colors": ["blue"]}]), correction=True)
    assert [c for s in recoloured.sides for c in s.colors] == ["blue"]
    assert [f for s in recoloured.sides for f in s.features] == ["lion"]  # only the corrected detail changes
    added = before.merged(CriteriaUpdate(sides=[{"colors": ["blue"]}]))  # not a correction: one more colour
    assert sorted(c for s in added.sides for c in s.colors) == ["blue", "green"]


def test_an_era_correction_drops_years_that_contradict_it_and_keeps_those_that_fit():
    old = SearchCriteria(year_from=1950, year_to=1950)
    assert old.with_period(None, None, "current", False).year_from is None
    assert old.with_period(None, None, "old", False).year_from == 1950


# --- Constraint statuses -----------------------------------------------------------------------------------------
def test_uncertain_and_preferred_values_are_kept_as_hints_not_requirements():
    result = turn({"place": "Poland", "denomination": "20", "uncertain_fields": ["denomination"]},
                  before=SearchCriteria(countries=["pl"]))
    assert result.criteria.denomination == "20" and result.objective.statuses["denomination"] == S.UNCERTAIN
    assert result.objective.soft_fields() == ["denomination"]
    assert dialogue.statuses(result.objective, result.criteria)["denomination"] == "uncertain"
    confirmed = turn({"denomination": "20"}, before=result.criteria, objective=result.objective)
    assert "denomination" not in confirmed.objective.statuses  # stated again without a hedge: a fact again
    theme = turn({"sides": [{"features": ["bird"]}], "preferred_fields": ["theme"]})
    assert theme.objective.required_themes() == [] and theme.objective.preferred_themes() == ["bird"]


def test_withdrawing_a_value_relaxes_it_and_a_short_reply_never_does():
    before = SearchCriteria(countries=["pl"], year_from=1980, year_to=1980)
    withdrawn = turn({"unknown_fields": ["period"]}, before=before, text="actually I really don't know the year")
    assert withdrawn.criteria.year_from is None and withdrawn.objective.statuses["period"] == S.UNKNOWN
    assert withdrawn.changes["withdrawn"] == ["period"] and withdrawn.material
    softened = turn({"uncertain_fields": ["period"]}, before=before, text="hmm, I'm not sure about the year any more")
    assert softened.criteria.year_from == 1980 and softened.objective.statuses["period"] == S.UNCERTAIN
    assert softened.material  # a requirement became a hint: the search may change
    short = turn({"unknown_fields": ["period"], "answers_last_question": "unknown"}, before=before, text="no idea")
    assert short.criteria.year_from == 1980


def test_an_uncertain_value_is_never_a_contradiction_in_the_ranking():
    item = ItemDetails(id="x", kind="banknote", title="50 Rubles", country="Russia", years="1993", denomination="50",
                       currency="Ruble", short_description="", obverse="", reverse="")
    criteria = SearchCriteria(countries=["ru"], denomination="20", year_from=1980, year_to=1980)
    [hard], _ = evaluation.evaluate([(item, None, 0)], criteria, [], "banknote")
    [soft], _ = evaluation.evaluate([(item, None, 0)], criteria, [], "banknote", soft=["denomination", "period"])
    assert {Code.VALUE_CONFLICT, Code.YEARS_CONFLICT} <= set(hard.evidence) and hard.conflicts == 2
    assert soft.conflicts == 0 and Code.VALUE_CONFLICT not in soft.evidence


def test_a_face_value_named_after_an_overview_turns_it_into_finding_one_item():
    overview = SearchObjective(mode=SearchMode.CURRENCY_OVERVIEW)
    known = SearchCriteria(countries=["ua"], currency="Karbovanets")
    found = turn({"denomination": "50"}, before=known, objective=overview)
    assert found.objective.mode == SearchMode.IDENTIFICATION and found.criteria.denomination == "50"
    still = turn({"denomination": "50"}, before=known, objective=overview, proposed=SearchMode.CURRENCY_OVERVIEW)
    assert still.objective.mode == SearchMode.CURRENCY_OVERVIEW  # "all 50 karbovanets notes": filtered overview
    assert "denomination" not in still.objective.soft_fields()


def test_an_earlier_value_does_not_silently_narrow_a_general_overview():
    known = SearchCriteria(countries=["ua"], currency="Karbovanets", denomination="50")
    broad = turn({"currency": "Karbovanets"}, before=known, proposed=SearchMode.CURRENCY_OVERVIEW,
                 intent="change_search_mode", text="no, show me these notes in general")
    assert broad.objective.mode == SearchMode.CURRENCY_OVERVIEW and broad.criteria.denomination == "50"
    assert broad.objective.soft_fields() == ["denomination"]  # kept as a preference, not a filter


# --- Currency names and values ------------------------------------------------------------------------------------
def overview_item(title, value):
    return ItemDetails(id=title, kind="banknote", title=title, country="x", years="1990", denomination=value,
                       currency="", short_description="", obverse="", reverse="")


def test_currency_names_match_across_diacritics_and_grammatical_forms():
    items = [overview_item("10 Złotych", "10 Złotych"), overview_item("5 Korun", "5 Korun"),
             overview_item("1 Pengő", "1 Pengő"), overview_item("1 Leu", "1 Leu")]
    assert [i.title for i in of_currency(items, ["Zloty"])] == ["10 Złotych"]
    assert [i.title for i in of_currency(items, ["Koruna"])] == ["5 Korun"]
    assert [i.title for i in of_currency(items, ["Pengo"])] == ["1 Pengő"]
    assert of_currency(items, ["Lei"]) == []  # short words only exactly: the model's variants add "Leu"
    assert [i.title for i in of_currency(items, ["Lei", "Leu"])] == ["1 Leu"]
    assert same_name("Hryvnia", "hryven") and not same_name("rupee", "rupiah") and not same_name("mark", "denmark")


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_the_name_comparison_uses_nothing_that_python_will_remove():
    assert same_name("koruna", "koruny") and not same_name("dinar", "dollar")
    assert same_unit("øre", "Öre") is True


def test_an_overview_value_filter_keeps_the_amount_and_never_another_unit():
    items = [overview_item("50 Kopeks", "50 Kopeks"), overview_item("50 Rubles", "50 Rubles"),
             overview_item("100 Rubles", "100 Rubles"), overview_item("0 Euro", "0 Euro")]
    assert [i.title for i in of_value(items, "50 rubles")] == ["50 Rubles"]
    assert [i.title for i in of_value(items, "50")] == ["50 Kopeks", "50 Rubles"]
    assert [i.title for i in of_value(items, "0 euro")] == ["0 Euro"]


# --- Rejections -------------------------------------------------------------------------------------------------------
def test_a_rejected_item_returns_only_after_a_correction_of_what_it_was_rejected_under():
    under = SearchCriteria(countries=["ru"], denomination="100", sides=[SideDescription(colors=["green"])])
    state = {"rejected_item_ids": ["a", "b"], "rejected_under": {"a": search_flow.rejection_basis(under)}}
    more = under.model_copy(update={"sides": [SideDescription(colors=["green", "blue"])], "year_from": 1990})
    assert search_flow.still_rejected(state, more) == {"a", "b"}  # more details never undo "not this one"
    relaxed = under.model_copy(update={"denomination": None})
    assert search_flow.still_rejected(state, relaxed) == {"a", "b"}  # nor does a value given up
    corrected = under.model_copy(update={"denomination": "50"})
    assert search_flow.reconsidered(state, corrected) == {"a": ["denomination"]}
    assert search_flow.still_rejected(state, corrected) == {"b"}  # no basis kept (older chats): stays out


def test_a_reconsidered_item_is_explained_in_the_list():
    ref = ResultRef(id="a", number=2, kind="banknote", numista_id="N#1", reconsidered=["denomination"])
    text = replies.results_texts([ref], {"item_kind": "banknote"}, SearchObjective(), countries.name_of, [], False)
    assert "Number 2: you ruled it out earlier" in text["footer"] and "the face value" in text["footer"]


def test_rejecting_the_whole_list_leaves_every_item_out(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    listed = [r["id"] for r in chat.state()["results"]]
    assert len(listed) > 1
    reply = chat.say("none of these", intent="reject", refers_to_all=True)
    assert texts(reply)[0].startswith("clarification")
    assert chat.state()["rejected_item_ids"] == listed and set(chat.state()["rejected_under"]) == set(listed)
    reply = chat.say("it was purple", intent="describe", criteria_update={"sides": [{"colors": ["purple"]}]})
    assert not any(f"{value} Demo Dollars" in texts(reply)[0] for value in (10, 20, 50))  # all ruled out
    assert chat.state()["rejected_item_ids"] == listed


# --- Several things in one message -----------------------------------------------------------------------------------
def test_details_in_a_selection_or_a_question_are_kept(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    chat.say("number 2 is mine, and it is from 2003", intent="select", selected_numbers=[2],
             criteria_update={"year_from": 2003, "year_to": 2003})
    state = chat.state()
    assert state["criteria"]["year_from"] == 2003 and state["selected_item_ids"] == [state["results"][1]["id"]]
    assert state["dialogue"]["kept_for"] == "select"
    reply = chat.say("is number 1 from Ukraine? mine is green", intent="question", selected_numbers=[1],
                     criteria_update={"sides": [{"colors": ["green"]}]})
    assert texts(reply) == ["qa answer"]
    state = chat.state()
    assert any("green" in s["colors"] for s in state["criteria"]["sides"])
    assert "ua" not in state["criteria"]["countries"]  # a country only asked about is not a stated fact


def test_asking_for_more_with_a_new_face_value_searches_with_it(chat):
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    reply = chat.say("show me more, the 50 one", intent="request_more_results", criteria_update={"denomination": "50"})
    assert chat.state()["criteria"]["denomination"] == "50"
    assert chat.state()["results"][0]["id"] == "demo-bn-50" and "50 Demo Dollars" in texts(reply)[0]


def test_an_overview_is_refined_to_the_face_value_the_customer_names(chat):
    chat.brain.overview_info = DEMO_DOLLAR
    chat.start()
    chat.say("what banknotes did the Demo dollar have?", intent="overview",
             criteria_update={"place": "Demo Republic", "currency": "Demo Dollar"})
    assert chat.state()["overview"]
    reply = chat.say("I mean the 50 one", intent="refine", criteria_update={"denomination": "50"})
    state = chat.state()
    assert state["objective"]["mode"] == "identification" and not state["overview"]
    assert state["results"][0]["id"] == "demo-bn-50" and "50 Demo Dollars" in texts(reply)[0]


def test_an_explicit_overview_with_a_face_value_shows_only_that_value(chat):
    chat.brain.overview_info = DEMO_DOLLAR
    chat.start()
    chat.say("all 20 dollar notes of the Demo dollar", intent="describe", search_mode="currency_overview",
             criteria_update={"place": "Demo Republic", "currency": "Demo Dollar", "denomination": "20"})
    state = chat.state()
    assert state["overview"] and [r["id"] for r in state["results"]] == ["demo-bn-20"]


# --- Places: the customer's wording, issuer and region apart ------------------------------------------------------
def test_the_customers_place_wording_is_kept_next_to_the_codes(chat):
    chat.start()
    chat.say("a note from Tsarist Russia", intent="describe", criteria_update={"place": "Tsarist Russia"})
    criteria = chat.state()["criteria"]
    assert criteria["countries"] == ["russian_empire"] and criteria["place_words"] == "Tsarist Russia"
    assert "Tsarist Russia" in str(criteria_facts(SearchCriteria(**criteria)))  # the context our model is given


def test_a_region_restricts_the_issuer_instead_of_replacing_it(chat):
    chat.start()
    chat.say("a German note", intent="describe", criteria_update={"place": "German"})
    chat.say("it was used in Europe", intent="refine", criteria_update={"place": "Europe"})
    criteria = chat.state()["criteria"]
    assert criteria["countries"] == countries.find_places("German").countries
    assert criteria["regions"] == countries.find_places("Europe").regions
