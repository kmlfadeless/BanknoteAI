"""Regressions for the failures of the extended live run of 2026-12-18 (offline; no network, no paid model).

Each test reproduces one root cause with scripted model answers and a synthetic catalog (made-up records), so it
fails on the code before the fix: runaway structured answers (B07, G04), historical issuers merged with their
successor (B01, B07), a hedged origin made certain (G06), a material or shape that was no theme (F05, F09), a design
clue after a rejected overview (G03), and zero euro notes of one country (G08).
"""

import pytest
from openai import LengthFinishReasonError

from app.agent import countries, prompts
from app.agent.llm import MAX_OUTPUT_TOKENS, LlmBrain, compact_schema
from app.agent.schemas import CriteriaUpdate, CurrencyOverview, Identification, Identifications, SearchCriteria
from app.domain.objective import ConstraintStatus, SearchMode, SearchObjective
from app.services import dialogue, evaluation, search_flow
from tests.test_behaviour import side_note
from tests.test_scenarios import FixtureCatalog

S = ConstraintStatus


def one(**extra) -> Identification:
    return Identification(title="1000 Yen", country="Japan", description="Scripted.", **extra)


# --- 1. Bounded structured answers ------------------------------------------------------------------------------
def test_long_lists_are_cut_to_their_limit_and_the_schema_says_so():
    assert len(Identifications.model_validate({"items": [one().model_dump()] * 7}).items) == 5
    overview = CurrencyOverview.model_validate({"country": "Japan", "currency": "Yen", "catalog_words": ["Yen"] * 11,
                                                "notes": [{"title": "1000 Yen", "denomination": "1000"}] * 15})
    assert len(overview.catalog_words) == 8 and len(overview.notes) == 12
    sent = compact_schema(CurrencyOverview)["parameters"]["properties"]
    assert sent["notes"]["maxItems"] == 12 and sent["catalog_words"]["maxItems"] == 8
    assert compact_schema(Identifications)["parameters"]["properties"]["items"]["maxItems"] == 5
    assert MAX_OUTPUT_TOKENS == 2000  # normal answers measured at most 961 tokens


def cut_off() -> LengthFinishReasonError:
    error = LengthFinishReasonError.__new__(LengthFinishReasonError)  # no completion: no text
    error.completion = None
    return error


class Overviewer:
    """Stands in for the overview model: answers are queued (an exception is raised)."""

    def __init__(self, *answers):
        self.answers, self.systems = list(answers), []

    def invoke(self, messages):
        self.systems.append(str(messages[0].content))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.mark.parametrize("answers, calls, found", [
    ([cut_off(), CurrencyOverview(country="Japan", currency="Yen")], 2, True),
    ([cut_off(), cut_off()], 2, False),  # one retry only, never more
])
def test_a_cut_off_overview_is_asked_once_more_shorter(monkeypatch, answers, calls, found):
    model = Overviewer(*answers)
    monkeypatch.setattr(LlmBrain, "_overview", property(lambda self: model))
    info = LlmBrain(None).overview("banknote", SearchCriteria(countries=["jp"]))
    assert (info is not None) is found and len(model.systems) == calls
    assert not model.systems[0].endswith(prompts.OVERVIEW_SHORTER) and model.systems[1].endswith(
        prompts.OVERVIEW_SHORTER)


# --- 2. Historical issuers of their own -------------------------------------------------------------------------
def test_zanzibar_and_danzig_are_their_own_issuers():
    assert countries.find_places("Zanzibar", None, None).countries == ["zanzibar"]
    assert countries.find_places("the Free City of Danzig", None, None).countries == ["free_city_of_danzig"]
    assert countries.find_places("Danzig", None, None).countries == ["free_city_of_danzig"]
    tanzania = countries.find_places("Tanzania", None, None)
    assert tanzania.countries == ["tz"] and "zanzibar" in tanzania.related  # a predecessor of the current country


# --- 3, 4, 5. The dialogue policy -------------------------------------------------------------------------------
def turn(text, update, after, objective=None, proposed=None, before=None):
    return dialogue.apply_turn(objective or SearchObjective(), before or SearchCriteria(), after,
                               CriteriaUpdate(**update), text, proposed, lambda _: [])


GERMANY = SearchCriteria(countries=["de"], place_words="German")


def test_a_hedged_origin_stays_tentative_when_the_reading_made_it_certain():
    result = turn("I think this is a German banknote.", {"place": "German"}, GERMANY)
    assert result.objective.statuses.get("country") == S.UNCERTAIN and "hedged_origin" in result.changes["codes"]


@pytest.mark.parametrize("text", ["A German banknote.", "It is German, maybe from the 1980s.",
                                  "I think it is German, I am sure of it."])
def test_a_plain_or_differently_hedged_origin_stays_required(text):
    result = turn(text, {"place": "German"}, GERMANY)
    assert result.objective.statuses.get("country") is None  # required: a value without a hedge


@pytest.mark.parametrize("update, after, theme", [
    ({"material": "polymer"}, SearchCriteria(material="polymer"), "polymer"),
    ({"other": ["unusual shapes"]}, SearchCriteria(), "unusual shapes"),
])
def test_a_material_or_shape_is_the_theme_of_a_discovery_search(update, after, theme):
    result = turn("Show me examples", update, after, proposed=SearchMode.THEMATIC_SEARCH)
    assert result.objective.mode == SearchMode.THEMATIC_SEARCH and result.objective.required_themes() == [theme]
    decision = dialogue.decide(result.objective, result.criteria, 0, 3)
    assert decision.action == "search"  # never a question about a theme the customer already gave


@pytest.mark.parametrize("text, update, material, theme", [
    # F05 and F09 as read live: the trait left out, the mode left at identification (or not given at all).
    ("Show me polymer banknotes from different countries", {"unrestricted_fields": ["country"]}, "polymer",
     "polymer"),
    ("Show me banknotes with unusual shapes", {}, None, "unusual shape"),
    ("Which banknotes are made of plastic?", {}, "polymer", "polymer"),
    ("Are there any triangular banknotes?", {}, None, "triangular shape"),
])
@pytest.mark.parametrize("proposed", [None, SearchMode.IDENTIFICATION])
def test_a_trait_the_reading_left_out_is_read_locally_and_searched_as_a_theme(text, update, material, theme,
                                                                                proposed):
    result = turn(text, update, SearchCriteria(), proposed=proposed)
    assert result.criteria.material == material
    assert result.objective.mode == SearchMode.THEMATIC_SEARCH and result.objective.required_themes() == [theme]
    assert dialogue.decide(result.objective, result.criteria, 0, 3).action == "search"


@pytest.mark.parametrize("text, material, shapes", [
    ("My note has a silver strip and a round seal", None, []),  # a colour and a design part, not the item
    ("Show me banknotes that are not polymer", None, []),
    ("Non-polymer notes please", None, []),
    ("Silver coins from Austria", "silver", []),
    ("Round-shaped notes", None, ["round shape"]),
    ("Notes with an odd shape", None, ["unusual shape"]),
])
def test_the_local_trait_reading_needs_the_item_and_respects_a_negation(text, material, shapes):
    assert dialogue.local_traits(text) == (material, shapes)


@pytest.mark.parametrize("text, after", [
    ("I have a polymer note, what is it?", SearchCriteria()),  # one item in hand: identified, not examples
    ("Show me the 5 dollar polymer note", SearchCriteria(denomination="5 dollars")),  # one face value: one item
])
def test_one_item_with_a_trait_stays_an_identification(text, after):
    result = turn(text, {}, after, proposed=SearchMode.IDENTIFICATION)
    assert result.objective.mode == SearchMode.IDENTIFICATION and result.criteria.material == "polymer"


def test_the_first_reading_always_answers_material_and_other():
    from app.agent.schemas import FirstDescription
    required = compact_schema(FirstDescription)["parameters"]["required"]
    assert {"material", "other"} <= set(required)


@pytest.mark.parametrize("description, kept", [
    ("A commemorative banknote in a square format.", True),  # a concrete shape satisfies "unusual shapes"
    ("A triangular note.", True),
    ("A tall, vertically oriented commemorative banknote.", False),  # an orientation is no shape
])
def test_a_concrete_shape_word_claims_an_unusual_shape_search(description, kept):
    from app.domain.ranking import shows
    [theme] = evaluation.theme_alternatives(["unusual shapes"])
    candidate = Identification(title="60 Baht", country="Thailand", description=description)
    assert shows(theme, evaluation.hypothesis_from(candidate, "banknote").depicts) is kept


OVERVIEW = SearchObjective(mode=SearchMode.CURRENCY_OVERVIEW)
YEN = SearchCriteria(countries=["jp"], denomination="1000 yen", currency="yen")
FUJI = {"sides": [{"features": ["Mount Fuji"]}]}


def showing(criteria: SearchCriteria, feature: str) -> SearchCriteria:
    return SearchCriteria(**{**criteria.model_dump(), "sides": [{"features": [feature]}]})


def test_a_design_clue_about_ones_own_note_ends_a_currency_overview():
    after = showing(YEN, "Mount Fuji")
    result = turn("Mine has Mount Fuji on it.", FUJI, after, OVERVIEW, SearchMode.IDENTIFICATION, before=YEN)
    assert result.objective.mode == SearchMode.IDENTIFICATION and "item_clue_ends_overview" in result.changes["codes"]


def test_a_preferred_design_keeps_the_overview():
    after = showing(YEN, "Berlin")
    result = turn("Preferably something related to Berlin.",
                  {"sides": [{"features": ["Berlin"]}], "preferred_fields": ["theme"]}, after, OVERVIEW, before=YEN)
    assert result.objective.mode == SearchMode.CURRENCY_OVERVIEW


# --- Catalog titles and materials as theme evidence -------------------------------------------------------------
def ranked_theme(item, theme):
    [ranked], _ = evaluation.evaluate([(item, None, 0)], SearchCriteria(), [], "banknote", [theme])
    return ranked.theme_status


def test_a_summary_title_or_material_shows_a_theme_and_silence_is_no_contradiction():
    summary = side_note("j1", "Japan", "1000", "Yen", "2004", title="1000 Yen - Mount Fuji").model_copy(
        update={"obverse": "", "reverse": "", "record": "summary"})
    assert ranked_theme(summary, "mount fuji") == "verified"
    assert ranked_theme(summary, "cherry blossom") == "unverified"  # not named: unchecked, not "not found"
    plastic = side_note("p1", "Australia", "5", "Dollars", "1992", reverse="parliament").model_copy(
        update={"material": "polymer"})
    assert ranked_theme(plastic, "polymer") == "verified"


# --- End to end: G03 and G08 on a synthetic catalog -------------------------------------------------------------
JAPAN = [side_note("jx-1", "Japan", "1000", "Yen", "2004-2023", reverse="Mount Fuji lake",
                   title="1000 Yen - Mount Fuji lake"),
         side_note("jx-2", "Japan", "1000", "Yen", "2024", reverse="Great wave", title="1000 Yen - Great wave"),
         side_note("jx-3", "Japan", "1000", "Yen", "1984-2003", reverse="Cranes", title="1000 Yen - Cranes")]
ZERO = [side_note(f"zz-{i}", "Zero euro souvenir notes", "0", "Euro", str(2015 + i), obverse=design,
                  title=f"0 Euro - {design}")
        for i, design in enumerate(["Cologne Cathedral Germany", "Eiffel Tower France", "TV Tower Berlin Germany",
                                    "Colosseum Italy", "Brandenburg Gate Berlin Germany"])]


@pytest.fixture
def catalog_of(chat):
    def use(items):
        catalog = FixtureCatalog(items)
        chat.graph_deps.catalog = catalog
        chat.service._catalog = catalog
        return catalog
    return use


def shown(chat) -> list[str]:
    return [r["id"] for r in chat.state()["results"]]


def test_a_rejected_overview_gives_back_only_the_note_that_shows_the_new_clue(chat, catalog_of):
    catalog_of(JAPAN)
    chat.brain.overview_info = CurrencyOverview(country="Japan", currency="Yen", catalog_words=["Yen"])
    chat.start()
    chat.say("A Japanese 1000 yen banknote.", intent="describe", search_mode="currency_overview",
             criteria_update={"place": "Japanese", "denomination": "1000 yen", "currency": "yen"})
    first = shown(chat)
    assert set(first) == {"jx-1", "jx-2", "jx-3"}
    chat.say("None of these.", intent="reject", refers_to_all=True)
    assert set(chat.state()["rejected_item_ids"]) == set(first)
    chat.say("Mine has Mount Fuji on it.", intent="describe", search_mode="identification", criteria_update=FUJI)
    assert dialogue.objective_of(chat.state()).mode == SearchMode.IDENTIFICATION
    assert shown(chat) == ["jx-1"]  # the cranes and the wave stay rejected: they do not show Fuji


def test_zero_euro_notes_of_one_country_with_preferences_first(chat, catalog_of):
    catalog_of(ZERO)
    chat.brain.overview_info = CurrencyOverview(country="European Union", currency="Euro", catalog_words=["Euro"])
    chat.start()
    chat.say("I'm interested in zero euro banknotes.", intent="describe", search_mode="thematic_search",
             criteria_update={"denomination": "0 euro", "currency": "euro"})
    assert len(shown(chat)) == 5
    chat.say("Only Germany.", intent="refine", criteria_update={"place": "Germany"})
    criteria = SearchCriteria(**chat.state()["criteria"])
    assert criteria.countries == ["zero_euro", "de"]
    assert set(shown(chat)) == {"zz-0", "zz-2", "zz-4"}  # the German ones only
    chat.say("Preferably something related to Berlin.", intent="refine",
             criteria_update={"sides": [{"features": ["Berlin"]}], "preferred_fields": ["theme"]})
    assert set(shown(chat)[:2]) == {"zz-2", "zz-4"} and len(shown(chat)) == 3  # a preference never filters
    chat.say("Maybe the Brandenburg Gate.", intent="refine",
             criteria_update={"sides": [{"features": ["Brandenburg Gate"]}], "preferred_fields": ["theme"]})
    assert shown(chat)[0] == "zz-4"


def test_a_bulk_rejection_comes_back_only_for_a_record_that_shows_the_new_design():
    state = {"rejected_item_ids": ["jx-1", "jx-2"],
             "rejected_under": {i: {**search_flow.rejection_basis(YEN), search_flow.OVERVIEW_DESIGN: []}
                                for i in ("jx-1", "jx-2")}}
    items = {i.id: i for i in JAPAN}
    fuji = showing(YEN, "Mount Fuji")
    assert search_flow.still_rejected(state, YEN, items.get) == {"jx-1", "jx-2"}  # nothing new: both stay out
    assert search_flow.still_rejected(state, fuji) == {"jx-1", "jx-2"}  # no record at hand: nothing comes back
    assert search_flow.still_rejected(state, fuji, items.get) == {"jx-2"}
    assert search_flow.reconsidered(state, fuji, items.get) == {"jx-1": ["design"]}
