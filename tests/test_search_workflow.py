"""The refactored search workflow: button start, hypotheses from the structured facts AND the customer's own words,
souvenir notes, a missing country that does not block, a few ranked examples for broad answers, and the optional
details preload of one confident match. Synthetic data and fakes only: no network, no model, no Numista."""

from app.agent import countries, overview
from app.agent.memory import ShortTermMemory
from app.services import budget, search_flow
from tests.test_scenarios import FIXTURE, FixtureCatalog, fx, note  # noqa: F401 (fx: the fixture)


def test_hypotheses_get_the_customers_own_words_with_the_correction_last_and_no_button_labels(fx):
    fx.start(era="historical")
    fx.say("a small note with a squirrel, probably Russian", intent="describe",
           criteria_update={"place": "Russia", "sides": [{"features": ["squirrel"]}]})
    fx.say("Actually it is Belarusian, from 1992", intent="correct",
           criteria_update={"place": "Belarus", "year_from": 1992, "year_to": 1992})
    for _ in range(2):
        if fx.brain.identify_calls:
            break
        fx.say("I don't know", intent="describe")
    words = fx.brain.last_description
    assert words.index("squirrel") < words.index("Belarusian")  # the correction comes last: it wins
    assert "Historical" not in words and "Banknote" not in words  # the buttons are facts, not words
    assert fx.brain.last_identify_criteria.countries == ["by"]  # the structured facts, corrected


def test_a_zero_euro_souvenir_note_is_a_known_issuer(fx):
    assert countries.find_places("a 0 euro souvenir banknote").countries == ["zero_euro"]
    fx.start(era="modern")
    fx.say("a zero euro souvenir note with the Eiffel Tower", intent="describe",
           criteria_update={"place": "zero euro", "denomination": "0 euro", "sides": [{"features": ["Eiffel Tower"]}]})
    assert fx.state()["criteria"]["countries"] == ["zero_euro"]


def test_a_coin_with_an_unknown_country_is_still_identified(fx):
    fx.start("coin", era="modern")
    fx.say("a golden one dollar coin with a loon on a lake", intent="describe",
           criteria_update={"denomination": "1 dollar", "sides": [{"features": ["loon", "lake"], "colors": ["golden"]}]})
    for _ in range(2):  # at most one useful question; "I don't know" never blocks
        if fx.brain.identify_calls:
            break
        fx.say("I don't know", intent="describe")
    state = fx.state()
    assert fx.brain.identify_calls == 1 and state["item_kind"] == "coin"
    assert state["criteria"]["countries"] == []  # no country invented as a customer fact
    assert fx.fixture.requests <= 1  # zero or one catalog request for the whole search


def test_a_broad_answer_takes_a_few_examples_spread_over_the_values():
    values = list(range(12))
    picked = overview.representatives(values, 5)
    assert picked[0] == 0 and picked[-1] == 11 and len(set(picked)) == 5 and picked == sorted(picked)
    assert overview.representatives(values[:3], 5) == [0, 1, 2]  # fewer than asked: all of them


class _Deps:
    def __init__(self, catalog):
        self.catalog, self.memory = catalog, ShortTermMemory(ttl_seconds=60)


def test_a_preload_only_for_one_strong_summary_and_never_twice():
    catalog = FixtureCatalog(FIXTURE)
    deps = _Deps(catalog)
    summary = note("fx-in-100", "India", "100", "Rupees", "2000-2010").model_copy(update={"record": "summary"})
    entries = [(summary, 0, 0)]
    with budget.opened(budget.TurnBudget(budget.BudgetLimits())):
        assert search_flow.preload(deps, "chat-1", entries, "fx-in-100", "tentative") is None
        full = search_flow.preload(deps, "chat-1", entries, "fx-in-100", "strong")
        assert full is not None and full.record == "full"
        assert search_flow.preload(deps, "chat-1", [(full, 0, 0)], "fx-in-100", "strong") is None
    assert deps.memory.get("chat-1", "fx-in-100").record == "full" and catalog.calls["details"] == 1


def test_a_preload_failure_keeps_the_summary():
    class Broken(FixtureCatalog):
        def get(self, item_id):
            raise budget.BudgetExhausted("catalog_details")

    deps = _Deps(Broken(FIXTURE))
    summary = note("fx-in-5", "India", "5", "Rupees", "2000").model_copy(update={"record": "summary"})
    deps.memory.put("chat-1", [summary])
    assert search_flow.preload(deps, "chat-1", [(summary, 0, 0)], "fx-in-5", "strong") is None
    assert deps.memory.get("chat-1", "fx-in-5").record == "summary"


# --- Token-lean model calls and ranking (no model, no network) ------------------------------------------------------
def test_the_compact_first_extraction_runs_only_when_nothing_is_known_yet():
    from app.agent.llm import is_first_description
    assert is_first_description("choose_era", "", {"details": {"era": "old"}, "asked": [], "themes": []})
    assert is_first_description("describe", "", {})
    assert not is_first_description("describe", "", {"asked": ["country"]})  # an answer to our question
    assert not is_first_description("results", "1: 1 Ruble 1961", {})  # a follow-up about a list
    assert not is_first_description("describe", "", {"details": {"denomination": "100"}})  # an added detail


def test_the_first_extraction_becomes_the_usual_analysis():
    from app.agent.schemas import FirstDescription, SideDescription
    analysis = FirstDescription(search_mode="identification", place="probably Russian", year_from=1961, year_to=1961,
                                sides=[SideDescription(features=["squirrel"])]).to_analysis()
    assert analysis.intent == "describe" and analysis.search_mode == "identification"
    assert analysis.criteria_update.place == "probably Russian" and analysis.criteria_update.sides[0].features


def test_the_schema_sent_to_the_model_is_compact_but_complete():
    import json

    from app.agent.llm import compact_schema
    from app.agent.schemas import CriteriaUpdate, Identifications, InputAnalysis
    sent = compact_schema(InputAnalysis)
    text = json.dumps(sent)
    assert '"default"' not in text and '"type": "null"' not in text
    assert set(sent["parameters"]["properties"]["criteria_update"]["properties"]) == set(CriteriaUpdate.model_fields)
    item = compact_schema(Identifications)["parameters"]["properties"]["items"]["items"]
    assert {"title", "description", "country"} <= set(item["properties"])  # field names are never dropped


def test_a_thematic_list_keeps_the_models_relevance_order_not_the_face_value():
    from app.domain.objective import SearchMode
    from app.domain.ranking import Code, Ranked
    from app.services import presentation

    def ranked(item_id, total):
        return Ranked(item_id=item_id, customer_score=total, hypothesis_score=0.0, prior=0.0,
                      evidence=[Code.THEME_VERIFIED], conflicts=0, hypothesis=None, theme_status="verified")

    # Evidence order: the 1000 first. The model named the 5 note as the most relevant (hypothesis 0).
    order = [ranked("note-1000", 3.0), ranked("note-50", 2.5), ranked("note-5", 2.0), ranked("no-hypothesis", 2.8)]
    links = {"note-1000": 2, "note-50": 1, "note-5": 0, "no-hypothesis": None}
    selection = presentation.select(order, links, SearchMode.THEMATIC_SEARCH)
    assert [r.item_id for r in selection.presented] == ["note-5", "note-50", "note-1000", "no-hypothesis"]


# --- The face value contract with the model --------------------------------------------------------------------------
def test_every_denomination_example_the_model_is_given_parses_to_the_intended_value():
    import re

    from app.agent import prompts
    from app.domain.denomination import face_value
    pairs = re.findall(r'"([^"]+)" -> "([^"]+)"', prompts.DENOMINATION_RULE)
    intended = {"one million Mark": 1_000_000, "five thousand rubles": 5000, "half a dollar": 0.5,
                "1/2 kopek": 0.5, "zero euro": 0, "a dollar coin": 1}
    assert {said for said, _ in pairs} == set(intended)
    for said, normalized in pairs:
        assert face_value(normalized) == intended[said], (said, normalized)
        assert re.match(r"\d", normalized)  # digits first: no word parser needed on our side


def test_both_extractions_carry_the_denomination_and_sides_contract():
    from app.agent import prompts
    first = prompts.FIRST_DESCRIPTION_SYSTEM.format(kind="coin", denomination_rule=prompts.DENOMINATION_RULE)
    follow = prompts.ANALYZE_SYSTEM.format(phase="describe", kind="coin", items="", objective="{}", asked="nothing",
                                           denomination_rule=prompts.DENOMINATION_RULE)
    assert prompts.DENOMINATION_RULE in first and prompts.DENOMINATION_RULE in follow
    assert "also when no side is named" in first  # what is shown is kept without a named side


def test_a_described_coin_without_a_country_reaches_the_hypotheses(fx):
    """The live loon failure: the shown objects must reach sides; then no country question blocks the hypotheses."""
    fx.start("coin", era="modern")
    fx.say("A golden coloured one dollar coin with a loon swimming on a lake", intent="describe",
           criteria_update={"denomination": "1 dollar",
                            "sides": [{"features": ["loon", "lake"], "colors": ["golden"]}]})
    assert fx.brain.identify_calls == 1 and fx.state()["objective"]["asked"] == []
