"""The refactored search workflow: button start, hypotheses from the structured facts AND the customer's own words,
souvenir notes, a missing country that does not block, a few ranked examples for broad answers, and the optional
details preload of one confident match. Synthetic data and fakes only: no network, no model, no Numista."""

from app.agent import countries, overview
from app.agent.schemas import Identification
from app.agent.memory import ShortTermMemory
from app.services import budget, search_results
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
        assert search_results.preload(deps, "chat-1", entries, "fx-in-100", "tentative") is None
        full = search_results.preload(deps, "chat-1", entries, "fx-in-100", "strong")
        assert full is not None and full.record == "full"
        assert search_results.preload(deps, "chat-1", [(full, 0, 0)], "fx-in-100", "strong") is None
    assert deps.memory.get("chat-1", "fx-in-100").record == "full" and catalog.calls["details"] == 1


def test_a_preload_failure_keeps_the_summary():
    class Broken(FixtureCatalog):
        def get(self, item_id):
            raise budget.BudgetExhausted("catalog_details")

    deps = _Deps(Broken(FIXTURE))
    summary = note("fx-in-5", "India", "5", "Rupees", "2000").model_copy(update={"record": "summary"})
    deps.memory.put("chat-1", [summary])
    assert search_results.preload(deps, "chat-1", [(summary, 0, 0)], "fx-in-5", "strong") is None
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
    follow = prompts.ANALYZE_SYSTEM.format(phase="describe", kind="coin",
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


# --- A correction supersedes the earlier facts, and the hypotheses made from them --------------------------------------
SOVIET_RUBLE = Identification(title="1 Ruble 1961, Soviet Union", country="Soviet Union", denomination="1 ruble",
                              year_from=1961, year_to=1961, description="Our model's hypothesis.")


def test_corrected_facts_replace_the_earlier_ones_before_the_hypotheses(fx):
    fx.start(era="historical")
    fx.brain.identifications = [SOVIET_RUBLE]
    fx.say("A Russian 1 ruble note from 1961", intent="describe",
           criteria_update={"place": "Russia", "denomination": "1 ruble", "year_from": 1961, "year_to": 1961})
    fx.say("Sorry, it is Belarusian, 5 rubles from 1992, with a squirrel", intent="correct",
           criteria_update={"place": "Belarusian", "denomination": "5 rubles", "year_from": 1992, "year_to": 1992,
                            "sides": [{"features": ["squirrel"]}]})
    state = fx.state()
    assert state["criteria"]["countries"] == ["by"] and state["criteria"]["denomination"] == "5 rubles"
    assert (state["criteria"]["year_from"], state["criteria"]["year_to"]) == (1992, 1992)
    assert "squirrel" in [t["term"] for t in state["objective"]["themes"]]
    assert fx.brain.identify_calls == 2 and fx.brain.last_identify_criteria.denomination == "5 rubles"


def test_hypotheses_from_the_facts_before_a_correction_are_dropped_when_a_question_follows(fx):
    """The live sequence of 2026-12-18: the correction's reading garbled the year (19924), so a question followed
    instead of a search; the 1961 Soviet hypothesis stayed in the state for the Belarusian note."""
    fx.start(era="historical")
    fx.brain.identifications = [SOVIET_RUBLE]
    fx.say("A Russian note from 1961", intent="describe",
           criteria_update={"place": "Russia", "year_from": 1961, "year_to": 1961})
    assert len(fx.state()["identifications"]) == 1
    fx.say("Actually it is Belarusian, from 1992", intent="correct",
           criteria_update={"place": "Belarus", "year_from": 1992, "year_to": 19924})
    state = fx.state()
    assert fx.brain.identify_calls == 1 and state["objective"]["asked"]  # a question, no new hypotheses
    assert state["identifications"] == []


def test_the_follow_up_extraction_restates_corrected_values():
    from app.agent import prompts
    assert "also each one a correction restates or replaces" in prompts.ANALYZE_SYSTEM
    assert "also when no side is named" in prompts.ANALYZE_SYSTEM


# --- The hypothesis call: an output limit, and one smaller attempt after a cut-off answer ----------------------------
class _Model:
    """Stands in for the chat model: each structured call takes the next scripted answer (an exception is raised)."""

    def __init__(self, *answers):
        self.answers, self.systems = list(answers), []

    def with_structured_output(self, schema):
        from langchain_core.runnables import RunnableLambda

        def call(messages):
            self.systems.append(messages[0].content)
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return answer
        return RunnableLambda(call)


def _cut_off():
    from openai import LengthFinishReasonError
    from openai.types.chat import ChatCompletion
    return LengthFinishReasonError(completion=ChatCompletion.model_construct(choices=[], usage=None))


def _identify(model):
    from app.agent.llm import LlmBrain
    from app.agent.schemas import SearchCriteria
    return LlmBrain(model).identify("banknote", SearchCriteria(countries=["by"]), description="a note")


def test_a_cut_off_hypothesis_answer_is_asked_for_once_more_smaller():
    from app.agent import prompts
    model = _Model(_cut_off(), {"items": [{"title": "5 Rubles 1992", "country": "Belarus",
                                           "description": "hypothesis"}]})
    found = _identify(model)
    assert [i.title for i in found] == ["5 Rubles 1992"] and found[0].source == "model"
    assert len(model.systems) == 2 and prompts.IDENTIFY_SHORTER not in model.systems[0]
    assert model.systems[1].endswith(prompts.IDENTIFY_SHORTER)


def test_the_smaller_attempt_is_the_only_one():
    model = _Model(_cut_off(), _cut_off(), {"items": []})
    assert _identify(model) is None and len(model.systems) == 2


def test_other_failures_are_not_retried():
    model = _Model(RuntimeError("provider down"), {"items": []})
    assert _identify(model) is None and len(model.systems) == 1  # None: failed; []: nothing fits


def test_every_model_call_has_an_output_limit():
    from langchain_core.messages import HumanMessage

    from app.agent.llm import MAX_OUTPUT_TOKENS, create_chat_model
    model = create_chat_model("not-a-key", "x/y", "http://127.0.0.1:9", max_retries=0)
    payload = model._get_request_payload([HumanMessage("h")])
    assert (payload.get("max_tokens") or payload.get("max_completion_tokens")) == MAX_OUTPUT_TOKENS


# --- Fields the model must always answer ------------------------------------------------------------------------------
def test_the_key_extraction_fields_are_required_in_both_schemas():
    import json

    from app.agent.llm import compact_schema
    from app.agent.schemas import FirstDescription, InputAnalysis
    first = compact_schema(FirstDescription)["parameters"]
    follow = compact_schema(InputAnalysis)["parameters"]
    assert {"place", "denomination", "sides"} <= set(first["required"])
    assert {"intent", "criteria_update"} <= set(follow["required"])
    assert set(follow["properties"]["criteria_update"]["required"]) == {"place", "denomination", "sides"}
    assert "x-always" not in json.dumps([first, follow])  # the mark itself is never sent


def test_an_empty_always_answered_field_keeps_the_earlier_fact(fx):
    fx.start(era="historical")
    fx.say("A Russian 1 ruble note from 1961", intent="describe",
           criteria_update={"place": "Russia", "denomination": "1 ruble", "year_from": 1961, "year_to": 1961})
    fx.say("It may be from 1962", intent="correct",
           criteria_update={"place": "", "denomination": "", "sides": [], "year_from": 1962, "year_to": 1962})
    criteria = fx.state()["criteria"]
    assert criteria["countries"] == ["ru"] and criteria["denomination"] == "1 ruble" and criteria["year_from"] == 1962
