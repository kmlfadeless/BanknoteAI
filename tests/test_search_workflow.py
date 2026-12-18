"""The refactored search workflow: button start, hypotheses from the structured facts AND the customer's own words,
souvenir notes, a missing country that does not block, a few ranked examples for broad answers, and the optional
details preload of one confident match. Synthetic data and fakes only: no network, no model, no Numista."""

from app.agent import countries, overview
from app.agent.memory import ShortTermMemory
from app.agent.schemas import ResultRef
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
           criteria_update={"denomination": "1 dollar", "colors": ["golden"], "sides": [{"features": ["loon", "lake"]}]})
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


def test_one_confident_match_is_preloaded_once_into_short_term_memory():
    catalog = FixtureCatalog(FIXTURE)
    deps = _Deps(catalog)
    summary = note("fx-in-100", "India", "100", "Rupees", "2000-2010").model_copy(update={"record": "summary"})
    deps.memory.put("chat-1", [summary])
    ref = ResultRef(id="fx-in-100", number=1, kind="banknote", numista_id="N#fx-in-100")
    with budget.opened(budget.TurnBudget(budget.BudgetLimits())):
        search_flow.preload(deps, "chat-1", ref, {"criteria": {}})
        search_flow.preload(deps, "chat-1", ref, {"criteria": {}})  # already full: nothing more
    assert deps.memory.get("chat-1", "fx-in-100").record == "full" and catalog.calls["details"] == 1


def test_a_preload_failure_keeps_the_summary():
    class Broken(FixtureCatalog):
        def get(self, item_id):
            raise budget.BudgetExhausted("catalog_details")

    deps = _Deps(Broken(FIXTURE))
    summary = note("fx-in-5", "India", "5", "Rupees", "2000").model_copy(update={"record": "summary"})
    deps.memory.put("chat-1", [summary])
    search_flow.preload(deps, "chat-1", ResultRef(id="fx-in-5", number=1, kind="banknote", numista_id="N#fx-in-5"), {"criteria": {}})
    assert deps.memory.get("chat-1", "fx-in-5").record == "summary"
