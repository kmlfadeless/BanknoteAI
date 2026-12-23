"""Live evaluation of the two semantic stages (extraction, hypotheses) and the tool-calling search step with the
real model through OpenRouter. Run only with `make test-llm` (BANKNOTEAI_LIVE_LLM=1); skipped everywhere else.

Everything else is mocked: a synthetic catalog (no Numista adapter at all: zero Numista requests), fake Commons
pictures, a fake QA agent, no tracing. A daily and a per-run request limit (tests/live/budget.py) stop before a
request over either is sent, retries are off. Assertions are about structured results (criteria, objective, hypotheses, requests),
never about the model's wording.
"""

import os

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent import countries
from app.agent.chat_store import InMemoryChatStore
from app.agent.compare import LocalComparator
from app.agent.graph import Dependencies, build_graph
from app.agent.llm import LlmBrain, create_chat_model
from app.agent.memory import ShortTermMemory
from app.agent.results import InMemoryResultsStore
from app.agent.schemas import Identification
from app.agent.service import ChatService
from app.tools.graph import make_graph_tools
from app.domain.denomination import face_value
from app.services.usage import UsageStore
from tests.conftest import FakePictures, FakeQAAgent
from tests.live.budget import LiveBudget
from tests.live.turns import LOOKUPS, lookups_allowed, open_chat, review_searched_again
from tests.test_scenarios import FIXTURE, FixtureCatalog

BUDGET = LiveBudget()
MODEL = os.environ.get("LLM_MODEL") or "google/gemini-3.8-flash"


class TurnLog(UsageStore):
    """Keeps every message's usage summary (tokens per stage), besides the chat totals."""

    turns: list[dict] = []

    def record(self, user_id, chat_id, turn):
        TurnLog.turns.append(turn)
        return super().record(user_id, chat_id, turn)


@pytest.fixture
def live(request):
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        pytest.skip("no OpenRouter key")
    return live_chat(live_model(key), agent=getattr(request, "param", False))


def live_model(key: str):
    return create_chat_model(key, MODEL, os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                             max_retries=0, callbacks=[BUDGET])


def live_chat(model, agent: bool = False):
    catalog = FixtureCatalog(FIXTURE)  # synthetic: no Numista adapter exists in these tests
    memory, store = ShortTermMemory(ttl_seconds=3600), InMemoryResultsStore()
    deps = Dependencies(brain=LlmBrain(model), tools=make_graph_tools(FakePictures()), store=store, qa_agent=FakeQAAgent(),
                        catalog=catalog, memory=memory, comparator=LocalComparator(),
                        search_model=model if agent else None)
    service = ChatService(build_graph(deps, checkpointer=InMemorySaver()), store, memory, InMemoryChatStore(),
                          catalog)
    service.usage = TurnLog()
    chat_id = open_chat(service, "user-1")

    class Live:
        id, fixture = chat_id, catalog

        def start(self, kind="banknote", era=None):
            service.choose_kind("user-1", chat_id, kind)  # buttons: no model call
            if era:
                service.choose_period("user-1", chat_id, era)

        def say(self, text):
            before, details = sum(catalog.calls[f] for f in LOOKUPS), catalog.calls["details"]
            reply = service.send("user-1", chat_id, text)
            made = sum(catalog.calls[f] for f in LOOKUPS) - before
            assert lookups_allowed(made, review_searched_again(self.state())), f"{made} catalog requests"
            assert catalog.calls["details"] - details <= 1
            return reply

        def state(self):
            return service._graph.get_state({"configurable": {"thread_id": chat_id}}).values

        def hypotheses(self):
            return [Identification(**i) for i in self.state().get("identifications", [])]

    return Live()


def facts(state) -> str:
    """For an assertion message: what the extraction and the hypotheses gave (synthetic test input, our own data)."""
    criteria = {k: v for k, v in state.get("criteria", {}).items() if v not in (None, [], "", {})}
    criteria.pop("observations", None)
    hypotheses = [(i.get("title"), i.get("country")) for i in state.get("identifications", [])]
    analysis = state.get("analysis") or {}
    reading = {"intent": analysis.get("intent"),
               "update": {k: v for k, v in (analysis.get("criteria_update") or {}).items() if v not in (None, [], "")}}
    themes = [t.get("term") for t in state.get("objective", {}).get("themes", [])]
    return (f"criteria={criteria} asked={state.get('objective', {}).get('asked')} hypotheses={hypotheses} "
            f"last_reading={reading} themes={themes}")


def countries_of(hypotheses):
    return {c for h in hypotheses for c in countries.find_places(h.country).countries}


def test_buttons_make_no_model_call(live):
    before = TurnLog.turns[:]
    live.start("coin", "modern")
    assert all(t["model_calls"] == 0 for t in TurnLog.turns[len(before):])


@pytest.mark.parametrize("live", [True], indirect=True)  # with the tool-calling search step
def test_specific_identification(live):
    live.start("banknote", "modern")
    live.say("A Ukrainian 100 hryvnia note from 2014 with Taras Shevchenko")
    state = live.state()
    assert state["criteria"]["countries"] == ["ua"] and face_value(state["criteria"]["denomination"]) == 100
    assert "ua" in countries_of(live.hypotheses())
    assert any(face_value(h.denomination) == 100 for h in live.hypotheses())
    assert all(h.source in ("model", "reference") for h in live.hypotheses())  # hypotheses, not facts


def test_coin_visual_description_without_a_country(live):
    live.start("coin", "modern")
    live.say("A golden coloured one dollar coin with a loon swimming on a lake")
    state = live.state()
    assert any(s["features"] for s in state["criteria"]["sides"]), facts(state)  # what is shown is kept
    assert face_value(state["criteria"]["denomination"]) == 1, facts(state)
    if state["objective"]["asked"]:  # at most one useful question; "I don't know" never blocks
        live.say("I don't know")
        state = live.state()
    assert state["item_kind"] == "coin" and state["objective"]["mode"] == "identification", facts(state)
    assert not state["criteria"]["countries"], facts(state)  # the customer gave no country: none invented as a fact
    assert "ca" in countries_of(live.hypotheses()), facts(state)  # the hypotheses infer it


def test_zero_euro_souvenir_note(live):
    live.start("banknote", "modern")
    live.say("A 0 euro souvenir banknote with the Eiffel Tower on it")
    state = live.state()
    assert "zero_euro" in state["criteria"]["countries"] or "zero_euro" in countries_of(live.hypotheses())
    assert face_value(state["criteria"]["denomination"] or "") == 0


def test_country_overview_shows_a_few_examples(live):
    live.start("banknote", "unknown")
    live.say("Show me all Indian rupee banknotes")
    state = live.state()
    assert state["objective"]["mode"] == "currency_overview" and state["criteria"]["countries"] == ["in"]
    assert live.fixture.calls["browse"] == 1 and 3 <= len(state.get("results", [])) <= 5


@pytest.mark.parametrize("live", [True], indirect=True)
def test_historical_issuer(live):
    live.start("banknote", "historical")
    live.say("German inflation money from 1923, one million Mark")
    state = live.state()
    places = {*state["criteria"]["countries"], *state["criteria"]["related_countries"]}
    assert places & {"de", "weimar_republic", "german_empire"}, facts(state)
    assert state["criteria"]["year_from"] == 1923, facts(state)
    assert face_value(state["criteria"]["denomination"]) == 1e6, facts(state)  # "one million": normalized to digits


def test_thematic_search_and_a_short_reply(live):
    live.start("banknote", "unknown")
    live.say("Which banknotes show elephants?")
    state = live.state()
    assert state["objective"]["mode"] == "thematic_search"
    assert any("elephant" in t["term"] for t in state["objective"]["themes"] if t["status"] == "required")
    if state["objective"]["asked"]:  # the scope question: a short answer keeps the theme and the mode
        live.say("any")
        state = live.state()
        assert state["objective"]["mode"] == "thematic_search"
        assert any("elephant" in t["term"] for t in state["objective"]["themes"])


def test_an_ambiguous_issuer_does_not_block(live):
    live.start("banknote", "unknown")
    live.say("A 10 pesos note, it says Banco Nacional on it")
    state = live.state()
    assert live.hypotheses() or state["objective"]["asked"]  # hypotheses, or one useful question


def test_a_correction_in_a_follow_up(live):
    live.start("banknote", "historical")
    live.say("A Russian 1 ruble note from 1961")
    live.say("Actually it is Belarusian, from 1992, and it shows a squirrel")
    state = live.state()
    assert state["criteria"]["countries"] == ["by"] and state["criteria"]["year_from"] == 1992, facts(state)
    assert "by" in countries_of(live.hypotheses()), facts(state)
    assert any("squirrel" in t["term"] for t in state["objective"]["themes"]), facts(state)


# --- Prepared scenarios with the production configuration (not yet run: they spend the live budget) ---------------
# The dependencies are built like create_chat_service builds them (the tool-calling search agent, the tool
# registry, the QA agent, lazy pictures), with synthetic external providers: the synthetic catalog of
# tests/test_behaviour.py (summaries from lookups, full records from `get`), fake Commons pictures. Run them with
# `make test-llm` and `-k production` when the budget allows (about 2-4 requests each).
@pytest.fixture
def production():
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        pytest.skip("no OpenRouter key")
    return production_chat(live_model(key))


def production_chat(model):
    from app.agent.qa_agent import build_qa_agent
    from app.tools import build_registry
    from tests.test_behaviour import SYNTHETIC, SyntheticCatalog

    catalog, registry = SyntheticCatalog(SYNTHETIC), build_registry(None)
    memory, store = ShortTermMemory(ttl_seconds=3600), InMemoryResultsStore()
    deps = Dependencies(brain=LlmBrain(model), tools=make_graph_tools(FakePictures()), store=store,
                        qa_agent=build_qa_agent(model, registry), catalog=catalog, memory=memory,
                        comparator=LocalComparator(), registry=registry, search_model=model, lazy_pictures=True)
    service = ChatService(build_graph(deps, checkpointer=InMemorySaver()), store, memory, InMemoryChatStore(),
                          catalog)
    service.usage = TurnLog()
    chat_id = open_chat(service, "user-1")

    class Production:
        id, fixture = chat_id, catalog

        def start(self, kind="banknote", era=None):
            service.choose_kind("user-1", chat_id, kind)
            if era:
                service.choose_period("user-1", chat_id, era)

        def say(self, text):
            before = sum(catalog.calls[f] for f in LOOKUPS)
            reply = service.send("user-1", chat_id, text)
            made = sum(catalog.calls[f] for f in LOOKUPS) - before
            assert lookups_allowed(made, review_searched_again(self.state())), f"{made} catalog requests"
            assert catalog.calls["details"] <= 1
            return reply

        def state(self):
            return service._graph.get_state({"configurable": {"thread_id": chat_id}}).values

        def results(self):
            return [r["id"] for r in self.state().get("results", [])]

    return Production()


def test_production_broad_zero_euro_discovery(production):
    production.start("banknote", "modern")
    production.say("Show me some zero euro souvenir notes")
    results = production.results()
    assert results and all(r.startswith("zx-") for r in results) and len(results) <= 5


def test_production_thematic_search_finds_the_elephant_note(production):
    production.start("banknote", "modern")
    production.say("Indian banknotes that show elephants, any value")
    assert production.state()["objective"]["mode"] == "thematic_search"
    assert "ix-10" in production.results() and "ix-5" not in production.results()


@pytest.mark.parametrize("words, expected", [("five thousand rubles", "bx-5000"), ("a 25 rubles note", "bx-25")])
def test_production_face_values_in_words_and_digits(production, words, expected):
    production.start("banknote", "historical")
    production.say(f"Belarus, {words}, 1992")
    assert production.results()[:1] == [expected]


def test_production_correction_replaces_the_issuer(production):
    production.start("banknote", "historical")
    production.say("A Russian 1 ruble note from 1961")
    production.say("Sorry, it is Belarusian, 5 rubles from 1992")
    state = production.state()
    assert state["criteria"]["countries"] == ["by"], facts(state)
    assert face_value(state["criteria"]["denomination"]) == 5, facts(state)
    assert production.results()[:1] == ["bx-5"], f"{facts(state)} results={production.results()}"


# --- The hypothesis call's finish (diagnosis of length stops) -------------------------------------------------------
HYPOTHESIS_CASES = {
    "ukrainian": ("banknote", {"countries": ["ua"], "place_text": "Ukrainian", "denomination": "100 hryvnia",
                               "year_from": 2014, "year_to": 2014, "era": "current",
                               "sides": [{"features": ["Taras Shevchenko"]}]},
                  "A Ukrainian 100 hryvnia note from 2014 with Taras Shevchenko"),
    "belarus-correction": ("banknote", {"countries": ["by"], "place_text": "Belarusian", "year_from": 1992,
                                        "year_to": 1992, "era": "old", "denomination": "1 ruble",
                                        "sides": [{"features": ["squirrel"]}]},
                           "A Russian 1 ruble note from 1961\nActually it is Belarusian, from 1992, and it shows a "
                           "squirrel"),
}


@pytest.mark.parametrize("repeat", [1])
@pytest.mark.parametrize("case", list(HYPOTHESIS_CASES))
def test_the_hypothesis_call_finishes(case, repeat):
    """One request each. A length stop is recorded with the provider's finish details (tests/live/budget.py)."""
    from app.agent.schemas import SearchCriteria
    from tests.live import budget

    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        pytest.skip("no OpenRouter key")
    model = create_chat_model(key, MODEL, os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                              max_retries=0, callbacks=[BUDGET])
    kind, criteria, words = HYPOTHESIS_CASES[case]
    errors = budget.RUN["errors"]
    hypotheses = LlmBrain(model).identify(kind, SearchCriteria(**criteria), description=words)
    tail = (budget.LAST_FAILURE or "")[-400:]
    assert budget.RUN["errors"] == errors, f"the call failed; last output (synthetic input): ...{tail!r}"
    assert hypotheses
