"""Explicit pytest path only. No live calls during collection or dataset validation."""
import json
import os
from collections import Counter
from pathlib import Path

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from openai import LengthFinishReasonError

from app.agent import countries, prompts
from app.agent.chat_store import InMemoryChatStore
from app.agent.compare import LocalComparator
from app.agent.graph import Dependencies, build_graph
from app.agent.llm import LlmBrain, create_chat_model
from app.agent.memory import ShortTermMemory
from app.agent.qa_agent import build_qa_agent
from app.agent.results import InMemoryResultsStore
from app.agent.schemas import SearchCriteria
from app.agent.service import ChatService
from app.agent.tools import make_tools
from app.tools import build_registry
from tests.conftest import FakePictures, LIVE_LLM
from tests.live import budget
from tests.live.test_live_llm import MODEL

from .catalog import catalog
from .checks import assess, geographic_question, observe, verdict
from .report import usage, usage_delta

SCENARIOS = json.loads(Path(__file__).with_name("scenarios.json").read_text(encoding="utf-8"))


class Finishes(BaseCallbackHandler):
    """Observe the production shorter retry and length stops without storing completions."""

    def __init__(self):
        self.truncations = self.retries = 0

    def on_chat_model_start(self, serialized, messages, **kwargs):
        if messages and messages[0] and str(messages[0][0].content).endswith(prompts.IDENTIFY_SHORTER):
            self.retries += 1

    def on_llm_error(self, error, **kwargs):
        if isinstance(error, LengthFinishReasonError):
            self.truncations += 1

    def on_llm_end(self, response, **kwargs):
        for batch in response.generations:
            for generation in batch:
                meta = generation.message.response_metadata
                if meta.get("finish_reason") == "length" or meta.get("native_finish_reason") == "MAX_TOKENS":
                    self.truncations += 1


def workflow(model, fixture):
    # Same in-memory production wiring as tests/live/test_live_llm.py. No external catalog or image client.
    registry = build_registry(None)
    store, memory = InMemoryResultsStore(), ShortTermMemory(ttl_seconds=3600)
    deps = Dependencies(brain=LlmBrain(model), tools=make_tools(FakePictures()), store=store,
                        qa_agent=build_qa_agent(model, registry), catalog=fixture, memory=memory,
                        comparator=LocalComparator(), registry=registry, search_model=model, lazy_pictures=True)
    graph = build_graph(deps, checkpointer=InMemorySaver())
    service = ChatService(graph, store, memory, InMemoryChatStore(), fixture)
    service.deps = deps
    return service


def semantic_turn(brain, case):
    words, kind = case["messages"][0], case["kind"]
    analysis = brain.analyze([HumanMessage(words)], "choose_era", kind, "")
    update = analysis.criteria_update
    criteria = SearchCriteria().merged(update)
    if update and update.place:
        place = countries.find_places(update.place, criteria.year_from, criteria.year_to)
        criteria = criteria.with_place(place.countries, place.related, place.regions, None if place else update.place)
    candidates = []
    if case["level"] == "identify" and not budget.EXHAUSTED:
        candidates = brain.identify(kind, criteria, description=words)
    return {"analysis": analysis.model_dump(), "criteria": criteria.model_dump(),
            "description_sent": words if case["level"] == "identify" and not budget.EXHAUSTED else "",
            "identifications": [h.model_dump() for h in candidates]}, {}


def run(case, model, fixture, turns):
    if case["level"] == "workflow":
        service = workflow(model, fixture)
        chat_id = service.new_chat("extended")
        service.choose_kind("extended", chat_id, case["kind"])
    messages = list(case["messages"])
    for index, message in enumerate(messages):
        before = Counter(fixture.calls)
        first_page = len(fixture.pages)
        if case["level"] == "workflow":
            reply = service.send("extended", chat_id, message)
            state = service._graph.get_state({"configurable": {"thread_id": chat_id}}).values
        else:
            state, reply = semantic_turn(LlmBrain(model), case)
        calls = dict(Counter(fixture.calls) - before)
        turn = observe(state, reply, calls)
        turn["pages"] = fixture.pages[first_page:]
        turns.append(turn)
        if budget.EXHAUSTED:
            break
        if index == 0 and geographic_question(case["id"], turn):
            messages.append("Any country is fine.")
        elif index >= len(case["messages"]):
            turn["follow_up"] = message


@pytest.mark.llm
@pytest.mark.parametrize("case", SCENARIOS, ids=lambda c: c["group"] + "-" + c["id"])
def test_extended(case, request):
    row = request.node.extended_row
    key = os.environ.get("OPENROUTER_API_KEY")
    if not LIVE_LLM or not key:
        pytest.skip("OpenRouter live run required")
    before, finishes, fixture = usage(), Finishes(), catalog()
    try:
        if not MODEL.startswith("google/gemini-"):
            row.update(status="ERROR", issues=["configured model is not Gemini"])
            pytest.fail(row["issues"][0], pytrace=False)
        model = create_chat_model(key, MODEL, "https://openrouter.ai/api/v1", max_retries=0,
                                  callbacks=[budget.LiveBudget(), finishes])
        run(case, model, fixture, row["actual"])
        if not budget.EXHAUSTED:
            row["issues"] = assess(case, row["actual"])
            row["status"] = verdict(row["issues"])
    except Exception as error:
        row.update(status="ERROR", issues=["execution: " + type(error).__name__])
    finally:
        row.update(usage_delta(before), truncations=finishes.truncations, retries=finishes.retries,
                   catalog_requests=sum(fixture.calls.values()))
        if budget.EXHAUSTED:
            row.update(status="SKIPPED", issues=["budget interrupted the scenario"])
        elif row["status"] != "ERROR" and (row["errors"] > finishes.retries or
                                           row["requests"] < len(row["actual"])):
            row.update(status="ERROR", issues=row["issues"] + ["incomplete model calls or provider errors"])
    if row["status"] == "INCONCLUSIVE":
        pytest.skip(" | ".join(row["issues"]))
    if row["status"] in ("FAIL", "ERROR"):
        pytest.fail(" | ".join(row["issues"]), pytrace=False)
