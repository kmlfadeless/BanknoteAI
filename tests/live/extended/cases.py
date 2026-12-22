"""Explicit pytest path only. No live calls during collection or dataset validation."""
import json
import logging
import os
from collections import Counter
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent import countries
from app.agent.chat_store import InMemoryChatStore
from app.agent.compare import LocalComparator
from app.agent.graph import Dependencies, build_graph
from app.agent.llm import LlmBrain, create_chat_model
from app.agent.memory import ShortTermMemory
from app.agent.qa_agent import build_qa_agent
from app.agent.results import InMemoryResultsStore
from app.agent.schemas import SearchCriteria
from app.agent.service import ChatService
from app.tools.graph import make_graph_tools
from app.tools import build_registry
from tests.conftest import FakePictures, LIVE_LLM
from tests.live import budget
from tests.live.test_live_llm import MODEL

from .catalog import catalog
from .checks import assess, geographic_question, observe, verdict, warnings
from .diagnostics import CallLog, Warnings, absorbed, describe
from .report import usage, usage_delta

SCENARIOS = json.loads(Path(__file__).with_name("scenarios.json").read_text(encoding="utf-8"))


def workflow(model, fixture):
    # Same in-memory production wiring as tests/live/test_live_llm.py. No external catalog or image client.
    registry = build_registry(None)
    store, memory = InMemoryResultsStore(), ShortTermMemory(ttl_seconds=3600)
    deps = Dependencies(brain=Strict(model), tools=make_graph_tools(FakePictures()), store=store,
                        qa_agent=build_qa_agent(model, registry), catalog=fixture, memory=memory,
                        comparator=LocalComparator(), registry=registry, search_model=model, lazy_pictures=True)
    graph = build_graph(deps, checkpointer=InMemorySaver())
    service = ChatService(graph, store, memory, InMemoryChatStore(), fixture)
    service.deps = deps
    return service


class Strict(LlmBrain):
    """The app goes on without an analysis it could not get; here that failure is the result, by its own type."""

    def _failed(self, role, error):
        super()._failed(role, error)
        if role == "analysis":
            raise error


def semantic_turn(brain, case, log):
    words, kind = case["messages"][0], case["kind"]
    log.step = "analysis"
    analysis = brain.analyze([HumanMessage(words)], "choose_era", kind, "")
    update = analysis.criteria_update
    criteria = SearchCriteria().merged(update)
    if update and update.place:
        place = countries.find_places(update.place, criteria.year_from, criteria.year_to)
        criteria = criteria.with_place(place.countries, place.related, place.regions, None if place else update.place)
    candidates = []
    if case["level"] == "identify" and not budget.EXHAUSTED:
        log.step = "identification"
        candidates = brain.identify(kind, criteria, description=words)
    return {"analysis": analysis.model_dump(), "criteria": criteria.model_dump(),
            "description_sent": words if case["level"] == "identify" and not budget.EXHAUSTED else "",
            "identifications": [h.model_dump() for h in candidates or []]}, {}


def run(case, model, fixture, turns, log, progress):
    progress["stage"] = "setup"
    if case["level"] == "workflow":
        service = workflow(model, fixture)
        chat_id = service.new_chat("extended")
        service.choose_kind("extended", chat_id, case["kind"])
    messages = list(case["messages"])
    for index, message in enumerate(messages):
        log.turn, log.step = index + 1, case["level"]
        progress["stage"] = f"turn {index + 1}"
        before = Counter(fixture.calls)
        first_page = len(fixture.pages)
        if case["level"] == "workflow":
            reply = service.send("extended", chat_id, message)
            state = service._graph.get_state({"configurable": {"thread_id": chat_id}}).values
        else:
            state, reply = semantic_turn(Strict(model), case, log)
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
    before, log, fixture, progress = usage(), CallLog(), catalog(), {"stage": "setup"}
    app_warnings = Warnings(lambda: log.turn)
    logging.getLogger("app").addHandler(app_warnings)
    try:
        if not MODEL.startswith("google/gemini-"):
            row.update(status="ERROR", issues=["configured model is not Gemini"],
                       error={"category": "evaluation", "stage": "setup", "exception": None})
            pytest.fail(row["issues"][0], pytrace=False)
        model = create_chat_model(key, MODEL, "https://openrouter.ai/api/v1", max_retries=0,
                                  callbacks=[budget.LiveBudget(), log])
        run(case, model, fixture, row["actual"], log, progress)
        if not budget.EXHAUSTED:
            progress["stage"] = "assessment"
            row["issues"] = assess(case, row["actual"])
            row["warnings"] = warnings(row["actual"])
            row["status"] = verdict(row["issues"])
            if row["status"] == "ERROR":
                row["error"] = {"category": "application", "stage": "assessment", "exception": None}
    except KeyboardInterrupt as error:
        row.update(status="SKIPPED", issues=[f"interrupted during {progress['stage']}"],
                   error=describe(error, progress["stage"]))
        raise
    except Exception as error:
        row["error"] = describe(error, progress["stage"])
        row.update(status="ERROR", issues=[f"{row['error']['category']} error during {progress['stage']}: "
                                           f"{type(error).__name__}"])
    finally:
        logging.getLogger("app").removeHandler(app_warnings)
        row.update(usage_delta(before), truncations=log.truncations, retries=log.retries,
                   catalog_requests=sum(fixture.calls.values()), calls=log.calls, app_warnings=app_warnings.records)
        failed = absorbed(log.unrecovered(), app_warnings.records)
        if budget.EXHAUSTED:
            row.update(status="SKIPPED", issues=["budget interrupted the scenario"])
        elif failed and row["status"] in ("FAIL", "INCONCLUSIVE"):
            # The failure may follow from the lost call: report its category, keep the failed checks.
            first = failed[0]
            row["error"] = {"category": first.get("category", "provider"), "stage": f"turn {first['turn']}",
                            "exception": first.get("error")}
            row.update(status="ERROR", issues=[f"{len(failed)} absorbed failure(s): "
                                               f"{', '.join(c.get('error', '?') for c in failed)}"] + row["issues"])
        elif failed and row["status"] == "PASS":
            row["warnings"] = row["warnings"] + [f"{len(failed)} failure(s) absorbed by the application"]
    if row["status"] == "INCONCLUSIVE":
        pytest.skip(" | ".join(row["issues"]))
    if row["status"] in ("FAIL", "ERROR"):
        pytest.fail(" | ".join(row["issues"]), pytrace=False)
