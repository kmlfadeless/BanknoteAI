"""The four manually found cases with the real model (live, on demand; about 3-5 requests each).

    sh scripts/test-live.sh tests/live/test_manual_cases.py --ignore=tests/live/test_live_llm.py

(the script always passes tests/live: without the --ignore, the other live tests would run and spend the budget too;
the extended suite is never collected here.) Plain `pytest` skips these tests: live mode needs the script.

The customers' exact words (tests/manual_cases.py) against the same synthetic conditions as the offline end-to-end
tests (tests/test_manual_regressions.py): the zero euro cases through the real Numista adapter over a fake HTTP
session (no issuer of that name; zero Numista requests), the others on the synthetic catalog. The model reads the
words itself, so the assertions are about structured results (criteria, mode, themes, shown records), never wording.
"""

import os

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.chat_store import InMemoryChatStore
from app.agent.compare import LocalComparator
from app.agent.graph import Dependencies, build_graph
from app.agent.llm import LlmBrain, create_chat_model
from app.agent.memory import ShortTermMemory
from app.agent.results import InMemoryResultsStore
from app.agent.service import ChatService
from app.tools.graph import make_graph_tools
from tests import manual_cases as m
from tests.conftest import FakePictures, FakeQAAgent
from tests.live.test_live_llm import BUDGET, MODEL

pytestmark = pytest.mark.llm


@pytest.fixture
def manual():
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        pytest.skip("no OpenRouter key")
    model = create_chat_model(key, MODEL, os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
                              max_retries=0, callbacks=[BUDGET])

    def chat(catalog, kind):
        store, memory = InMemoryResultsStore(), ShortTermMemory(ttl_seconds=3600)
        deps = Dependencies(brain=LlmBrain(model), tools=make_graph_tools(FakePictures()), store=store,
                            qa_agent=FakeQAAgent(), catalog=catalog, memory=memory, comparator=LocalComparator())
        service = ChatService(build_graph(deps, checkpointer=InMemorySaver()), store, memory, InMemoryChatStore(),
                              catalog)
        chat_id = service.new_chat("user-1")
        service.choose_kind("user-1", chat_id, kind)  # a button: no model call

        class Manual:
            def say(self, text):
                return service.send("user-1", chat_id, text)

            def state(self):
                return service._graph.get_state({"configurable": {"thread_id": chat_id}}).values

            def shown(self):
                return [r["id"] for r in self.state().get("results", [])]

        return Manual()

    return chat


def countries(chat) -> list[str]:
    return chat.state()["criteria"]["countries"]


# --- 1. Zero euro notes ------------------------------------------------------------------------------------------
def test_live_zero_euro_note_with_the_gate(manual):
    catalog, session = m.zero_euro_numista()
    chat = manual(catalog, "banknote")
    chat.say(m.ZERO_EURO_GATE)
    assert countries(chat)[:1] == ["zero_euro"] and "eu" not in countries(chat)
    assert all("issuer" not in q for q in session.types_queries())  # the souvenir notes, by their face value
    assert chat.shown(), "never an empty answer"


def test_live_zero_euro_notes_about_ukraine(manual):
    catalog, session = m.zero_euro_numista()
    chat = manual(catalog, "banknote")
    chat.say(m.ZERO_EURO_UKRAINE)
    assert countries(chat)[:1] == ["zero_euro"] and "ua" in countries(chat) and "eu" not in countries(chat)
    assert all("issuer" not in q for q in session.types_queries())  # never Ukraine's own page
    assert chat.shown() and "numista-4001" not in chat.shown()  # no hryvnia note


# --- 2. Belarus before the redenomination ------------------------------------------------------------------------
@pytest.mark.parametrize("text", [m.BELARUS_BEFORE, m.BELARUS_AROUND])
def test_live_belarus_before_the_redenomination(manual, text):
    chat = manual(m.manual_catalog(), "banknote")
    chat.say(text)
    assert countries(chat) == ["by"]
    assert chat.shown() and all(i.startswith("bo-") for i in chat.shown())  # a list, not "couldn't find"


# --- 3. A Soviet 1 kopek coin among 1 ruble coins ----------------------------------------------------------------
def test_live_one_kopeika_of_1991(manual):
    chat = manual(m.manual_catalog(), "coin")
    chat.say(m.KOPEIKA)
    assert chat.state()["phase"] == "results"  # no question first
    assert chat.shown() == ["su-1k"]  # no 1 ruble coin


# --- 4. Transnistria's plastic tokens ----------------------------------------------------------------------------
def test_live_transnistrian_plastic_tokens(manual):
    chat = manual(m.manual_catalog(), "coin")
    chat.say(m.TOKENS)
    objective = chat.state()["objective"]
    assert objective["mode"] == "thematic_search"
    required = " ".join(t["term"] for t in objective["themes"] if t["status"] == "required")
    assert "plastic" in required or "polymer" in required or "token" in required
    assert not any(i.startswith("pmr-c") for i in chat.shown())  # never the ordinary coins
