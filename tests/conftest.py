import os

# Tests never send traces to LangSmith (docker compose passes the .env, which may turn tracing on).
os.environ["LANGSMITH_TRACING"] = "false"

from collections import deque

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.catalog import DemoCatalog
from app.agent.chat_store import InMemoryChatStore
from app.agent.compare import LocalComparator
from app.agent.results import InMemoryResultsStore
from app.agent.graph import Dependencies, build_graph
from app.agent.memory import ShortTermMemory
from app.agent.schemas import CriteriaUpdate, Identification, InputAnalysis
from app.agent.service import ChatService
from app.agent.tools import make_tools


class ScriptedBrain:
    """Stands in for the LLM: returns the queued analyses one per customer message. Records everything it was
    given, so tests can check that no catalog data reaches the LLM."""

    def __init__(self):
        self.identify_calls = 0
        self.overview_calls = 0
        self.overview_info = None
        self.analyses: deque[InputAnalysis] = deque()
        self.identifications: list[Identification] = []
        self.clarifications = 0
        self.seen: list[str] = []

    def queue(self, **kwargs):
        if isinstance(kwargs.get("criteria_update"), dict):
            kwargs["criteria_update"] = CriteriaUpdate(**kwargs["criteria_update"])
        self.analyses.append(InputAnalysis(**kwargs))

    def analyze(self, messages, phase, kind, items):
        self.last_items = items
        self.seen += [str(m.content) for m in messages] + [items]
        return self.analyses.popleft()

    def clarification_question(self, kind, criteria, reason):
        self.clarifications += 1
        self.last_reason = reason
        self.seen.append(criteria.model_dump_json())
        return f"clarification {self.clarifications}: missing {', '.join(criteria.missing())}"

    def overview(self, kind, criteria):
        self.overview_calls += 1
        self.seen.append(criteria.model_dump_json())
        return self.overview_info

    def identify(self, kind, criteria):
        self.identify_calls += 1
        self.last_identify_criteria = criteria
        self.seen.append(criteria.model_dump_json())
        return list(self.identifications)


class FakePictures:
    """Stands in for Wikimedia Commons: the same files for every query; records the queries (no network)."""

    def __init__(self):
        self.files, self.queries = [], []

    def search(self, query):
        self.queries.append(query)
        return list(self.files)


class FakeQAAgent:
    def __init__(self):
        self.contexts = []
        self.payloads = []

    def invoke(self, payload, context):
        self.contexts.append(context)
        self.payloads.append(payload)
        return {"messages": [*payload["messages"], AIMessage("qa answer")]}


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def chat():
    brain, qa, store, clock, catalog = ScriptedBrain(), FakeQAAgent(), InMemoryResultsStore(), Clock(), DemoCatalog()
    pictures = FakePictures()
    memory = ShortTermMemory(ttl_seconds=3600, clock=clock)
    deps = Dependencies(brain=brain, tools=make_tools(pictures), store=store, qa_agent=qa, catalog=catalog,
                        memory=memory, comparator=LocalComparator())
    chats = InMemoryChatStore()
    service = ChatService(build_graph(deps, checkpointer=InMemorySaver()), store, memory, chats, catalog)
    chat_id = service.new_chat("user-1")

    class Chat:
        def __init__(self):
            self.brain, self.qa, self.store, self.service, self.id = brain, qa, store, service, chat_id
            self.memory, self.clock, self.chats, self.catalog = memory, clock, chats, catalog
            self.pictures = pictures
            self.graph_deps = deps

        def choose(self, kind="banknote"):
            return service.choose_kind("user-1", self.id, kind)

        def method(self, method="description"):
            return service.choose_method("user-1", self.id, method)

        def start(self, kind="banknote"):
            self.choose(kind)
            return self.method()

        def say(self, text="…", **analysis):
            brain.queue(**analysis)
            return service.send("user-1", self.id, text)

        def state(self):
            return service._graph.get_state({"configurable": {"thread_id": self.id}}).values

    return Chat()


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    """Commons retries a busy search after a pause: none in tests."""
    monkeypatch.setattr("app.agent.pictures.RETRY_AFTER", 0)
