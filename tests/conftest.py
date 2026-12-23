import os
import socket
from urllib.parse import urlparse

# --- Offline guard (before anything from the app is imported) ------------------------------------------------------
# The tests never use real credentials, never read the .env, never trace and never reach the internet. The only
# connections allowed are local ones and the throwaway test database (scripts/test-offline.sh).
# Live mode (BANKNOTEAI_LIVE_LLM=1, only `make test-llm`): the OpenRouter key stays and OpenRouter is reachable;
# every other key is still removed and every other host still blocked (no Numista, no Commons, no tracing).
LIVE_LLM = os.environ.get("BANKNOTEAI_LIVE_LLM") == "1"
os.environ["BANKNOTEAI_NO_DOTENV"] = "1"
if not LIVE_LLM:  # the live tests keep the developer's own limits (config.local.yaml)
    os.environ["BANKNOTEAI_NO_LOCAL_CONFIG"] = "1"
for _name in ("NUMISTA_API_KEY", "OPENROUTER_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY", "GOOGLE_CLIENT_SECRET"):
    if not (LIVE_LLM and _name == "OPENROUTER_API_KEY"):
        os.environ[_name] = ""
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"

_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1", urlparse(os.environ.get("DATABASE_URL", "")).hostname or "localhost"}


class OutboundNetworkBlocked(RuntimeError):
    pass


_real_connect = socket.socket.connect


_LIVE_HOST = "openrouter.ai"
_live_addresses: set[str] = set()


def _is_openrouter(host: str) -> bool:
    if not LIVE_LLM:
        return False
    if host not in _live_addresses:  # resolved again on a miss: the provider's addresses may rotate
        _live_addresses.update(info[4][0] for info in socket.getaddrinfo(_LIVE_HOST, 443))
    return host in _live_addresses


def _guarded_connect(self, address):
    host = address[0] if isinstance(address, tuple) else None
    if host is not None and host not in _ALLOWED_HOSTS and not _is_openrouter(host):
        raise OutboundNetworkBlocked(f"tests may not connect to {host}")
    return _real_connect(self, address)


socket.socket.connect = _guarded_connect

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
from app.tools.graph import make_graph_tools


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
        self.history_calls: list[tuple] = []  # (kind, items, detail): what the history writer was given

    def queue(self, **kwargs):
        if isinstance(kwargs.get("criteria_update"), dict):
            kwargs["criteria_update"] = CriteriaUpdate(**kwargs["criteria_update"])
        self.analyses.append(InputAnalysis(**kwargs))

    def analyze(self, messages, phase, kind, items, objective=None):
        self.last_items = items
        self.last_known = objective  # what the analyzer was told we know (our own data)
        self.seen += [str(m.content) for m in messages] + [items]
        return self.analyses.popleft()

    def clarification_question(self, kind, criteria, reason, settled=()):
        self.clarifications += 1
        self.last_reason = reason
        self.seen.append(criteria.model_dump_json())
        return f"clarification {self.clarifications}: missing {', '.join(criteria.missing())}"

    def history(self, kind, items, detail):
        self.history_calls.append((kind, items, detail))
        return {i["number"]: f"{'Story' if detail else 'Intro'} of {i['name']}." for i in items}

    def overview(self, kind, criteria, question=""):
        self.overview_calls += 1
        self.overview_question = question
        self.seen.append(criteria.model_dump_json())
        return self.overview_info

    def identify(self, kind, criteria, objective=None, description=""):
        self.identify_calls += 1
        self.last_description = description
        self.last_objective = objective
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


class Download:
    """An answer of a picture host, streamed like `requests` does; read: how many bytes were taken from it."""

    def __init__(self, content=b"", kind="image/png", status=200, chunks=None, **headers):
        self.headers, self.status_code = {"Content-Type": kind, **headers}, status
        self._chunks, self.read, self.closed = chunks if chunks is not None else [content], 0, False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def iter_content(self, size):
        for chunk in self._chunks:
            self.read += len(chunk)
            yield chunk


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
    deps = Dependencies(brain=brain, tools=make_graph_tools(pictures), store=store, qa_agent=qa, catalog=catalog,
                        memory=memory, comparator=LocalComparator())
    chats = InMemoryChatStore()
    service = ChatService(build_graph(deps, checkpointer=InMemorySaver()), store, memory, chats, catalog)
    for user in ("user-1", "user-2"):
        service.remember_user(user, None, None)  # signed in once
    chat_id = service.new_chat("user-1")

    class Chat:
        def __init__(self):
            self.brain, self.qa, self.store, self.service, self.id = brain, qa, store, service, chat_id
            self.memory, self.clock, self.chats, self.catalog = memory, clock, chats, catalog
            self.pictures = pictures
            self.graph_deps = deps

        def choose(self, kind="banknote"):
            return service.choose_kind("user-1", self.id, kind)

        def era(self, period="unknown"):
            return service.choose_period("user-1", self.id, period)

        def start(self, kind="banknote", era=None):
            """Banknote / Coin, then Modern / Historical / Unknown if given (else the description is typed at once,
            which the era question allows)."""
            reply = self.choose(kind)
            return self.era(era) if era else reply

        def say(self, text="…", **analysis):
            brain.queue(**analysis)
            return service.send("user-1", self.id, text)

        def state(self):
            return service._graph.get_state({"configurable": {"thread_id": self.id}}).values

    return Chat()


def sign_in(client, user):
    """A website session of this user, as Google's callback writes it."""
    service = client.application.extensions.get("chat_service")
    since = service.account_since(user["id"]) if service else None
    with client.session_transaction() as session:
        session["user"] = {**user, "since": since}


# --- Test kinds -------------------------------------------------------------------------------------------------------
# unit: isolated (no graph run, no service, no database, no web app); integration: the offline end-to-end tests
# (graph, chat service, Flask app or the test database); llm: live model tests (tests/live, `make test-llm` only).
INTEGRATION_FIXTURES = {"chat", "fx", "client", "pool", "app"}


def pytest_addoption(parser):
    parser.addoption("--export-api-fixtures", action="store_true", default=False,
                     help="write the /api/ contract responses to tests/fixtures/api/ (tests/test_api_contract.py)")


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: offline end-to-end test (graph, service, web app, database)")
    config.addinivalue_line("markers", "llm: live model test through OpenRouter (make test-llm only)")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "tests/live/" in item.nodeid.replace("\\", "/"):
            item.add_marker(pytest.mark.llm)
            if not LIVE_LLM:
                item.add_marker(pytest.mark.skip(reason="live model tests run only with make test-llm"))
        elif INTEGRATION_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.integration)


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    """Commons retries a busy search after a pause: none in tests."""
    monkeypatch.setattr("app.agent.pictures.RETRY_AFTER", (0, 0))
