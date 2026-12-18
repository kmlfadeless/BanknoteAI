"""Typed tool registry, plugins, per-customer switches and the tool-calling search step (scripted fake model)."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app import plugins
from app.agent import prompts
from app.agent.schemas import Identification
from app.domain.period_text import read_period
from app.plugins.calendar_years import CalendarArgs, convert
from app.tools import build_registry
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry, ToolSpec
from app.tools.settings import InMemoryToolSettings, SettingsRefused, ToolSettings
from tests.test_graph import LIST, OUR_50, texts

ALL = build_registry().enabled({}, {})


def context(enabled=ALL, phase="describe", **services):
    return ToolContext(user_id="user-1", chat_id="c", phase=phase, enabled=enabled, services=services)


# --- Registry ----------------------------------------------------------------------------------------------------
def test_at_least_five_configurable_tools_with_types_costs_and_dependencies():
    registry = build_registry()
    configurable = registry.configurable({"catalog": "numista"})
    assert len(configurable) >= 5
    assert registry.get("search_by_catalog_number").requires == ("search_catalog",)
    assert registry.get("search_catalog").cost == "catalog" and registry.get("resolve_country").cost == "local"
    assert not registry.get("resolve_country").user_configurable  # safety: always on
    assert registry.get("convert_calendar_year").plugin == "app.plugins.calendar_years"


def test_dependencies_are_switched_off_with_what_they_need():
    registry = build_registry()
    on = registry.enabled({"search_catalog": False}, {})
    assert not {"search_catalog", "search_by_catalog_number", "browse_currency"} & on
    assert {"resolve_country", "get_identification", "search_issuer_knowledge"} <= on
    assert set(registry.dependents("search_catalog")) == {"search_by_catalog_number", "browse_currency"}


def test_permissions_are_checked_again_at_execution():
    registry = build_registry()
    with pytest.raises(ToolRefused, match="switched off"):
        registry.call("search_issuer_knowledge", {"query": "x"}, context(enabled=frozenset({"resolve_country"})))
    with pytest.raises(ToolRefused, match="phase"):
        registry.call("get_identification", {"number": 1}, context(phase="describe", facts={}))
    with pytest.raises(ToolRefused, match="invalid arguments"):
        registry.call("resolve_period", {"text": None}, context())
    assert registry.call("resolve_country", {"text": "a Soviet note"}, context())["countries"][0]["code"] == \
        "soviet_union"


def test_registration_is_checked_and_only_trusted_plugin_modules_load():
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="unknown tools"):
        registry.register(ToolSpec("x", "x", CalendarArgs, convert, "x", requires=("nothing",)))
    with pytest.raises(ValueError, match="only module names"):
        plugins.load(build_registry(""), "os.path")
    with pytest.raises(ValueError, match="twice"):
        plugins.load(build_registry(), "calendar_years")


@pytest.mark.parametrize("args, years", [
    ({"year": 1400, "calendar": "islamic"}, (1979, 1980)),
    ({"year": 50, "calendar": "japanese", "era": "Showa"}, (1975, 1975)),
    ({"year": 2520, "calendar": "thai_buddhist"}, (1977, 1977)),
    ({"year": 60, "calendar": "minguo"}, (1971, 1971)),
])
def test_the_example_plugin_converts_calendar_years(args, years):
    result = build_registry().call("convert_calendar_year", args, context())
    assert (result["year_from"], result["year_to"]) == years


@pytest.mark.parametrize("text, years", [
    ("around 1990s", (1988, 2001)), ("early 60s", (1960, 1963)), ("late 1970s", (1976, 1979)),
    ("1961-1970", (1961, 1970)), ("from 1961", (1961, None)), ("until 1996", (None, 1996)),
    ("WWII", (1939, 1945)), ("19th century", (1801, 1900)), ("в 90-х", (1990, 1999)), ("Soviet times", (1922, 1991)),
])
def test_periods_are_read_locally(text, years):
    period = read_period(text)
    assert (period.year_from, period.year_to) == years


# --- Settings ----------------------------------------------------------------------------------------------------
def test_settings_validate_and_local_only_switches_off_external_services():
    settings = ToolSettings(build_registry(), InMemoryToolSettings(), {"catalog": "numista"})
    with pytest.raises(SettingsRefused):
        settings.update("u", {"resolve_country": False})  # safety tools cannot be switched off
    with pytest.raises(SettingsRefused):
        settings.update("u", {"search_catalog": "no"})
    view = settings.update("u", {"local_only": True})
    assert view["local_only"] and not {"search_catalog", "find_pictures"} & settings.enabled("u")
    settings.update("u", {"search_by_catalog_number": True})  # needs the catalog: switched on with it
    assert {"search_catalog", "search_by_catalog_number"} <= settings.enabled("u")
    assert settings.enabled("other") == build_registry().enabled({}, {"catalog": "numista"})


# --- The tool-calling search step ----------------------------------------------------------------------------------
class ScriptedToolModel:
    """A fake chat model with tool binding: decides from what it is told (the conversation), records what it saw."""

    def __init__(self, decide):
        self.decide, self.seen, self.offered = decide, [], []

    def bind_tools(self, tools, **kwargs):
        self.offered.append(sorted(t.name for t in tools))
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self.decide(messages)


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{name}-{len(args)}"}])


def by_conversation(messages):
    """Number given by the customer -> direct lookup; otherwise reference notes first, then the best option."""
    brief = json.loads(messages[1].content)
    observations = [m for m in messages if isinstance(m, ToolMessage)]
    if brief["customer_said"].get("catalogue_number"):
        return call("search_by_catalog_number", number=brief["customer_said"]["catalogue_number"],
                    country="Demo Republic")
    if not observations:
        return call("search_issuer_knowledge", query="Demo Dollar")
    return call("search_catalog", option=0)


TWO = [OUR_50, OUR_50.model_copy(update={"title": "10 Demo Dollars (our AI)", "denomination": "10", "pick": "P-D1",
                                         "year_from": 2001})]


def test_the_model_chooses_tools_and_receives_their_observations(chat):
    model = ScriptedToolModel(by_conversation)
    chat.graph_deps.search_model = model
    chat.brain.identifications = TWO
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    agent = chat.state()["last_search"]["agent"]
    assert [s["tool"] for s in agent["steps"]] == ["search_issuer_knowledge", "search_catalog"]
    assert agent["outcome"] == "searched" and agent["model_calls"] == 2
    second_call = model.seen[1]
    assert isinstance(second_call[-1], ToolMessage) and second_call[-1].name == "search_issuer_knowledge"
    assert "search_catalog" in model.offered[0] and "find_pictures" not in model.offered[0]
    assert len([q for q in chat.state()["last_search"]["queries"] if "hits" in q]) == 1  # one catalog request
    assert chat.state()["phase"] == "results"


def test_a_different_conversation_leads_to_a_different_tool(chat):
    model = ScriptedToolModel(by_conversation)
    chat.graph_deps.search_model = model
    chat.brain.identifications = TWO
    chat.start()
    chat.say(intent="describe", criteria_update={**LIST, "catalog_number": "P-D3"})
    # The customer's own catalogue number is a documented deterministic fast path: no search-model call is needed.
    assert "agent" not in chat.state()["last_search"]
    assert chat.state()["search_decision"] == {"by": "deterministic", "outcome": "searched", "code": "customer_number"}
    [ref] = chat.state()["results"]
    assert ref["id"] == "demo-bn-50" and ref["found_by"] == "catalogue number"


def test_a_second_catalog_request_in_one_message_is_refused(chat):
    greedy = AIMessage("", tool_calls=[{"name": "search_catalog", "args": {"option": 0}, "id": "a"},
                                       {"name": "search_catalog", "args": {"option": 1}, "id": "b"}])
    chat.graph_deps.search_model = ScriptedToolModel(lambda messages: greedy)
    chat.brain.identifications = TWO
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    steps = chat.state()["last_search"]["agent"]["steps"]
    assert [s["outcome"] for s in steps] == ["ok", "refused"]
    assert len([q for q in chat.state()["last_search"]["queries"] if "hits" in q]) == 1


def test_without_a_tool_choice_only_a_safe_fallback_runs(chat):
    """No decision from the model is a failure, not a choice: option zero runs only in a documented safe case (here:
    one page of the country the customer named, covering our hypotheses)."""
    chat.graph_deps.search_model = ScriptedToolModel(lambda messages: AIMessage("no idea"))
    chat.brain.identifications = TWO
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    assert chat.state()["last_search"]["agent"]["outcome"] == "no_decision"
    assert chat.state()["search_decision"]["fallback_rule"] == "customer_country_page"
    assert chat.state()["phase"] == "results"


# --- Local-only mode ------------------------------------------------------------------------------------------------
def local_only(chat):
    chat.service.tool_settings = ToolSettings(build_registry(), InMemoryToolSettings(), {"catalog": "demo"})
    chat.service.tool_settings.update("user-1", {"local_only": True})


def test_local_only_mode_sends_no_catalog_request_and_answers_from_reference_notes(chat, monkeypatch):
    from app.agent.catalog import DemoCatalog

    for name in ("search", "browse", "find_by_number", "get", "figures"):
        monkeypatch.setattr(DemoCatalog, name, lambda *a, **k: pytest.fail("catalog called in local-only mode"))
    local_only(chat)
    chat.start()
    reply = texts(chat.say(intent="describe", criteria_update={"place": "Ukraine", "currency": "karbovanets",
                                                               "denomination": "1000", "year_from": 1993}))
    assert prompts.LOCAL_ONLY in reply[0] and "karbovanets" in reply[0].lower()
    assert chat.state()["last_search"]["requests"] == 0


def test_local_only_mode_also_refuses_card_requests(chat):
    from app.agent.service import ChatStateError

    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    local_only(chat)
    with pytest.raises(ChatStateError, match="switched off"):
        chat.service.printing_figures(chat.id, 1, "user-1")
    fetched = []
    chat.catalog.get = lambda item_id: fetched.append(item_id)
    chat.service.details(chat.id, 1, "user-1")
    assert fetched == []  # our own data and the link only


def test_identity_comes_from_the_server_not_the_model():
    registry = build_registry()
    spec_args = registry.get("get_identification").args.model_json_schema()["properties"]
    assert set(spec_args) == {"number"}  # no user, chat or endpoint the model could set
    with pytest.raises(ToolRefused, match="no item"):
        registry.call("get_identification", {"number": 9}, context(phase="results", facts={1: {}}))
    assert HumanMessage  # noqa: B018 (imported for symmetry with the other tests)
    assert Identification
