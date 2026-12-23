"""The question-answering agent with its middleware, run by the real create_agent with a fake chat model."""

import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.middleware import EMPTY_ANSWER_FALLBACK, QAContext
from app.agent.qa_agent import build_qa_agent
from app.services import budget
from app.tools import build_registry


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


FACTS = {2: {"catalog_record": True, "certainty": "partly checked",
             "our_identification": {"title": "20 Demo Dollars 2003", "country": "Demo Republic"}}}


def run(responses, numbers=(2,), enabled=None, model=None):
    model = model or FakeToolModel(messages=iter(responses))
    agent = build_qa_agent(model, build_registry())
    context = QAContext(kind="banknote", numbers=numbers, selected_numbers=numbers, facts=FACTS,
                        enabled_tools=enabled)
    return agent.invoke({"messages": [HumanMessage("what is it?")]}, context=context)["messages"]


def tool_call(number):
    return AIMessage("", tool_calls=[{"name": "get_identification", "args": {"number": number}, "id": "call-1"}])


def test_tool_call_for_an_item_of_this_chat_returns_our_own_identification():
    turn = budget.TurnBudget()
    with budget.opened(turn):
        messages = run([tool_call(2), AIMessage("A 20 Demo Dollars note.")])
    [result] = [m for m in messages if isinstance(m, ToolMessage)]
    assert result.status == "success" and "20 Demo Dollars 2003" in result.content
    assert turn.used["tool_calls"] == 1  # LangChain's tool node ran the @tool; the registry charged it once
    assert messages[-1].content == "A 20 Demo Dollars note."


def test_tool_call_for_another_item_is_refused_before_the_tool_runs():
    messages = run([tool_call(5), AIMessage("sorry")])
    [result] = [m for m in messages if isinstance(m, ToolMessage)]
    assert result.status == "error" and "not part of this chat" in result.content


def test_malformed_item_numbers_never_break_the_agent_or_reach_another_item():
    for args in ({"numbers": 1}, {"number": "5"}, {"number": None}, {"numbers": ["x", 5]}):
        call_ = AIMessage("", tool_calls=[{"name": "get_identification", "args": args, "id": "call-1"}])
        [result] = [m for m in run([call_, AIMessage("sorry")]) if isinstance(m, ToolMessage)]
        assert result.status == "error" and "20 Demo Dollars" not in result.content


def test_empty_answer_is_replaced():
    assert run([AIMessage("")])[-1].content == EMPTY_ANSWER_FALLBACK


def test_without_items_the_model_is_not_called():
    messages = run([], numbers=())  # the fake model has no responses: a call would fail
    assert "couldn't find" in messages[-1].content


class RecordingModel(FakeToolModel):
    """Records the tools offered, the system prompt and the data message of every call."""

    offered: list = []
    prompts: list = []
    data: list = []

    def bind_tools(self, tools, **kwargs):
        RecordingModel.offered.append(sorted(t.name for t in tools))
        return self

    def _generate(self, messages, *args, **kwargs):
        RecordingModel.prompts.append(str(messages[0].content))
        RecordingModel.data.append(str(messages[1].content))
        return super()._generate(messages, *args, **kwargs)


def test_the_model_gets_a_short_index_as_data_and_the_tools_follow_the_switches():
    RecordingModel.offered, RecordingModel.prompts, RecordingModel.data = [], [], []
    run([], model=RecordingModel(messages=iter([AIMessage("ok")])))
    assert "search_issuer_knowledge" in RecordingModel.offered[0] and "get_identification" in RecordingModel.offered[0]
    assert json.loads(RecordingModel.data[0])["items_by_number"]["2"] == {
        "catalog_record": True, "certainty": "partly checked", "our_title": "20 Demo Dollars 2003"}  # the rest through the tools
    assert "20 Demo Dollars" not in RecordingModel.prompts[0]
    RecordingModel.offered = []
    run([], model=RecordingModel(messages=iter([AIMessage("ok")])), enabled=frozenset({"get_identification"}))
    assert RecordingModel.offered[0] == ["get_identification"]


def test_a_switched_off_tool_is_refused_even_if_the_model_calls_it():
    call = AIMessage("", tool_calls=[{"name": "search_issuer_knowledge", "args": {"query": "hryvnia"}, "id": "c1"}])
    messages = run([call, AIMessage("from what I know")], enabled=frozenset({"get_identification"}))
    [result] = [m for m in messages if isinstance(m, ToolMessage)]
    assert result.status == "error"


def test_qa_retrieves_reference_notes_through_a_tool():
    call = AIMessage("", tool_calls=[{"name": "search_issuer_knowledge", "args": {"query": "karbovanets"},
                                      "id": "c1"}])
    messages = run([call, AIMessage("It is a coupon.")])
    [result] = [m for m in messages if isinstance(m, ToolMessage)]
    assert result.status == "success" and "ua_karbovanets" in result.content and "wikipedia" in result.content


# --- Tool failures: the model gets a reason code and a fixed description, never the exception's text ------------

SECRET_TEXT = ("upstream said: Authorization: Bearer sk-or-v1-SECRET123abcdef0123456789 at https://internal.example/private?key=abc "
               "from /home/app/secret/path.py, customer wrote 'my name is Jane Roe'")


def failing_tool_model(error):
    """A registry whose get_identification raises `error`; the run's tool message is returned."""
    from app.tools import registry as registry_module

    class Failing(registry_module.ToolRegistry):
        def call(self, name, arguments, context, execute=None):
            raise error

    registry = build_registry()
    registry.__class__ = Failing
    agent = build_qa_agent(FakeToolModel(messages=iter([tool_call(2), AIMessage("sorry")])), registry)
    context = QAContext(kind="banknote", numbers=(2,), selected_numbers=(2,), facts=FACTS)
    return agent.invoke({"messages": [HumanMessage("what is it?")]}, context=context)["messages"]


def test_a_failing_tool_gives_the_model_a_reason_code_and_no_raw_error_text(caplog):
    for error in (RuntimeError(SECRET_TEXT), ValueError(SECRET_TEXT), TimeoutError(SECRET_TEXT)):
        messages = failing_tool_model(error)
        [result] = [m for m in messages if isinstance(m, ToolMessage)]
        payload = json.loads(result.content)
        assert result.status == "error" and payload["error"] == "tool_failed" and payload["retry"] is False
        assert payload["description"] and type(error).__name__ not in result.content
        sent = json.dumps([m.content for m in messages])
        for secret in ("SECRET123", "Bearer", "internal.example", "/home/app", "Jane Roe", "upstream"):
            assert secret not in sent
    # Our log keeps the traceback for diagnosis; in production every log line passes the central redaction.
    from app.services.redaction import redact

    [record, *_] = [r for r in caplog.records if r.name == "app.agent.middleware" and r.exc_info]
    assert "sk-or-v1" not in redact(caplog.text) and "Authorization: [REDACTED]" in redact(caplog.text)


def test_a_refused_tool_call_gives_the_model_the_refusal_code_and_our_own_reason():
    from app.tools.registry import ToolRefused

    messages = failing_tool_model(ToolRefused("get_identification", "tool budget of this message used up",
                                              "tool_budget"))
    [result] = [m for m in messages if isinstance(m, ToolMessage)]
    assert result.status == "error" and json.loads(result.content) == {
        "error": "tool_budget", "description": "tool budget of this message used up", "retry": False}


# --- Tracing: the QA agent's model calls report to the callbacks of the graph run that started it ---------------

def test_the_qa_agent_model_calls_reach_the_callbacks_of_the_run_that_started_it():
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.runnables import RunnableLambda

    class Seen(BaseCallbackHandler):
        def __init__(self):
            self.model_calls, self.tags = 0, []

        def on_chat_model_start(self, serialized, messages, *, tags=None, **kwargs):
            self.model_calls += 1
            self.tags.append(tags)

    agent = build_qa_agent(FakeToolModel(messages=iter([tool_call(2), AIMessage("A note.")])), build_registry())
    context = QAContext(kind="banknote", numbers=(2,), selected_numbers=(2,), facts=FACTS)
    seen = Seen()
    node = RunnableLambda(lambda payload: agent.invoke(payload, context=context))  # as a graph node calls it
    turn = budget.TurnBudget()
    with budget.opened(turn):
        result = node.invoke({"messages": [HumanMessage("what is it?")]},
                             config={"callbacks": [seen], "tags": ["answer_question"],
                                     "configurable": {"thread_id": "t-1"}})
    assert result["messages"][-1].content == "A note."
    assert seen.model_calls == 2 and all("answer_question" in (t or []) for t in seen.tags)
