"""The question-answering agent with its middleware, run by the real create_agent with a fake chat model."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.middleware import EMPTY_ANSWER_FALLBACK, QAContext
from app.agent.qa_agent import build_qa_agent
from app.services import budget
from app.tools import build_registry


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


FACTS = {2: {"catalog_record": True,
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
    """Records the tools offered and the system prompt of every call."""

    offered: list = []
    prompts: list = []

    def bind_tools(self, tools, **kwargs):
        RecordingModel.offered.append(sorted(t.name for t in tools))
        return self

    def _generate(self, messages, *args, **kwargs):
        RecordingModel.prompts.append(str(messages[0].content))
        return super()._generate(messages, *args, **kwargs)


def test_the_prompt_has_a_short_index_and_the_tools_follow_the_switches():
    RecordingModel.offered, RecordingModel.prompts = [], []
    run([], model=RecordingModel(messages=iter([AIMessage("ok")])))
    assert "search_issuer_knowledge" in RecordingModel.offered[0] and "get_identification" in RecordingModel.offered[0]
    assert "our_title" in RecordingModel.prompts[0] and "Demo Republic" not in RecordingModel.prompts[0]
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
