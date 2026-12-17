"""The question-answering agent with its middleware, run by the real create_agent with a fake chat model."""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.middleware import EMPTY_ANSWER_FALLBACK, QAContext
from app.agent.qa_agent import build_qa_agent
from app.agent.tools import make_tools


class FakeToolModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


FACTS = {2: {"numista_id": "N#D2", "identification": {"title": "20 Demo Dollars 2003", "country": "Demo Republic"}}}


def run(responses, numbers=(2,)):
    agent = build_qa_agent(FakeToolModel(messages=iter(responses)), make_tools())
    context = QAContext(kind="banknote", numbers=numbers, selected_numbers=numbers, facts=FACTS)
    return agent.invoke({"messages": [HumanMessage("what is it?")]}, context=context)["messages"]


def tool_call(number):
    return AIMessage("", tool_calls=[{"name": "get_identification", "args": {"number": number}, "id": "call-1"}])


def test_tool_call_for_an_item_of_this_chat_returns_our_own_identification():
    messages = run([tool_call(2), AIMessage("A 20 Demo Dollars note.")])
    [result] = [m for m in messages if isinstance(m, ToolMessage)]
    assert result.status == "success" and "20 Demo Dollars 2003" in result.content
    assert messages[-1].content == "A 20 Demo Dollars note."


def test_tool_call_for_another_item_is_refused_before_the_tool_runs():
    messages = run([tool_call(5), AIMessage("sorry")])
    [result] = [m for m in messages if isinstance(m, ToolMessage)]
    assert result.status == "error" and "not part of this chat" in result.content


def test_empty_answer_is_replaced():
    assert run([AIMessage("")])[-1].content == EMPTY_ANSWER_FALLBACK


def test_without_items_the_model_is_not_called():
    messages = run([], numbers=())  # the fake model has no responses: a call would fail
    assert "couldn't find" in messages[-1].content
