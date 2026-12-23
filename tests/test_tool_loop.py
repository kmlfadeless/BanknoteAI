"""The tool-calling loop shared by the search, review, ranking and goals agents (app/agent/tool_loop.py): scripted
models, a small registry. What each agent decides is tested with that agent."""

import json
import logging

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.agent.tool_loop import ToolLoop
from app.services import budget
from app.tools.registry import TOOL_FAILED, ToolContext, ToolRefused, ToolRegistry, ToolSpec

SECRET = "sk-or-v1-SECRET, the customer wrote 'Jane Roe'"
RAN = []


@tool
def look_up(number: int) -> dict:
    """Look something up."""
    RAN.append(number)
    return {"found": number}


@tool
def broken() -> dict:
    """Fails."""
    raise RuntimeError(SECRET)


@tool
def picky() -> dict:
    """Refuses."""
    raise ToolRefused("picky", "not this one", "not_in_list")


@tool
def not_offered() -> dict:
    """Registered, but not a tool of this step."""
    RAN.append("not_offered")
    return {}


class Model:
    """Scripted replies (an exception is raised); keeps what it was sent and offered."""

    def __init__(self, *replies):
        self.replies, self.sent, self.offered = list(replies), [], []

    def bind_tools(self, tools):
        self.offered = [t.name for t in tools]
        return self

    def invoke(self, messages):
        self.sent.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def calls(*wanted):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{n}"}
                                     for n, (name, args) in enumerate(wanted)])


def loop_of(model, max_rounds=4, enabled=None, **options):
    RAN.clear()
    registry = ToolRegistry()
    for each in (look_up, broken, picky, not_offered):
        registry.register(ToolSpec(each))
    context = ToolContext("u", "c", "results", registry.names() if enabled is None else frozenset(enabled))
    return ToolLoop("test", model, [look_up, broken, picky], registry, context, "the rules", '{"the": "brief"}',
                    max_rounds, **options)


def drain(loop):
    """Every call of every round, until the loop ends by itself."""
    results = []
    while wanted := loop.next_calls():
        results += [loop.run_tool(call) for call in wanted]
    return results


def test_the_model_reads_each_observation_and_decides_again():
    model = Model(calls(("look_up", {"number": 1}), ("look_up", {"number": 2})), AIMessage("done"))
    loop = loop_of(model)
    results = drain(loop)
    assert model.offered == ["look_up", "broken", "picky"]
    first, second = model.sent
    assert first == [SystemMessage("the rules"), HumanMessage('{"the": "brief"}')]
    assert [type(m) for m in second[2:]] == [AIMessage, ToolMessage, ToolMessage]
    assert [(m.tool_call_id, m.status, json.loads(m.content)) for m in second[3:]] == [
        ("c0", "success", {"found": 1}), ("c1", "success", {"found": 2})]
    assert [(r.name, r.args, r.status, r.code) for r in results] == [
        ("look_up", {"number": 1}, "ok", ""), ("look_up", {"number": 2}, "ok", "")]
    assert loop.outcome == "no_decision" and loop.model_calls == 2


def test_the_round_limit_ends_the_loop_without_another_model_call():
    model = Model(*[calls(("look_up", {"number": 1}))] * 5)
    loop, turn = loop_of(model, max_rounds=2), budget.TurnBudget()
    with budget.opened(turn):
        assert len(drain(loop)) == 2
    assert loop.outcome == "round_limit" and len(model.sent) == loop.model_calls == 2
    assert turn.used == {"model_calls": 2, "tool_calls": 2}


def test_a_failed_model_call_is_an_outcome_and_stays_charged(caplog):
    model = Model(calls(("look_up", {"number": 1})), RuntimeError(SECRET))
    loop, turn = loop_of(model), budget.TurnBudget()
    with budget.opened(turn):
        drain(loop)
    assert loop.outcome == "provider_error" and loop.model_calls == 1 and turn.used["model_calls"] == 2
    assert "test model failed: RuntimeError" in caplog.text and "SECRET" not in caplog.text


def test_an_exhausted_model_budget_stops_before_the_provider_is_asked():
    turn = budget.TurnBudget(budget.BudgetLimits(model_calls=1))
    model = Model(calls(("look_up", {"number": 1})), AIMessage("never asked"))
    loop = loop_of(model)
    with budget.opened(turn):
        drain(loop)
    assert loop.outcome == "budget_exhausted" and len(model.sent) == 1


@pytest.mark.parametrize("wanted, code, observation", [
    (("not_offered", {}), "not_offered", {"refused": "not a tool of the test step"}),
    ((f"look_up {SECRET}", {}), "not_offered", {"refused": "not a tool of the test step"}),
    (("picky", {}), "not_in_list", {"refused": "not this one"}),
    (("look_up", {"number": SECRET}), "invalid_arguments", {"refused": "invalid arguments: 1 problem(s)"}),
    (("look_up", None), "invalid_arguments", {"refused": "invalid arguments: 1 problem(s)"})])
def test_a_refusal_is_told_in_our_words_with_its_code(wanted, code, observation, caplog):
    caplog.set_level(logging.DEBUG)
    # Not through AIMessage: it would refuse arguments that are no dict, which some providers send.
    result = loop_of(Model()).run_tool({"name": wanted[0], "args": wanted[1], "id": "c0"})
    assert (result.status, result.code, result.observation) == ("refused", code, observation) and not RAN
    assert "SECRET" not in result.name and "SECRET" not in caplog.text


def test_a_tool_switched_off_for_the_run_is_refused_even_if_the_loop_was_given_it():
    result = loop_of(Model(), enabled=["broken"]).run_tool({"name": "look_up", "args": {"number": 1}, "id": "c0"})
    assert result.status == "refused" and not RAN


@pytest.mark.parametrize("tracebacks", [False, True])
def test_a_failed_tool_is_told_without_the_exception(tracebacks, caplog):
    model = Model(calls(("broken", {})), AIMessage("done"))
    [result] = drain(loop_of(model, tracebacks=tracebacks))
    [told] = [m for m in model.sent[1] if isinstance(m, ToolMessage)]
    assert result.status == told.status == "error" and result.code == ""
    assert json.loads(told.content) == {"error": "tool_failed", "description": TOOL_FAILED, "retry": False}
    assert "test tool broken failed: RuntimeError" in caplog.text
    assert ("SECRET" in caplog.text) is tracebacks  # by default not even in our log (the ranking's catalog data)


def test_after_a_decision_nothing_runs_and_nothing_is_charged():
    loop, turn = loop_of(Model(calls(("look_up", {"number": 1}), ("look_up", {"number": 2})))), budget.TurnBudget()
    with budget.opened(turn):
        first, second = loop.next_calls()
        loop.run_tool(first)
        late = loop.run_tool(second, refused="already decided")
    assert (late.status, late.code, late.observation) == ("refused", "already_finished", {"refused": "already decided"})
    assert RAN == [1] and turn.used["tool_calls"] == 1


def test_an_exhausted_tool_budget_refuses_the_call_and_the_loop_goes_on():
    turn = budget.TurnBudget(budget.BudgetLimits(tool_calls=1))
    loop = loop_of(Model(calls(("look_up", {"number": 1}), ("look_up", {"number": 2})), AIMessage("done")))
    with budget.opened(turn):
        results = drain(loop)
    assert [(r.status, r.code) for r in results] == [("ok", ""), ("refused", "tool_budget")] and RAN == [1]
    assert loop.outcome == "no_decision"


# --- Replies that cannot be used ----------------------------------------------------------------------------------------
GOOD = {"name": "look_up", "args": {"number": 1}, "id": "c0"}


def raw(*wanted, **fields):
    """A reply as a provider's adapter might build it: without AIMessage's own checks."""
    return AIMessage.model_construct(content="", tool_calls=list(wanted), invalid_tool_calls=fields.get("invalid", []))


@pytest.mark.parametrize("reply", [
    None, "text", {"tool_calls": [GOOD]}, HumanMessage("not a model's reply"),
    AIMessage("", tool_calls=[GOOD, GOOD | {"id": None}]),  # LangChain itself allows this one
    AIMessage("", tool_calls=[GOOD], invalid_tool_calls=[{"name": "look_up", "args": "{", "id": "c1", "error": "x"}]),
    raw(GOOD, {"name": "look_up", "args": {}}), raw(GOOD, GOOD | {"id": ""}), raw(GOOD, GOOD | {"id": " "}),
    raw(GOOD, GOOD | {"id": 7}), raw(GOOD, dict(GOOD)),  # the same id twice
    raw(GOOD, GOOD | {"id": "c1", "name": None}), raw(GOOD, {"args": {}, "id": "c1"}),
    raw(GOOD, GOOD | {"id": "c1", "args": "number=1"}), raw(GOOD, None),
    AIMessage.model_construct(content="", tool_calls=None, invalid_tool_calls=[])])
def test_an_unusable_reply_is_a_provider_failure_and_none_of_its_calls_runs(reply, caplog):
    model, turn = Model(reply, AIMessage("never asked")), budget.TurnBudget()
    loop = loop_of(model)
    with budget.opened(turn):
        assert drain(loop) == []
    assert loop.outcome == "provider_error" and loop.model_calls == 0 and len(model.sent) == 1
    assert not RAN and turn.used == {"model_calls": 1}  # the model was asked; no tool was charged
    assert "test model failed: MalformedReply" in caplog.text


def test_a_call_without_arguments_is_usable():
    loop = loop_of(Model(raw({"name": "picky", "args": None, "id": "c0"}, {"name": "picky", "id": "c1"})))
    assert [loop.run_tool(call).code for call in loop.next_calls()] == ["not_in_list"] * 2


@pytest.mark.parametrize("args", [False, 0, 0.0, "", [], (), True, 1, "number=1", [1]], ids=repr)
@pytest.mark.parametrize("batch", [
    lambda bad: (bad,), lambda bad: (bad, GOOD), lambda bad: (GOOD, bad), lambda bad: (GOOD, bad, GOOD | {"id": "c2"})],
    ids=["alone", "first", "last", "between"])
def test_arguments_of_another_type_stop_the_whole_batch_also_when_empty(batch, args):
    """Only missing arguments (or None) mean "no arguments": an empty value of another type is a malformed call."""
    model, turn = Model(raw(*batch({"name": "look_up", "args": args, "id": "c1"}))), budget.TurnBudget()
    loop = loop_of(model)
    with budget.opened(turn):
        assert drain(loop) == []
    assert loop.outcome == "provider_error" and not RAN and turn.used == {"model_calls": 1}
