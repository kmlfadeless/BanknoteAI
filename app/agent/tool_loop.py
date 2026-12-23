"""The tool-calling loop the search, review, ranking and goals agents share: model -> tool calls -> observations ->
model ..., until the agent's job is decided or a limit is reached.

    loop = ToolLoop("search", model, tools, registry, context, system, brief, max_rounds=4)
    while calls := loop.next_calls():
        for call in calls:
            result = loop.run_tool(call, refused=...)  # refused: why nothing may run any more, if so
            ...  # the agent's own record of the step
        if <the job is decided>:
            loop.outcome = "searched"
            break

The loop owns what must be the same everywhere: one model call charged to the turn's budget per round, only the tools
offered, every call through the registry (permission, tool budget, arguments), and what a model hears of a refusal or a
failure (our words, never the exception). The agent owns its tools, its brief, its log and when it is done.

Tracing is the caller's: the ranking agent runs its whole loop with tracing off. (The question agent is LangChain's
create_agent with middleware: app/agent/qa_agent.py.)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolCall, ToolMessage
from langchain_core.tools import BaseTool

from app.services import budget
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry, failed_tool, known_tool

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolResult:
    """One tool call of the model, for the agent's log of its steps."""

    name: str  # safe to log: a name the model made up is "unknown_tool"
    args: dict  # as the model wrote them
    status: str  # ok | refused | error
    observation: Any  # what the model is told
    code: str = ""  # the reason code of a refusal


class MalformedReply(ValueError):
    """The model's reply cannot be used: missing, or with a tool call that could not be run or answered."""


def _checked(reply: object) -> AIMessage:
    """The reply, if every tool call in it can be run and answered. The whole batch counts: a call without a usable id
    has no observation to go with it, and the provider would refuse the next request, after the other tools ran."""
    if not isinstance(reply, AIMessage) or not isinstance(reply.tool_calls, list):
        raise MalformedReply
    if reply.invalid_tool_calls:  # LangChain could not read their arguments
        raise MalformedReply
    seen = set()
    for call in reply.tool_calls:
        if not isinstance(call, dict):
            raise MalformedReply
        if call.get("args") is not None and not isinstance(call["args"], dict):  # none at all means no arguments
            raise MalformedReply
        if not all(isinstance(value, str) and value.strip() for value in (call.get("name"), call.get("id"))):
            raise MalformedReply
        if call["id"] in seen:
            raise MalformedReply
        seen.add(call["id"])
    return reply


class ToolLoop:
    """One run of an agent. `outcome` says why it ended: budget_exhausted, provider_error (also a reply that cannot be
    used), no_decision (an answer
    without a tool call) or round_limit, set here; a decision of the job, set by the agent."""

    def __init__(self, step: str, model, tools: list[BaseTool], registry: ToolRegistry, context: ToolContext,
                 system: str, brief: str, max_rounds: int, tracebacks: bool = False) -> None:
        """step: the agent's name, in the log and in refusals. tracebacks: log them for failed tools (never for the
        ranking: an exception's text may hold catalog data)."""
        self.outcome = ""
        self.model_calls = 0  # usable answers; a failed call is in the turn's budget only
        self._step, self._registry, self._context, self._tracebacks = step, registry, context, tracebacks
        self._names = {tool.name for tool in tools}
        self._bound = model.bind_tools(tools)
        self._messages: list = [SystemMessage(system), HumanMessage(brief)]
        self._rounds_left = max_rounds

    def next_calls(self) -> list[ToolCall]:
        """Ask the model once more: its tool calls, all checked before any runs, or none when the loop has ended (see
        `outcome`)."""
        if self._rounds_left <= 0:
            self.outcome = "round_limit"
            return []
        self._rounds_left -= 1
        turn = budget.current()
        if turn is not None:
            try:
                turn.charge("model_calls")
            except budget.BudgetExhausted:
                self.outcome = "budget_exhausted"
                return []
        try:
            reply = _checked(self._bound.invoke(self._messages))
        except Exception as error:  # the provider failed or its reply is unusable: an outcome for the agent's caller, never a decision
            log.warning("%s model failed: %s", self._step, type(error).__name__)
            self.outcome = "provider_error"
            return []
        self.model_calls += 1
        self._messages.append(reply)
        if not reply.tool_calls:
            self.outcome = "no_decision"
        return reply.tool_calls

    def run_tool(self, call: ToolCall, refused: str | None = None) -> ToolResult:
        """Run one call of `next_calls` and tell it the result. refused: the agent's reason why nothing may run any more
        (its job is decided): the call is answered without running, so it uses no budget, request or allowance."""
        name, args, code = known_tool(call["name"], self._registry.names()), call.get("args") or {}, ""
        try:
            if call["name"] not in self._names:
                raise ToolRefused(name, f"not a tool of the {self._step} step", "not_offered")
            if refused:
                raise ToolRefused(name, refused, "already_finished")
            observation, status = self._registry.call(call["name"], args, self._context), "ok"
        except ToolRefused as error:
            observation, status, code = {"refused": error.reason}, "refused", error.code
        except Exception as error:  # a tool failure is an observation, not a crash
            log.warning("%s tool %s failed: %s", self._step, name, type(error).__name__, exc_info=self._tracebacks)
            observation, status = failed_tool(), "error"
        self._messages.append(ToolMessage(json.dumps(observation, ensure_ascii=False, default=str),
                                          tool_call_id=call["id"], name=call["name"],
                                          status="success" if status == "ok" else "error"))
        return ToolResult(name, args, status, observation, code)
