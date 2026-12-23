"""Middleware of the question-answering agent (LangChain `create_agent`).

Hook order for one agent step:  before_model -> wrap_model_call(model) -> after_model -> wrap_tool_call(tool) per call.
LangChain has no separate before_tool / after_tool hooks: `wrap_tool_call` is both, around `handler(request)`.

The agent's model is an external LLM provider, so it gets only our own data: the list numbers, whether an item has
a catalog record, and our LLM identifications. Never catalog (Numista) data, not even the N# or a record link (D27).
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
    hook_config,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolCall, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from app.agent import prompts, replies
from app.tools.builtin import SHOP_TOOLS
from app.tools.registry import ToolRefused, failed_tool, known_tool, listed_numbers

log = logging.getLogger(__name__)

MAX_MESSAGES_TO_MODEL = 20  # older messages are not sent to the model (the facts come with every call, `QAContext.data`)
EMPTY_ANSWER_FALLBACK = "Sorry, I couldn't put together an answer. Could you ask it in a different way?"


def tool_error(code: str, description: str) -> str:
    """What the model gets for a failed or refused tool call: a reason code and our own fixed words, never the
    exception's text (it may carry provider responses, URLs, paths, keys or customer data). No retry: the same call
    fails the same way within one answer; the model can use another tool or answer without this one."""
    return json.dumps({"error": code, "description": description, "retry": False})


def goal_instructions(offered: list[str]) -> str:
    """The history and shopping part of the instructions, for the tools this answer is offered (deployment, provider
    keys, a list or not): a tool that is not offered is never named."""
    shops = [name for name in offered if name in SHOP_TOOLS]
    parts = [prompts.QA_HISTORY] if "write_history" in offered else []
    parts.append(prompts.QA_SHOPPING.format(
        tools=" or ".join(shops) + (" (your choice)" if len(shops) > 1 else ""),
        again="the other provider or another search option" if len(shops) > 1 else "another search option")
        if shops else prompts.QA_NO_SHOPPING)
    return "\n".join(parts)


@dataclass(frozen=True)
class QAContext:
    """Run context of the question-answering agent: which items this chat is about (by list number)."""

    kind: str
    numbers: tuple[int, ...]  # the only items the tools may look up
    selected_numbers: tuple[int, ...] = ()
    facts: dict[int, dict[str, Any]] = field(default_factory=dict)  # number -> catalog record yes/no, our identification
    focus_numbers: tuple[int, ...] = ()  # the item(s) the current question is about (empty: not narrowed down)
    question: str | None = None  # the question, when it was asked earlier ("which one do you mean?")
    general: bool = False  # a general numismatic question before any list: answered without items
    # From the server (never from the model): who asks, in which chat and phase, with which tools switched on.
    user_id: str = ""
    chat_id: str = ""
    phase: str = "results"
    enabled_tools: frozenset[str] | None = None
    # The goals tools' job (app/agent/goal_agent.GoalJob: history and shop offers) and the customer's goals and
    # profile country for the instructions. Server data, never from the model.
    goals: Any = None
    goal_note: str = ""

    def data(self) -> str:
        """What the model is told about this chat, as JSON for a user message: the titles and the kept question hold
        words of the customer or of a model, so they are never part of the system prompt."""
        return json.dumps({"items_by_number": self.index(), "customer_chose": self.selected_numbers,
                           "question_is_about": self.focus_numbers, "question_asked_earlier": self.question},
                          ensure_ascii=False)

    def index(self) -> dict[int, dict[str, Any]]:
        """The short item index: number, catalog record yes/no, how sure it is (an answer without a tool call must keep
        that too) and our title. Details: tools, on demand."""
        return {n: {"catalog_record": bool(f.get("catalog_record")), "certainty": f.get("certainty"),
                    "our_title": (f.get("our_identification") or {}).get("title")}
                for n, f in self.facts.items()}


class BanknoteQAMiddleware(AgentMiddleware[AgentState, QAContext]):
    def __init__(self, registry=None, tool_context=None) -> None:
        """registry and tool_context (app/tools/registry.py): every tool call of this run goes through
        `registry.call`, which checks the permission again, charges the turn's tool budget once and logs it."""
        super().__init__()
        self._registry, self._tool_context = registry, tool_context

    # --- before_model: guard before every model call.
    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime: Runtime[QAContext]) -> dict[str, Any] | None:
        if not runtime.context.numbers and not runtime.context.general:
            # Nothing found yet and no general question: nothing to answer about. End without calling the model.
            return {"messages": [AIMessage(replies.NO_RESULTS.format(kind=runtime.context.kind))], "jump_to": "end"}
        return None

    # --- wrap_model_call: what the model sees (our instructions; this chat's facts as data; the trimmed history).
    def wrap_model_call(
        self, request: ModelRequest[QAContext], handler: Callable[[ModelRequest[QAContext]], ModelResponse]
    ) -> ModelResponse:
        context: QAContext = request.runtime.context
        offered = [getattr(t, "name", "") for t in request.tools]
        system = prompts.QA_SYSTEM.format(kind=context.kind, goals=goal_instructions(offered))
        if context.goal_note:  # our own words: the ticked goals and the country's name from our list
            system += "\n" + context.goal_note
        started = time.monotonic()
        response = handler(request.override(system_message=SystemMessage(system), messages=[
            HumanMessage(context.data()), *request.messages[-MAX_MESSAGES_TO_MODEL:]]))
        log.info("qa model call took %.2fs", time.monotonic() - started)
        return response

    # --- after_model: check the model's answer before it reaches the customer.
    def after_model(self, state: AgentState, runtime: Runtime[QAContext]) -> dict[str, Any] | None:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and not last.tool_calls and not str(last.content).strip():
            # Same id: replaces the empty message instead of adding one.
            return {"messages": [AIMessage(id=last.id, content=EMPTY_ANSWER_FALLBACK)]}
        return None

    # --- wrap_tool_call: "before tool" (check the arguments) and "after tool" (errors, timing) around handler().
    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage | Command]
    ) -> ToolMessage | Command:
        call = request.tool_call
        context = cast(QAContext, request.runtime.context)  # LangChain's type does not carry the agent's schema
        # For the logs: a name the model made up is never written there.
        name = known_tool(call["name"], self._registry.names() if self._registry is not None
                          else {getattr(request.tool, "name", None)})
        # Whole numbers only (malformed ones fail the tool's own schema): any outside this chat's list is refused.
        outside = [n for n in listed_numbers(call.get("args")) if n not in context.numbers]
        if outside:
            number = outside[0]
            return ToolMessage(
                content=f"Item {number} is not part of this chat. Allowed: {', '.join(map(str, context.numbers))}.",
                tool_call_id=call["id"], name=call["name"], status="error",
            )
        started = time.monotonic()
        try:
            if self._registry is None:
                result = handler(request)
            else:  # LangChain's tool node runs the tool (`handler`); the registry checks and counts the call
                result = self._registry.call(call["name"], call["args"], self._tool_context,
                                             execute=lambda: handler(request))
        except ToolRefused as error:  # our own reason and code (switched off, budget, phase, arguments)
            log.info("tool %s refused: %s", name, error.code)
            return ToolMessage(content=tool_error(error.code, error.reason), tool_call_id=call["id"],
                               name=call["name"], status="error")
        except Exception as error:  # the model gets a reason code and can answer without the tool
            log.warning("tool %s failed: %s", name, type(error).__name__, exc_info=True)
            return self._failed(call)
        log.info("tool %s took %.2fs", name, time.monotonic() - started)
        if isinstance(result, ToolMessage) and result.status == "error":
            # LangChain's tool node reports some errors itself, with the exception's text and the arguments.
            return self._failed(call)
        return result

    @staticmethod
    def _failed(call: ToolCall) -> ToolMessage:
        return ToolMessage(content=json.dumps(failed_tool()), tool_call_id=call["id"], name=call["name"],
                           status="error")
