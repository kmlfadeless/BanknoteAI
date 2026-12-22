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
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
    hook_config,
)
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from app.agent import prompts, replies
from app.tools.builtin import SHOP_TOOLS
from app.tools.registry import ToolRefused, listed_numbers

log = logging.getLogger(__name__)

MAX_MESSAGES_TO_MODEL = 20  # older messages are not sent to the model (the facts come from the system prompt)
EMPTY_ANSWER_FALLBACK = "Sorry, I couldn't put together an answer. Could you ask it in a different way?"
TOOL_FAILED = "The tool failed. Answer from the facts you already have, or say the detail is not available."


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

    def index(self) -> dict[int, dict[str, Any]]:
        """The short item index for the system prompt: number, catalog record yes/no and our title. Details: tools,
        on demand."""
        return {n: {"catalog_record": bool(f.get("catalog_record")),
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

    # --- wrap_model_call: what the model sees (system prompt with the facts of this chat, trimmed history).
    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        context: QAContext = request.runtime.context
        offered = [getattr(t, "name", "") for t in request.tools]
        system = prompts.QA_SYSTEM.format(kind=context.kind, goals=goal_instructions(offered))
        system += "\n\nItems of this chat by number (JSON):\n" + json.dumps(context.index(), ensure_ascii=False)
        if context.selected_numbers:
            system += f"\nThe customer chose: {', '.join(map(str, context.selected_numbers))}."
        if context.focus_numbers:
            system += f"\nThe current question is about: {', '.join(map(str, context.focus_numbers))}."
        if context.question:
            system += f"\nThe customer's question (asked before they said which item): {context.question}"
        if context.goal_note:
            system += "\n" + context.goal_note
        started = time.monotonic()
        response = handler(request.override(system_prompt=system, messages=request.messages[-MAX_MESSAGES_TO_MODEL:]))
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
        context: QAContext = request.runtime.context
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
            log.info("tool %s refused: %s", call["name"], error.code)
            return ToolMessage(content=tool_error(error.code, error.reason), tool_call_id=call["id"],
                               name=call["name"], status="error")
        except Exception as error:  # the model gets a reason code and can answer without the tool
            log.warning("tool %s failed: %s", call["name"], type(error).__name__, exc_info=True)
            content = json.loads(tool_error("tool_failed", TOOL_FAILED)) | {"exception": type(error).__name__}
            return ToolMessage(content=json.dumps(content), tool_call_id=call["id"], name=call["name"], status="error")
        log.info("tool %s took %.2fs", call["name"], time.monotonic() - started)
        return result
