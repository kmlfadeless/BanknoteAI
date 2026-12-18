"""Agent that answers questions about the item(s) found in a chat (results and selected phases).

The model gets a short index of the listed items (number, N#, our title) and retrieves what it needs through tools:
`get_identification` (our hypothesis for one item), `compare_identifications`, the reference notes and currency
finder (app/knowledge), the period reader and plugins such as the calendar converter. The tools offered are the
customer's enabled ones (Search settings), and every call is checked again by the registry. All tool results are
our own data: the model is an external provider (no Numista data allowed).
"""

from __future__ import annotations

import threading

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel

from app.agent.middleware import BanknoteQAMiddleware, QAContext
from app.knowledge.retriever import search_knowledge
from app.tools.builtin import QA_TOOLS
from app.tools.registry import ToolContext, ToolRegistry


class QAAgent:
    """`.invoke({"messages": [...]}, context=QAContext)`: builds the run's tools from the server context."""

    def __init__(self, model: BaseChatModel, registry: ToolRegistry, knowledge=search_knowledge) -> None:
        self._model, self._registry, self._knowledge = model, registry, knowledge
        self._lock = threading.Lock()

    def tool_context(self, context: QAContext) -> ToolContext:
        enabled = context.enabled_tools if context.enabled_tools is not None else self._registry.enabled({}, {})
        return ToolContext(user_id=context.user_id, chat_id=context.chat_id, phase=context.phase, enabled=enabled,
                           services={"facts": context.facts, "knowledge": self._knowledge})

    def invoke(self, payload: dict, context: QAContext):
        tool_context = self.tool_context(context)
        tools = self._registry.as_langchain(tool_context, QA_TOOLS)
        model = self._model.for_role("qa") if hasattr(self._model, "for_role") else self._model
        agent = create_agent(
            model,
            tools=tools,
            middleware=[
                BanknoteQAMiddleware(),
                # Cost and loop protection for one answer.
                ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),
                ToolCallLimitMiddleware(run_limit=6, exit_behavior="continue"),
            ],
            context_schema=QAContext,
            name="qa_agent",
        )
        result = agent.invoke(payload, context=context)
        result["tool_calls"] = tool_context.calls  # our own log: tool, outcome, ms
        return result


def build_qa_agent(model: BaseChatModel, registry: ToolRegistry) -> QAAgent:
    return QAAgent(model, registry)
