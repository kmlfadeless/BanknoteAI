"""Agent that answers questions about the item(s) found in a chat (results and selected phases).

The model gets a short index of the listed items (list number, catalog record yes/no, our title) and retrieves what it needs through tools:
`get_identification` (our hypothesis for one item), `compare_identifications`, the reference notes and currency
finder (app/knowledge) and plugins such as the calendar converter: the `@tool`s of `QA_TOOLS` (app/tools/builtin.py)
that are on in this deployment. LangChain's `create_agent` runs them; the middleware passes every call through the
registry (permission checked again, tool budget, log). The run's `ToolContext` reaches the tools in the agent's
config, never in the model's arguments. All tool results are our own data: the model is an external provider (no
Numista data allowed).
"""

from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig, ensure_config

from app.agent.middleware import BanknoteQAMiddleware, QAContext
from app.knowledge.retriever import search_knowledge
from app.services.models import ModelPool
from app.tools.builtin import GOAL_TOOLS, QA_TOOLS
from app.tools.registry import ToolContext, ToolRegistry


class QAAgent:
    """`.invoke({"messages": [...]}, context=QAContext)`: builds the run's tools from the server context."""

    def __init__(self, model: BaseChatModel | ModelPool, registry: ToolRegistry, knowledge=search_knowledge) -> None:
        self._model, self._registry, self._knowledge = model, registry, knowledge

    def tool_context(self, context: QAContext) -> ToolContext:
        enabled = context.enabled_tools if context.enabled_tools is not None else self._registry.enabled({}, {})
        services = {"facts": context.facts, "knowledge": self._knowledge}
        if context.goals is not None:
            services["goals"] = context.goals
        return ToolContext(user_id=context.user_id, chat_id=context.chat_id, phase=context.phase, enabled=enabled,
                           services=services)

    def invoke(self, payload: dict, context: QAContext) -> dict:
        tool_context = self.tool_context(context)
        tools = self._registry.offered(tool_context, QA_TOOLS)
        # History and shop tools only with a list (their job); a shop provider only when it is configured.
        search = getattr(context.goals, "offer_search", None)
        configured = search.configured() if search is not None else {}
        providers = {"search_tavily_offers": "tavily", "search_openrouter_offers": "openrouter"}
        tools = [t for t in tools if (t.name not in GOAL_TOOLS or context.goals is not None)
                 and (t.name not in providers or configured.get(providers[t.name]))]
        model = self._model.for_role("qa") if hasattr(self._model, "for_role") else self._model
        middleware: list[AgentMiddleware[Any, QAContext, Any]] = [
            BanknoteQAMiddleware(self._registry, tool_context),
            # Cost and loop protection for one answer. At the model limit there is no answer: an error, so that the
            # graph replies in our words (LangChain's own text would reach the customer).
            ModelCallLimitMiddleware(run_limit=5, exit_behavior="error"),
            ToolCallLimitMiddleware(run_limit=6, exit_behavior="continue"),
        ]
        agent = create_agent(
            model,
            tools=tools,
            middleware=middleware,
            context_schema=QAContext,
            name="qa_agent",
        )
        # The graph node's configurable values (thread id), plus the tools' context. The node's callbacks, tags and
        # metadata (tracing, usage, progress) are inherited from the run that calls this (LangChain's ensure_config).
        config: RunnableConfig = {"configurable": {**ensure_config().get("configurable", {}),
                                                   **tool_context.config().get("configurable", {})}}
        result = agent.invoke({"messages": payload["messages"]}, context=context, config=config)
        result["tool_calls"] = tool_context.calls  # our own log: tool, outcome, ms
        return result


def build_qa_agent(model: BaseChatModel | ModelPool, registry: ToolRegistry) -> QAAgent:
    return QAAgent(model, registry)
