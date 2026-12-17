"""Agent that answers questions about the item(s) found in a chat (results and selected phases)."""

from __future__ import annotations

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ToolCallLimitMiddleware
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from app.agent.middleware import BanknoteQAMiddleware, QAContext
from app.agent.tools import QA_TOOL_NAMES


def build_qa_agent(model: BaseChatModel, tools: dict[str, BaseTool]):
    """Its tools return only our own data: the model is an external provider (no Numista data allowed)."""
    return create_agent(
        model,
        tools=[tools[name] for name in QA_TOOL_NAMES],
        middleware=[
            BanknoteQAMiddleware(),
            # Cost and loop protection for one answer.
            ModelCallLimitMiddleware(run_limit=5, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=6, exit_behavior="continue"),
        ],
        context_schema=QAContext,
        name="qa_agent",
    )
