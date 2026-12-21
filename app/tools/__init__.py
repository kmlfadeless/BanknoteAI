"""The application's tools, in one place:
- builtin.py: the LangChain `@tool`s the agents may call, their registration and the tool groups of each agent
  (SEARCH_AGENT_TOOLS, RANKING_AGENT_TOOLS, REVIEW_AGENT_TOOLS, GOAL_AGENT_TOOLS, QA_TOOLS);
- graph.py: the `@tool`s the graph calls itself (country finder, Wikimedia Commons pictures);
- registry.py: which tools a run may use, the permission check on every call, the tool budget and log;
- settings.py: which tools are on, from the deployment (catalog, image recognition; without a catalog: local-only).
Plugins (app/plugins) register more `@tool`s. The agents that use the tools are in app/agent."""

from __future__ import annotations

from app.tools.builtin import register_builtin
from app.tools.registry import ToolRegistry


def build_registry(plugins: str | None = None) -> ToolRegistry:
    from app import plugins as plugin_loader

    registry = register_builtin(ToolRegistry())
    plugin_loader.load(registry, plugin_loader.DEFAULT_PLUGINS if plugins is None else plugins)
    return registry
