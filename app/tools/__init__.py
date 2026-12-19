"""Tools of the agents: typed registry (registry.py), built-in tools (builtin.py), per-customer settings
(settings.py), the tool-calling search agent (search_agent.py). Plugins: app/plugins."""

from __future__ import annotations

from app.tools.builtin import register_builtin
from app.tools.registry import ToolRegistry


def build_registry(plugins: str | None = None) -> ToolRegistry:
    from app import plugins as plugin_loader

    registry = register_builtin(ToolRegistry())
    plugin_loader.load(registry, plugin_loader.DEFAULT_PLUGINS if plugins is None else plugins)
    return registry
