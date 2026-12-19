"""Trusted tool plugins: modules of this package with `register(registry)`, enabled by DEFAULT_PLUGINS.

Only module names under `app.plugins` are accepted (no paths, no other packages, nothing uploaded at run time).
"""

from __future__ import annotations

import importlib
import re

from app.tools.registry import ToolRegistry

DEFAULT_PLUGINS = "calendar_years"


def load(registry: ToolRegistry, names: str | None = DEFAULT_PLUGINS) -> list[str]:
    loaded = []
    for name in (n.strip() for n in (names or "").split(",")):
        if not name:
            continue
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", name):
            raise ValueError(f"plugin name {name!r}: only module names of app/plugins are allowed")
        module = importlib.import_module(f"app.plugins.{name}")
        module.register(registry)
        loaded.append(name)
    return loaded
