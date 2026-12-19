"""Per-customer tool switches ("Search settings"): stored choices, validated against the registry.

Only tools marked user-configurable can be switched; safety tools (place and period readers, our identification
for QA, the request budgets and quota) cannot. Switching a tool off switches off the tools that need it (the
registry computes that on every run). "Local only" switches off everything that leaves this server: the Numista
catalog and Wikimedia Commons. Changes apply from the next message.
"""

from __future__ import annotations

import threading
from typing import Protocol

from app.tools.registry import ToolRegistry

LOCAL_ONLY_OFF = ("search_catalog", "find_pictures")  # external services


class SettingsRefused(ValueError):
    pass


class ToolSettingsStore(Protocol):
    def choices(self, user_id: str) -> dict[str, bool]: ...

    def save(self, user_id: str, choices: dict[str, bool]) -> None: ...


class InMemoryToolSettings:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, bool]] = {}
        self._lock = threading.Lock()

    def choices(self, user_id: str) -> dict[str, bool]:
        with self._lock:
            return dict(self._data.get(user_id, {}))

    def save(self, user_id: str, choices: dict[str, bool]) -> None:
        with self._lock:
            self._data.setdefault(user_id, {}).update(choices)

    def forget(self, user_id: str) -> None:
        with self._lock:
            self._data.pop(user_id, None)


class PostgresToolSettings:
    """Table user_tool_settings (app/db.py): our own data (the customer's switches)."""

    def __init__(self, pool) -> None:
        self._pool = pool

    def choices(self, user_id: str) -> dict[str, bool]:
        with self._pool.connection() as conn:
            rows = conn.execute("SELECT tool, enabled FROM user_tool_settings WHERE user_id = %s",
                                (user_id,)).fetchall()
        return {r["tool"]: r["enabled"] for r in rows}

    def forget(self, user_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM user_tool_settings WHERE user_id = %s", (user_id,))

    def save(self, user_id: str, choices: dict[str, bool]) -> None:
        with self._pool.connection() as conn, conn.transaction():
            for tool, enabled in choices.items():
                conn.execute("INSERT INTO user_tool_settings (user_id, tool, enabled) VALUES (%s, %s, %s) "
                             "ON CONFLICT (user_id, tool) DO UPDATE SET enabled = EXCLUDED.enabled, updated_at = now()",
                             (user_id, tool, enabled))


class ToolSettings:
    def __init__(self, registry: ToolRegistry, store: ToolSettingsStore, deployment: dict,
                 customer_switches: bool = True) -> None:
        """customer_switches False (the app): the customer's saved switches are not applied; every tool follows
        the deployment's defaults. The page no longer offers them; tests and tools may still set them."""
        self.registry, self.store, self.deployment = registry, store, deployment
        self.customer_switches = customer_switches

    def enabled(self, user_id: str) -> frozenset[str]:
        choices = self.store.choices(user_id) if self.customer_switches else {}
        return self.registry.enabled(choices, self.deployment)

    def view(self, user_id: str) -> dict:
        """For the Search settings page: every switch with its state and why it may be off."""
        choices, on = self.store.choices(user_id), self.enabled(user_id)
        tools = []
        for spec in self.registry.configurable(self.deployment):
            chosen = choices.get(spec.name, spec.default_enabled)
            blocked = [r for r in spec.requires if r not in on]
            tools.append({"name": spec.name, "title": spec.label(), "description": spec.description,
                          "group": spec.group, "cost": spec.cost, "chosen": chosen, "on": spec.name in on,
                          "needs": [self.registry.get(r).label() for r in blocked], "plugin": spec.plugin})
        fixed = [{"name": s.name, "title": s.label()} for s in self.registry.specs()
                 if not s.user_configurable and s.available(self.deployment)]
        local_only = all(name not in on for name in LOCAL_ONLY_OFF)
        return {"tools": tools, "always_on": fixed, "local_only": local_only}

    def update(self, user_id: str, changes: dict) -> dict:
        allowed = {s.name for s in self.registry.configurable(self.deployment)}
        clean: dict[str, bool] = {}
        for name, value in (changes or {}).items():
            if name == "local_only":
                if not isinstance(value, bool):
                    raise SettingsRefused("local_only must be true or false")
                clean.update({n: not value for n in LOCAL_ONLY_OFF if n in allowed})
                continue
            if name not in allowed:
                raise SettingsRefused(f"{name} cannot be switched")
            if not isinstance(value, bool):
                raise SettingsRefused(f"{name} must be true or false")
            clean[name] = value
            if value:  # switching on a tool switches on what it needs
                spec = self.registry.get(name)
                clean.update({r: True for r in spec.requires if r in allowed and r not in clean})
        self.store.save(user_id, clean)
        return self.view(user_id)
