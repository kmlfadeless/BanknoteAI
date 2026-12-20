"""Which tools are on: the deployment's defaults, the same for every customer (no Numista key: the demo catalog;
image recognition on or off). Customers no longer switch tools; switches saved by earlier versions are not applied,
only deleted with the account (`store.forget`). The registry checks the result again on every call.
"""

from __future__ import annotations

import threading
from typing import Protocol

from app.tools.registry import ToolRegistry


class ToolSettingsStore(Protocol):
    def forget(self, user_id: str) -> None: ...


class InMemoryToolSettings:
    def __init__(self) -> None:
        self._data: dict[str, dict[str, bool]] = {}
        self._lock = threading.Lock()

    def forget(self, user_id: str) -> None:
        with self._lock:
            self._data.pop(user_id, None)


class PostgresToolSettings:
    """Table user_tool_settings (app/db.py): switches saved by earlier versions, deleted with the account."""

    def __init__(self, pool) -> None:
        self._pool = pool

    def forget(self, user_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM user_tool_settings WHERE user_id = %s", (user_id,))


class ToolSettings:
    def __init__(self, registry: ToolRegistry, store: ToolSettingsStore, deployment: dict) -> None:
        self.registry, self.store, self.deployment = registry, store, deployment

    def enabled(self, user_id: str) -> frozenset[str]:
        return self.registry.enabled({}, self.deployment)
