"""Model choice: an allowlist of OpenRouter models, role defaults, and the customer's choice per run.

LLM_MODEL_CHOICES (config) lists the allowed models: "id|Label|capabilities" separated by ";", capabilities
"tools", "structured" and/or "vision". The default model (LLM_MODEL) is always allowed and is every role's
default. A customer may pick one allowed model for all roles; a role whose needs the chosen model does not meet
(the search step needs tool calling) falls back to the role default. Budgets, the data policy and tool permissions
do not depend on the model. Provider and prompt settings stay developer-only (config), never in the customer's settings.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

# "vision" (photos): only a chosen model listed with the "vision" capability; otherwise the default model.
ROLE_NEEDS = {"analysis": {"structured"}, "identification": {"structured"}, "search": {"tools"},
              "qa": {"tools"}, "overview": {"structured"}, "clarification": set(), "vision": {"structured", "vision"},
              "history": {"structured"}, "offers": {"structured"}}

_selected: contextvars.ContextVar[str | None] = contextvars.ContextVar("banknoteai_model", default=None)


@dataclass(frozen=True)
class ModelChoice:
    id: str
    label: str
    capabilities: frozenset[str] = frozenset({"tools", "structured"})


def parse_choices(text: str | None, default: str) -> list[ModelChoice]:
    choices: dict[str, ModelChoice] = {default: ModelChoice(default, default)}
    for part in (text or "").split(";"):
        model_id, _, rest = part.strip().partition("|")
        if not model_id:
            continue
        label, _, caps = rest.partition("|")
        capabilities = frozenset(c.strip() for c in caps.split(",") if c.strip()) or frozenset({"tools", "structured"})
        choices[model_id.strip()] = ModelChoice(model_id.strip(), label.strip() or model_id.strip(), capabilities)
    return list(choices.values())


@contextlib.contextmanager
def selected(model_id: str | None) -> Iterator[None]:
    token = _selected.set(model_id)
    try:
        yield
    finally:
        _selected.reset(token)


@dataclass
class ModelPool:
    """Creates chat models on first use (one per allowed id) and resolves the model for a role in this run."""

    factory: Callable[[str], object]  # model id -> chat model (create_chat_model)
    choices: list[ModelChoice]
    default: str
    role_defaults: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._models: dict[str, object] = {}
        self._lock = threading.Lock()

    def allowed(self, model_id: str | None) -> bool:
        return any(c.id == model_id for c in self.choices)

    def choice(self, model_id: str) -> ModelChoice | None:
        return next((c for c in self.choices if c.id == model_id), None)

    def model_id_for(self, role: str) -> str:
        role_default = self.role_defaults.get(role) or self.default
        chosen = _selected.get()
        choice = self.choice(chosen) if chosen else None
        if choice is not None and ROLE_NEEDS.get(role, set()) <= choice.capabilities:
            return choice.id
        return role_default if self.allowed(role_default) else self.default

    def for_role(self, role: str):
        model_id = self.model_id_for(role)
        with self._lock:
            if model_id not in self._models:
                self._models[model_id] = self.factory(model_id)
            return self._models[model_id]

    # The tool-calling search step uses the pool like a chat model (deps.search_model).
    def bind_tools(self, tools, **kwargs):
        return self.for_role("search").bind_tools(tools, **kwargs)


class Preferences:
    """The customer's settings: model choice, "Save my photos", timezone (our own data). PostgreSQL: user_preferences."""

    def __init__(self, pool=None) -> None:
        self._pool = pool
        self._memory: dict[tuple[str, str], str] = {}
        self._lock = threading.Lock()

    def get(self, user_id: str, key: str) -> str | None:
        if self._pool is None:
            with self._lock:
                return self._memory.get((user_id, key))
        with self._pool.connection() as conn:
            row = conn.execute("SELECT value FROM user_preferences WHERE user_id = %s AND key = %s",
                               (user_id, key)).fetchone()
        return row["value"] if row else None

    def forget(self, user_id: str) -> None:
        if self._pool is None:
            with self._lock:
                for key in [k for k in self._memory if k[0] == user_id]:
                    del self._memory[key]
            return
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM user_preferences WHERE user_id = %s", (user_id,))

    def set(self, user_id: str, key: str, value: str) -> None:
        if self._pool is None:
            with self._lock:
                self._memory[(user_id, key)] = value
            return
        with self._pool.connection() as conn:
            conn.execute("INSERT INTO user_preferences (user_id, key, value) VALUES (%s, %s, %s) "
                         "ON CONFLICT (user_id, key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()",
                         (user_id, key, value))
