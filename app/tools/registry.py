"""Typed tool registry: one place that knows every tool, who may use it, when, and what it costs.

A `ToolSpec` has a stable name, a description for the model, typed input (pydantic) and output description, the
phases it is allowed in, its dependencies, a cost class, whether the customer may switch it off, and whether it is
available in this deployment (e.g. no Numista key, image recognition not enabled). Built-in tools are registered in
app/tools/builtin.py; trusted plugins (app/plugins) register the same way, without touching graph routing.

Permissions are decided by the SERVER: the run context (owner, chat, list revision, enabled tools, budget) comes from
the authenticated request, never from the model's arguments. The list of tools bound to the model is filtered, and
every execution checks the permission again (`ToolRegistry.call`), so a tool the model was not offered, or that was
switched off meanwhile, cannot run. A tool whose dependency is off is off too.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from app.services import budget

log = logging.getLogger(__name__)

Cost = Literal["local", "llm", "external", "catalog"]  # catalog: Numista requests (metered)


class ToolRefused(RuntimeError):
    """Not allowed in this run (switched off, wrong phase, unavailable, dependency off, budget)."""

    def __init__(self, name: str, reason: str) -> None:
        super().__init__(f"{name}: {reason}")
        self.name, self.reason = name, reason


@dataclass
class ToolContext:
    """Server-supplied context of one run. The model never sets any of it."""

    user_id: str
    chat_id: str
    phase: str
    enabled: frozenset[str]  # tool names this customer has on (after dependencies)
    revision: int = 0
    services: dict[str, Any] = field(default_factory=dict)  # adapters: catalog, memory, retriever, pictures, ...
    sink: dict[str, Any] = field(default_factory=dict)  # what tools produced for the graph (never sent to the model)
    calls: list[dict] = field(default_factory=list)  # our own log: tool, outcome, ms (no catalog data)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: type[BaseModel]
    run: Callable[[ToolContext, BaseModel], Any]
    returns: str  # what the result holds (documentation and the help page)
    title: str = ""  # for the Search settings page
    group: str = "General"
    cost: Cost = "local"
    phases: tuple[str, ...] = ()  # empty: any phase
    requires: tuple[str, ...] = ()  # other tools that must be on
    user_configurable: bool = True
    default_enabled: bool = True
    available: Callable[[dict], bool] = lambda deployment: True  # deployment settings -> available here?
    for_model: bool = True  # offered to the model (False: used by program logic only)
    plugin: str | None = None  # the plugin module that registered it

    def label(self) -> str:
        return self.title or self.name.replace("_", " ").capitalize()


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._specs:
            raise ValueError(f"tool {spec.name} is registered twice")
        unknown = [r for r in spec.requires if r not in self._specs]
        if unknown:
            raise ValueError(f"tool {spec.name} requires unknown tools {unknown} (register them first)")
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

    def configurable(self, deployment: dict) -> list[ToolSpec]:
        return [s for s in self._specs.values() if s.user_configurable and s.available(deployment)]

    def enabled(self, choices: dict[str, bool], deployment: dict) -> frozenset[str]:
        """The tools on for a customer: available, chosen (or default; safety tools always on), dependencies on."""
        on = set()
        for spec in self._specs.values():  # registration order: dependencies come first
            if not spec.available(deployment):
                continue
            wanted = choices.get(spec.name, spec.default_enabled) if spec.user_configurable else True
            if wanted and all(r in on for r in spec.requires):
                on.add(spec.name)
        return frozenset(on)

    def dependents(self, name: str) -> list[str]:
        out, frontier = [], [name]
        while frontier:
            current = frontier.pop()
            for spec in self._specs.values():
                if current in spec.requires and spec.name not in out:
                    out.append(spec.name)
                    frontier.append(spec.name)
        return out

    def for_model(self, context: ToolContext, names: Iterable[str] | None = None) -> list[ToolSpec]:
        """What the model may be offered now: enabled, for this phase, chosen for this step."""
        wanted = set(names) if names is not None else None
        return [s for s in self._specs.values()
                if s.for_model and s.name in context.enabled and (not s.phases or context.phase in s.phases)
                and (wanted is None or s.name in wanted)]

    def check(self, name: str, context: ToolContext) -> ToolSpec:
        spec = self._specs.get(name)
        if spec is None:
            raise ToolRefused(name, "unknown tool")
        if name not in context.enabled:
            raise ToolRefused(name, "switched off or not available")
        if spec.phases and context.phase not in spec.phases:
            raise ToolRefused(name, f"not allowed in phase {context.phase}")
        return spec

    def call(self, name: str, arguments: dict, context: ToolContext) -> Any:
        """Execute with the permission checked again, typed arguments, the turn's tool budget and our own log."""
        spec = self.check(name, context)
        turn = budget.current()
        if turn is not None:
            try:
                turn.charge("tool_calls")
            except budget.BudgetExhausted as error:
                raise ToolRefused(name, "tool budget of this message used up") from error
        try:
            args = spec.args.model_validate(arguments or {})
        except ValidationError as error:
            raise ToolRefused(name, f"invalid arguments: {error.error_count()} problem(s)") from error
        started = time.monotonic()
        outcome = "ok"
        try:
            return spec.run(context, args)
        except ToolRefused:
            outcome = "refused"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            context.calls.append({"tool": name, "outcome": outcome,
                                  "ms": round((time.monotonic() - started) * 1000)})

    def as_langchain(self, context: ToolContext, names: Iterable[str] | None = None) -> list:
        """LangChain tools bound to this run's context (for `bind_tools` / `create_agent`). Each call goes through
        `call`, so permissions are checked again at execution."""
        from langchain_core.tools import StructuredTool

        tools = []
        for spec in self.for_model(context, names):
            def invoke(_spec=spec, **kwargs):
                return self.call(_spec.name, kwargs, context)

            tools.append(StructuredTool.from_function(func=invoke, name=spec.name, description=spec.description,
                                                      args_schema=spec.args))
        return tools



