"""The tool registry: which LangChain tools exist, who may use them, when, and what they cost.

The tools themselves are ordinary LangChain `@tool` functions (app/tools/builtin.py, app/plugins). A `ToolSpec` adds
only what the SERVER decides about a tool: the phases it is allowed in, the tools it needs, its cost class, whether a
deployment offers it (no Numista key, no image recognition) and whether it may be switched off. A spec without a
tool is a capability flag (`analyze_photo`, `find_pictures`, `browse_currency`): program logic runs the capability,
the flag only says whether it is on.

Why a registry at all, next to plain lists of tools: permissions are decided by the server, never by the model. The
run's context (owner, chat, list revision, enabled tools, services) comes from the authenticated request; the model
is offered only the enabled tools of its step (`offered`), and every execution checks the permission again, charges
the turn's tool budget once and logs the outcome (`call`). The context reaches a tool through LangChain's injected
`config` (`ToolContext.config`), never through the model's arguments.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from app.services import budget

log = logging.getLogger(__name__)

Cost = Literal["local", "llm", "external", "catalog"]  # catalog: Numista requests (metered)


class ToolRefused(RuntimeError):
    """Not allowed in this run (switched off, wrong phase, unavailable, dependency off, budget). `reason`: words for
    the model; `code`: a fixed reason code for the developer log (never the model's arguments or customer data)."""

    def __init__(self, name: str, reason: str, code: str = "refused") -> None:
        super().__init__(f"{name}: {reason}")
        self.name, self.reason, self.code = name, reason, code


@dataclass
class ToolContext:
    """Server-supplied context of one run. The model never sets any of it."""

    user_id: str
    chat_id: str
    phase: str
    enabled: frozenset[str]  # tool names this customer has on (after dependencies)
    revision: int = 0
    services: dict[str, Any] = field(default_factory=dict)  # adapters: catalog, memory, retriever, pictures, ...
    calls: list[dict] = field(default_factory=list)  # our own log: tool, outcome, ms (no catalog data)

    def config(self) -> RunnableConfig:
        """How a tool gets this context: LangChain injects the run's config into a tool's `config` parameter, which
        is not part of the arguments the model sees or sets."""
        return {"configurable": {"tool_context": self}}


def tool_context(config: RunnableConfig) -> ToolContext:
    """The run's context inside a tool (from its injected `config`)."""
    context = (config or {}).get("configurable", {}).get("tool_context")
    if context is None:
        raise ToolRefused("tool", "called outside an agent run")
    return context


def listed_numbers(arguments: object, limit: int = 12) -> list[int]:
    """The result list numbers a tool call names (`number`, `numbers`, `ranking[].number`), for the chat-scope check
    and the logs: whole numbers only, also when written as digits; anything malformed is left out, never echoed."""
    if not isinstance(arguments, dict):
        return []
    values: list = []
    for key in ("number", "numbers"):
        value = arguments.get(key)
        values += value if isinstance(value, list) else [value]
    ranking = arguments.get("ranking")
    if isinstance(ranking, list):
        values += [entry.get("number") for entry in ranking if isinstance(entry, dict)]
    numbers = [int(v) if isinstance(v, str) else v for v in values
               if (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, str) and re.fullmatch(r"[0-9]{1,9}", v))]
    return numbers[:limit]


def known_tool(name: object, names) -> str:
    """A tool name for the logs: one of `names` (the registry's), or a neutral placeholder (never the model's own
    text)."""
    return name if isinstance(name, str) and name in names else "unknown_tool"


def failed_tool() -> dict:
    """What a model is told about a tool that failed: our own words, never the exception (its text may carry provider
    answers, addresses, keys or customer data). The type goes to our log."""
    return {"error": "tool_failed", "description": TOOL_FAILED, "retry": False}


TOOL_FAILED = "The tool failed. Go on with what you already have; the same call would fail again."


@dataclass(frozen=True)
class ToolSpec:
    """A registered tool: the LangChain tool itself (None: a capability flag) and what the server decides about it."""

    tool: BaseTool | None
    name: str = ""  # from the tool; required for a capability flag
    title: str = ""  # a readable name, for developers
    group: str = "General"
    cost: Cost = "local"
    phases: tuple[str, ...] = ()  # empty: any phase
    requires: tuple[str, ...] = ()  # other tools that must be on
    user_configurable: bool = True
    default_enabled: bool = True
    available: Callable[[dict], bool] = lambda deployment: True  # deployment settings -> available here?
    plugin: str | None = None  # the plugin module that registered it

    def __post_init__(self) -> None:
        if self.tool is not None:
            object.__setattr__(self, "name", self.tool.name)
        if not self.name:
            raise ValueError("a capability flag needs a name")

    @property
    def for_model(self) -> bool:
        """Offered to models: a tool. A capability flag is run by program logic only."""
        return self.tool is not None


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

    def names(self) -> frozenset[str]:
        return frozenset(self._specs)

    def specs(self) -> list[ToolSpec]:
        return list(self._specs.values())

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

    def offered(self, context: ToolContext, names: Iterable[str] | None = None) -> list[BaseTool]:
        """The tools a model may be offered now: enabled, for this phase, chosen for this step (the decorated tools
        themselves, for `bind_tools` / `create_agent`)."""
        wanted = set(names) if names is not None else None
        return [s.tool for s in self._specs.values()
                if s.tool is not None and s.name in context.enabled and (not s.phases or context.phase in s.phases)
                and (wanted is None or s.name in wanted)]

    def check(self, name: str, context: ToolContext) -> BaseTool:
        spec = self._specs.get(name)
        if spec is None or spec.tool is None:
            raise ToolRefused(name, "unknown tool", "unknown_tool")
        if name not in context.enabled:
            raise ToolRefused(name, "switched off or not available", "switched_off")
        if spec.phases and context.phase not in spec.phases:
            raise ToolRefused(name, f"not allowed in phase {context.phase}", "wrong_phase")
        return spec.tool

    def call(self, name: str, arguments: dict, context: ToolContext,
             execute: Callable[[], Any] | None = None) -> Any:
        """Run one tool call: the permission checked again, the turn's tool budget charged once, the arguments checked
        against the tool's schema, then the tool's own `.invoke` (LangChain injects the context), and our own log.
        `execute`: when LangChain runs the tool itself (the QA agent's tool node), the call it makes. The arguments
        are checked here in that case too: LangChain would answer the model with the raw validation error."""
        tool = self.check(name, context)
        turn = budget.current()
        if turn is not None:
            try:
                turn.charge("tool_calls")
            except budget.BudgetExhausted as error:
                raise ToolRefused(name, "tool budget of this message used up", "tool_budget") from error
        try:  # the tool's own schema: the same check LangChain makes in `.invoke`, reported as ours
            if isinstance(tool.args_schema, type) and issubclass(tool.args_schema, BaseModel):
                tool.args_schema.model_validate(arguments or {})
        except ValidationError as error:
            context.calls.append({"tool": name, "outcome": "refused", "ms": 0})
            raise ToolRefused(name, f"invalid arguments: {error.error_count()} problem(s)",
                              "invalid_arguments") from error
        started = time.monotonic()
        outcome = "ok"
        try:
            if execute is not None:
                return execute()
            return tool.invoke(arguments or {}, config=context.config())
        except ToolRefused:
            outcome = "refused"
            raise
        except Exception:
            outcome = "error"
            raise
        finally:
            context.calls.append({"tool": name, "outcome": outcome,
                                  "ms": round((time.monotonic() - started) * 1000)})
