"""Per-turn budgets: how much one customer action may spend (catalog requests, model and tool calls, pictures, time).

One `TurnBudget` is opened by the chat service for every graph run and for every explicit card action ("More
details", "Show printing figures"). It is reached through a context variable, so every layer (tools, the catalog
adapter, the picture search) charges the same budget without passing it around. Outside an open budget, real
catalog traffic is refused (`NoActiveBudget`): there is no unmetered path to Numista.

Everything here is counts and names of our own: no customer text and no catalog content.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

# Numista endpoint families: what one HTTP attempt is charged to.
SEARCH, METADATA, DETAILS, FIGURES = "search", "metadata", "details", "figures"


class BudgetExhausted(RuntimeError):
    """This turn may not spend more of the named resource."""

    def __init__(self, resource: str):
        super().__init__(f"turn budget exhausted: {resource}")
        self.resource = resource


class NoActiveBudget(RuntimeError):
    """Real catalog traffic outside a metered turn (a programming error: fails closed)."""


@dataclass(frozen=True)
class BudgetLimits:
    """Per action. Defaults: one automatic catalog search per customer turn, shared by every tool, plan and
    fallback; at most two cold metadata lists; the details of ONE confidently matched item may be preloaded; other
    details and figures only through their own explicit actions."""

    catalog_search: int = 1
    catalog_metadata: int = 2
    catalog_details: int = 1
    catalog_figures: int = 0
    model_calls: int = 8
    tool_calls: int = 12
    picture_queries: int = 6  # Wikimedia Commons API searches and file-name prefix lookups
    image_downloads: int = 16  # picture bytes fetched for the picture check (Commons and catalog image hosts)
    # Searches of the museum source (Smithsonian), at most 2 (app/services/enrichment.py).
    open_source_queries: int = 2
    photo_reads: int = 2  # vision calls: one per customer photo (app/agent/vision.py)
    seconds: float = 90.0

    def for_details(self) -> BudgetLimits:
        return BudgetLimits(catalog_search=0, catalog_metadata=0, catalog_details=1, catalog_figures=0,
                            model_calls=0, tool_calls=0, picture_queries=0, image_downloads=0,
                            open_source_queries=0, photo_reads=0, seconds=30.0)

    def for_figures(self) -> BudgetLimits:
        return BudgetLimits(catalog_search=0, catalog_metadata=0, catalog_details=0, catalog_figures=1,
                            model_calls=0, tool_calls=0, picture_queries=0, image_downloads=0,
                            open_source_queries=0, photo_reads=0, seconds=30.0)


_FAMILY_RESOURCE = {SEARCH: "catalog_search", METADATA: "catalog_metadata", DETAILS: "catalog_details",
                    FIGURES: "catalog_figures"}


@dataclass
class TurnBudget:
    limits: BudgetLimits = field(default_factory=BudgetLimits)
    clock: Callable[[], float] = time.monotonic
    used: dict[str, int] = field(default_factory=dict)
    started: float = 0.0
    # Responses of identical catalog requests within this turn (transient, never stored): a repeated tool call or
    # plan costs nothing. Key: (path, sorted params).
    responses: dict[tuple, object] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)  # our own accounting log: family, outcome, ms
    user_id: str | None = None  # whose turn: the per-customer daily limit
    # One-time additions to a limit, made by program logic for a stated reason (`grant`): e.g. the follow-up search
    # the review step may run after an empty or near-miss first search. Never asked by a model directly.
    granted: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        self.started = self.clock()
        self._lock = threading.Lock()

    def limit(self, resource: str) -> int:
        return getattr(self.limits, resource) + self.granted.get(resource, 0)

    def remaining(self, resource: str) -> int:
        return self.limit(resource) - self.used.get(resource, 0)

    def grant(self, resource: str, amount: int, reason: str) -> None:
        """Raise this turn's limit of one resource once per reason (recorded in the accounting log)."""
        with self._lock:
            if any(e.get("granted") == reason for e in self.events):
                return
            self.granted[resource] = self.granted.get(resource, 0) + amount
            self.events.append({"granted": reason, "resource": resource, "amount": amount})

    def charge(self, resource: str, amount: int = 1) -> None:
        """Reserve before spending. Raises BudgetExhausted (nothing is charged then)."""
        with self._lock:
            if resource != "seconds" and self.used.get(resource, 0) + amount > self.limit(resource):
                raise BudgetExhausted(resource)
            if self.elapsed() > self.limits.seconds:
                raise BudgetExhausted("seconds")
            self.used[resource] = self.used.get(resource, 0) + amount

    def charge_family(self, family: str) -> None:
        self.charge(_FAMILY_RESOURCE[family])

    def elapsed(self) -> float:
        return self.clock() - self.started

    def note(self, **event) -> None:
        with self._lock:
            self.events.append(event)

    def summary(self) -> dict:
        return {"used": dict(self.used), "seconds": round(self.elapsed(), 2), "events": list(self.events)}


_current: contextvars.ContextVar[TurnBudget | None] = contextvars.ContextVar("banknoteai_turn_budget", default=None)


def current() -> TurnBudget | None:
    return _current.get()


def require() -> TurnBudget:
    budget = _current.get()
    if budget is None:
        raise NoActiveBudget("catalog traffic outside a metered turn")
    return budget


@contextlib.contextmanager
def opened(budget: TurnBudget) -> Iterator[TurnBudget]:
    token = _current.set(budget)
    try:
        yield budget
    finally:
        _current.reset(token)
