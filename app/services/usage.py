"""What one message cost: model calls per role (tokens, duration, cost), tools, catalog and Commons requests.

Model usage is captured by a LangChain callback on every chat-model call of a run (also nested ones: the QA agent and
the tool-calling search step inherit the run's callbacks). The role is the graph node that made the call.

Cost, honestly:
- "provider": the cost OpenRouter reported for the call (usage accounting), in USD;
- "price_table": tokens times a price table given in code (none in the app; "model=input/output USD per million
  tokens"), marked as an estimate with the table's version;
- "unknown": neither is available. Totals say how many calls had no cost ("incomplete").
Never guessed. No message content, keys or other customers' data are recorded: counts, durations, model names.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

ROLES = {  # graph node -> role
    "analyze_input": "analysis", "merge_criteria": "analysis", "ask_clarification": "clarification",
    "identify_item": "identification", "search_catalog": "search", "search_more": "search",
    "answer_question": "qa", "name_currency": "overview", "name_items": "naming", "read_photo": "vision",
}


@dataclass(frozen=True)
class PriceTable:
    version: str
    prices: dict[str, tuple[float, float]]  # model -> (input, output) USD per million tokens

    @classmethod
    def parse(cls, text: str | None, version: str = "") -> PriceTable:
        prices = {}
        for part in (text or "").split(";"):
            model, _, numbers = part.strip().partition("=")
            inp, _, out = numbers.partition("/")
            try:
                prices[model.strip()] = (float(inp), float(out))
            except ValueError:
                continue
        return cls(version=version or "unset", prices=prices)

    def cost(self, model: str, tokens_in: int, tokens_out: int) -> float | None:
        price = self.prices.get(model)
        if price is None:
            return None
        return (tokens_in * price[0] + tokens_out * price[1]) / 1_000_000


@dataclass
class ModelCall:
    role: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    ms: int = 0
    cost_usd: float | None = None
    cost_source: str = "unknown"  # provider | price_table | unknown
    error: bool = False


@dataclass(eq=False)  # hashable by identity: LangChain puts callback handlers in sets when merging configs
class UsageRecorder(BaseCallbackHandler):
    prices: PriceTable = field(default_factory=lambda: PriceTable("unset", {}))
    calls: list[ModelCall] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._open: dict[UUID, tuple[float, str, str]] = {}
        self._lock = threading.Lock()

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, metadata: dict | None = None,
                            **kwargs: Any) -> None:
        metadata = metadata or {}
        node = metadata.get("langgraph_node", "")
        model = metadata.get("ls_model_name") or (serialized.get("kwargs") or {}).get("model_name") or "unknown"
        with self._lock:
            self._open[run_id] = (time.monotonic(), ROLES.get(node, node or "other"), str(model))

    def on_llm_end(self, response, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            started, role, model = self._open.pop(run_id, (time.monotonic(), "other", "unknown"))
        call = ModelCall(role=role, model=model, ms=round((time.monotonic() - started) * 1000))
        try:
            message = response.generations[0][0].message
            usage = getattr(message, "usage_metadata", None) or {}
            call.tokens_in, call.tokens_out = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
            reported = ((message.response_metadata or {}).get("token_usage") or {}).get("cost")
        except (AttributeError, IndexError, TypeError):
            reported = None
        if isinstance(reported, (int, float)):
            call.cost_usd, call.cost_source = float(reported), "provider"
        elif (estimate := self.prices.cost(model, call.tokens_in, call.tokens_out)) is not None:
            call.cost_usd, call.cost_source = estimate, "price_table"
        with self._lock:
            self.calls.append(call)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            started, role, model = self._open.pop(run_id, (time.monotonic(), "other", "unknown"))
            self.calls.append(ModelCall(role=role, model=model, error=True,
                                        ms=round((time.monotonic() - started) * 1000)))

    def summary(self, turn: dict | None = None) -> dict:
        """One message's usage: per role, totals, catalog / Commons requests and tools from the turn budget."""
        by_role: dict[str, dict] = {}
        for c in self.calls:
            r = by_role.setdefault(c.role, {"calls": 0, "tokens_in": 0, "tokens_out": 0, "ms": 0, "cost_usd": 0.0,
                                            "errors": 0})
            r["calls"] += 1
            r["tokens_in"] += c.tokens_in
            r["tokens_out"] += c.tokens_out
            r["ms"] += c.ms
            r["errors"] += int(c.error)
            r["cost_usd"] += c.cost_usd or 0.0
        known = [c for c in self.calls if c.cost_usd is not None]
        sources = sorted({c.cost_source for c in known})
        used = (turn or {}).get("used", {})
        events = (turn or {}).get("events", [])
        return {
            "models": sorted({c.model for c in self.calls}),
            "model_calls": len(self.calls),
            "tokens_in": sum(c.tokens_in for c in self.calls),
            "tokens_out": sum(c.tokens_out for c in self.calls),
            "cost_usd": round(sum(c.cost_usd for c in known), 6) if known else None,
            "cost_source": "+".join(sources) if sources else "unknown",
            "cost_complete": len(known) == len(self.calls),
            "price_table": self.prices.version if "price_table" in sources else None,
            "by_role": {k: v | {"cost_usd": round(v["cost_usd"], 6)} for k, v in by_role.items()},
            "catalog_requests": {k.removeprefix("catalog_"): v for k, v in used.items() if k.startswith("catalog_")},
            "catalog_reused": sum(1 for e in events if e.get("outcome") in ("reused", "joined")),
            "picture_queries": used.get("picture_queries", 0),
            "tool_calls": used.get("tool_calls", 0),
            "seconds": (turn or {}).get("seconds"),
            "currency": "USD",
        }


def add(total: dict, turn: dict) -> dict:
    """Chat totals from message summaries (same honesty flags: one unknown cost makes the total incomplete)."""
    out = dict(total) if total else {"messages": 0, "model_calls": 0, "tokens_in": 0, "tokens_out": 0,
                                     "cost_usd": 0.0, "cost_complete": True, "catalog_requests": 0,
                                     "picture_queries": 0, "currency": "USD"}
    out["messages"] += 0 if turn.get("after_reply") else 1  # work after a reply (the photo check) is no message
    for key in ("model_calls", "tokens_in", "tokens_out", "picture_queries"):
        out[key] += turn.get(key, 0) or 0
    out["catalog_requests"] += sum((turn.get("catalog_requests") or {}).values())
    out["cost_usd"] = round(out["cost_usd"] + (turn.get("cost_usd") or 0.0), 6)
    out["cost_complete"] = out["cost_complete"] and bool(turn.get("cost_complete", True))
    return out


class UsageStore:
    """Per-chat totals in this process (the developer log and the chat header). PostgreSQL: app/db.py chat_usage."""

    def __init__(self) -> None:
        self._totals: dict[str, dict] = {}
        self._lock = threading.Lock()

    def record(self, user_id: str, chat_id: str, turn: dict) -> dict:
        with self._lock:
            self._totals[chat_id] = add(self._totals.get(chat_id, {}), turn)
            return dict(self._totals[chat_id])

    def total(self, chat_id: str) -> dict:
        with self._lock:
            return dict(self._totals.get(chat_id, {}))

    def forget(self, chat_id: str) -> None:
        with self._lock:
            self._totals.pop(chat_id, None)


class PostgresUsageStore:
    """Table chat_usage: one row per message with our own counts (no content)."""

    def __init__(self, pool) -> None:
        self._pool = pool

    def record(self, user_id: str, chat_id: str, turn: dict) -> dict:
        from psycopg.types.json import Jsonb

        with self._pool.connection() as conn:
            conn.execute("INSERT INTO chat_usage (chat_id, user_id, summary) VALUES (%s, %s, %s)",
                         (chat_id, user_id, Jsonb(turn)))
        return self.total(chat_id)

    def total(self, chat_id: str) -> dict:
        with self._pool.connection() as conn:
            rows = conn.execute("SELECT summary FROM chat_usage WHERE chat_id = %s ORDER BY id", (chat_id,)).fetchall()
        total: dict = {}
        for row in rows:
            total = add(total, row["summary"])
        return total

    def forget(self, chat_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM chat_usage WHERE chat_id = %s", (chat_id,))
