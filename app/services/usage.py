"""What one message cost: model calls per role (tokens, duration, cost), tools, catalog and Commons requests.

Model usage is captured by a LangChain callback on every chat-model call of a run (also nested ones: the QA agent and
the tool-calling search step inherit the run's callbacks). The role is the graph node that made the call.

Cost, honestly:
- "provider": the cost OpenRouter reported for the call (usage accounting), in USD;
- "price_table": tokens times a price table given in code (none in the app; "model=input/output USD per million
  tokens"), marked as an estimate with the table's version;
- "unknown": neither is available. Totals say how many calls had no cost ("incomplete").
Never guessed. Every record names the prompt version it was made with. No message content, keys or other customers'
data are recorded: counts, durations, model and provider names.

Which provider served a call, how much of its input came from the provider's cache and how much of its output was hidden
reasoning are recorded when the answer says so, else unknown (None, never 0). Cached tokens are PART of tokens_in and
reasoning tokens PART of tokens_out, as OpenRouter counts them: never add them, and the reported cost covers them.
"""

from __future__ import annotations

import contextlib
import threading
import time
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from app.agent import prompts

ROLES = {  # graph node -> role (a call may name its own: metadata "usage_role", e.g. the offer check)
    "analyze_input": "analysis", "merge_criteria": "analysis", "ask_clarification": "clarification",
    "identify_item": "identification", "search_catalog": "search_agent", "search_more": "search_agent",
    "search_follow_up": "search_agent", "review_search": "review_agent", "rank_results": "ranking_agent",
    "pursue_goals": "goals_agent", "answer_question": "qa", "name_currency": "overview", "name_items": "naming",
    "read_photo": "vision",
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
    provider: str | None = None  # who served the call ("Google"), as OpenRouter names it; None: unknown
    tokens_cached: int | None = None  # part of tokens_in; None: not reported
    tokens_reasoning: int | None = None  # part of tokens_out; None: not reported
    paid_by: str = "ai"  # ai (USD), or credits: a provider with its own allowance (Tavily), no USD
    prompt_version: str = field(default_factory=prompts.version)  # the active one when the call was made


def _count(value: object) -> int | None:
    """A reported number of tokens; anything else is unknown."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def reported_details(message) -> dict:
    """provider, tokens_cached and tokens_reasoning of an answer (LangChain's AIMessage); None where it does not say."""
    metadata, usage = message.response_metadata or {}, message.usage_metadata or {}
    raw = metadata.get("token_usage") or {}
    cached = _count((raw.get("prompt_tokens_details") or {}).get("cached_tokens"))
    reasoning = _count((raw.get("completion_tokens_details") or {}).get("reasoning_tokens"))
    if cached is None:
        cached = _count((usage.get("input_token_details") or {}).get("cache_read"))
    if reasoning is None:
        reasoning = _count((usage.get("output_token_details") or {}).get("reasoning"))
    return {"provider": metadata.get("provider") or None, "tokens_cached": cached, "tokens_reasoning": reasoning}


# The figures of an answer that not every provider reports, with the count of calls that did: "300 cached tokens in 2 of
# 3 calls". Records from before they were kept have neither: their calls count as calls that did not report them.
DETAILS = {"tokens_cached": "cached_known_calls", "tokens_reasoning": "reasoning_known_calls"}
UNKNOWN = "unknown"  # in `providers`: calls whose provider is not known


def _add_details(total: dict, figures: dict, calls: int) -> None:
    """Add the DETAILS and providers of `figures` (a role's figures of one record, `calls` calls) to `total`."""
    for name, known in DETAILS.items():
        if (value := figures.get(name)) is not None:
            total[name] = (total.get(name) or 0) + value
        total.setdefault(name, None)
        total[known] = total.get(known, 0) + (figures.get(known) or 0)
    providers = dict(total.get("providers") or {})
    for provider, count in (figures.get("providers") or ({UNKNOWN: calls} if calls else {})).items():
        providers[provider] = providers.get(provider, 0) + count
    total["providers"] = providers


@dataclass(eq=False)  # hashable by identity: LangChain puts callback handlers in sets when merging configs
class UsageRecorder(BaseCallbackHandler):
    prices: PriceTable = field(default_factory=lambda: PriceTable("unset", {}))
    calls: list[ModelCall] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._open: dict[UUID, tuple[float, ModelCall]] = {}
        self._lock = threading.Lock()

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, metadata: dict | None = None,
                            **kwargs: Any) -> None:
        metadata = metadata or {}
        node = metadata.get("langgraph_node", "")
        model = metadata.get("ls_model_name") or (serialized.get("kwargs") or {}).get("model_name") or "unknown"
        role = metadata.get("usage_role") or ROLES.get(node, node or "other")
        with self._lock:
            self._open[run_id] = (time.monotonic(), ModelCall(role=role, model=str(model)))

    def on_custom_event(self, name: str, data: Any, *, run_id: UUID, **kwargs: Any) -> None:
        """A provider request made outside LangChain (app/services/offers.py _report_usage)."""
        if name != "provider_usage" or not isinstance(data, dict):
            return
        cost = data.get("cost_usd")
        credits = bool(data.get("credits"))
        call = ModelCall(role=str(data.get("role") or "other"), model=str(data.get("model") or "unknown"),
                         tokens_in=int(data.get("tokens_in") or 0), tokens_out=int(data.get("tokens_out") or 0),
                         provider=data.get("provider"), tokens_cached=_count(data.get("tokens_cached")),
                         tokens_reasoning=_count(data.get("tokens_reasoning")),
                         cost_usd=0.0 if credits else cost,
                         cost_source="provider_credits" if credits else ("provider" if cost is not None else "unknown"),
                         paid_by="credits" if credits else "ai")
        with self._lock:
            self.calls.append(call)

    def on_llm_end(self, response, *, run_id: UUID, **kwargs: Any) -> None:
        call = self._finished(run_id)
        try:
            message = response.generations[0][0].message
            usage = getattr(message, "usage_metadata", None) or {}
            call.tokens_in, call.tokens_out = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
            reported = ((message.response_metadata or {}).get("token_usage") or {}).get("cost")
        except (AttributeError, IndexError, TypeError):
            reported = None
        with contextlib.suppress(AttributeError, IndexError, TypeError):  # never at the price of the cost above
            for name, value in reported_details(response.generations[0][0].message).items():
                setattr(call, name, value)
        self._add(call, reported)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """A failed call. One cut off at the output limit was answered and is paid: its error carries the usage."""
        from app.agent.llm import finish_details

        call = self._finished(run_id)
        call.error = True
        completion = getattr(error, "completion", None)
        paid = finish_details(completion) if completion is not None else {}
        call.tokens_in, call.tokens_out = int(paid.get("prompt_tokens") or 0), int(paid.get("completion_tokens") or 0)
        call.provider, call.tokens_cached = paid.get("provider"), _count(paid.get("cached_tokens"))
        call.tokens_reasoning = _count(paid.get("reasoning_tokens"))
        self._add(call, paid.get("cost"), estimate=bool(paid.get("prompt_tokens")))

    def _finished(self, run_id: UUID) -> ModelCall:
        with self._lock:
            started, call = self._open.pop(run_id, (time.monotonic(), ModelCall(role="other", model="unknown")))
        call.ms = round((time.monotonic() - started) * 1000)
        return call

    def _add(self, call: ModelCall, reported: object, estimate: bool = True) -> None:
        if isinstance(reported, (int, float)):
            call.cost_usd, call.cost_source = float(reported), "provider"
        elif estimate and (cost := self.prices.cost(call.model, call.tokens_in, call.tokens_out)) is not None:
            call.cost_usd, call.cost_source = cost, "price_table"
        with self._lock:
            self.calls.append(call)

    def summary(self, turn: dict | None = None) -> dict:
        """One message's usage: per role, totals, catalog / Commons requests and tools from the turn budget."""
        by_role: dict[str, dict] = {}
        for c in self.calls:
            r = by_role.setdefault(c.role, {"calls": 0, "tokens_in": 0, "tokens_out": 0, "ms": 0, "cost_usd": 0.0,
                                            "errors": 0, "max_in": 0})
            r["calls"] += 1
            r["max_in"] = max(r.get("max_in", 0), c.tokens_in)  # the largest single request
            r["tokens_in"] += c.tokens_in
            r["tokens_out"] += c.tokens_out
            r["ms"] += c.ms
            r["errors"] += int(c.error)
            r["cost_usd"] += c.cost_usd or 0.0
            _add_details(r, {
                "tokens_cached": c.tokens_cached, "cached_known_calls": int(c.tokens_cached is not None),
                "tokens_reasoning": c.tokens_reasoning, "reasoning_known_calls": int(c.tokens_reasoning is not None),
                "providers": {c.provider or UNKNOWN: 1}}, 1)
        known = [c for c in self.calls if c.cost_usd is not None]
        sources = sorted({c.cost_source for c in known if c.paid_by == "ai"})
        models_ = [c for c in self.calls if c.paid_by == "ai" and c.role not in WEB_SEARCH_ROLES]
        used = (turn or {}).get("used", {})
        events = (turn or {}).get("events", [])
        return {
            "models": sorted({c.model for c in models_}),
            "prompt_version": self.calls[0].prompt_version if self.calls else prompts.version(),
            "model_calls": len(models_),
            "web_searches": {r: n for r in WEB_SEARCH_ROLES if (n := sum(1 for c in self.calls if c.role == r))},
            "tokens_in": sum(c.tokens_in for c in self.calls),
            "tokens_out": sum(c.tokens_out for c in self.calls),
            "cost_usd": round(sum(c.cost_usd or 0.0 for c in known), 6) if known else None,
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


WEB_SEARCH_ROLES = ("openrouter_web_search", "tavily_search")


def add(total: dict, turn: dict) -> dict:
    """Chat totals from message summaries (same honesty flags: one unknown cost makes the total incomplete), with
    the per-role figures summed (the developer log: which agent used what) and the web searches."""
    out: dict[str, Any] = dict(total) if total else {"messages": 0, "model_calls": 0, "tokens_in": 0, "tokens_out": 0,
                                     "cost_usd": 0.0, "cost_complete": True, "catalog_requests": 0,
                                     "picture_queries": 0, "currency": "USD"}
    roles = {k: dict(v) for k, v in (out.get("by_role") or {}).items()}
    for role, figures in (turn.get("by_role") or {}).items():
        mine = roles.setdefault(role, {"calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "errors": 0,
                                       "max_in": 0})
        for key in ("calls", "tokens_in", "tokens_out", "errors"):
            mine[key] += figures.get(key, 0) or 0
        mine["cost_usd"] = round(mine["cost_usd"] + (figures.get("cost_usd") or 0.0), 6)
        mine["max_in"] = max(mine["max_in"], figures.get("max_in", 0) or 0)
        _add_details(mine, figures, figures.get("calls", 0) or 0)
    if roles:
        out["by_role"] = roles
    searches = dict(out.get("web_searches") or {})
    for name, count in (turn.get("web_searches") or {}).items():
        searches[name] = searches.get(name, 0) + count
    if searches:
        out["web_searches"] = searches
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
