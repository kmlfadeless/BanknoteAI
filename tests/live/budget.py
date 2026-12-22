"""The request budget of the live tests (real OpenRouter calls), and their token and cost statistics.

Limits (from .env, passed by scripts/test-live.sh): LIVE_LLM_DAILY_LIMIT requests per day (default 100) and
LIVE_LLM_RUN_LIMIT requests per test run (default 50). Each request is counted BEFORE it is sent; at a limit it is
never sent. The day is the Europe/Berlin calendar day: the allowance renews by itself at midnight there, and only
then. A manual renewal of today's allowance (`make llm-budget-reset CONFIRM=yes`) needs that explicit confirmation
and is recorded; nothing here ever resets a budget to get past an exhausted one.

The counts live in one small JSON file (LIVE_BUDGET_FILE, git-ignored): our own numbers only, never prompts,
answers or keys. Every update holds a lock file (created exclusively, so concurrent runs wait for each other) and
replaces the file atomically. It fails closed: an existing file that cannot be read or does not hold valid counters,
invalid limits, or a lock that cannot be taken in time stop every request. Only a missing file starts at zero.

Command line (run by the Make targets, inside the test image, offline):
    python -m tests.live.budget show
    python -m tests.live.budget reset --confirm yes
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import UUID
from zoneinfo import ZoneInfo

from langchain_core.callbacks import BaseCallbackHandler

FILE = Path(os.environ.get("LIVE_BUDGET_FILE", ".live-llm-budget.json"))
LOCK_WAIT = 30.0  # seconds to wait for another run's lock before failing closed
BERLIN = ZoneInfo("Europe/Berlin")
VERSION = 2

# Why the current run was stopped (None: not stopped). Read by tests/live/conftest.py to tell a spent budget from a
# functional failure: the application may swallow the refusal (a failed hypothesis call is not fatal there).
EXHAUSTED: str | None = None
LAST_FAILURE: str | None = None  # the text of the last failed completion, in memory only (diagnosis in the output)


class LiveBudgetExhausted(RuntimeError):
    pass


class LiveBudgetUnavailable(RuntimeError):
    """The counter cannot be trusted (unreadable, corrupted, locked, invalid limits): no request is sent."""


def now() -> datetime:
    return datetime.now(BERLIN)


def today() -> str:
    return now().date().isoformat()


def _limit(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip() or str(default)
    try:
        value = int(raw)
    except ValueError:
        raise LiveBudgetUnavailable(f"{name} is not a whole number") from None
    if value < 0:
        raise LiveBudgetUnavailable(f"{name} is negative")
    return value


def daily_limit() -> int:
    return _limit("LIVE_LLM_DAILY_LIMIT", 100)


def run_limit() -> int:
    return _limit("LIVE_LLM_RUN_LIMIT", 50)


# --- Storage -----------------------------------------------------------------------------------------------------------
def _lock_path() -> Path:
    return FILE.with_name(FILE.name + ".lock")


@contextlib.contextmanager
def _locked() -> Iterator[None]:
    """Exclusive across processes: os.O_EXCL creation succeeds for one holder only."""
    path, deadline = _lock_path(), time.monotonic() + LOCK_WAIT
    while True:
        try:
            handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise LiveBudgetUnavailable(f"live budget locked by another run ({path}); remove a stale lock by hand") \
                    from None
            time.sleep(0.05)
    try:
        os.close(handle)
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def _empty() -> dict:
    return {"version": VERSION, "day": {"date": today(), "requests": 0}, "days": {},
            "lifetime": {"requests": 0, "errors": 0, "cost_usd": 0.0, "cost_unknown_calls": 0, "by_stage": {}},
            "resets": [], "calls": []}


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _migrate(old: dict) -> dict:
    """Version 1 (one lifetime count): every statistic is kept. Its requests carry no dates, so they are all
    counted as today's (the safe side); a manual reset can renew today's allowance."""
    data = _empty()
    data["lifetime"].update(requests=old["requests"], errors=old.get("errors", 0), by_stage=old.get("by_stage", {}),
                            cost_unknown_calls=old["requests"])  # version 1 recorded no cost
    data["day"]["requests"] = old["requests"]
    data["calls"] = old.get("calls", [])
    data["migrated_from"] = {"version": 1, "requests": old["requests"], "at": now().isoformat(timespec="seconds")}
    return data


def _valid(data: object) -> bool:
    if not isinstance(data, dict) or data.get("version") != VERSION:
        return False
    day, life = data.get("day"), data.get("lifetime")
    return (isinstance(day, dict) and isinstance(day.get("date"), str) and _is_count(day.get("requests"))
            and isinstance(life, dict) and _is_count(life.get("requests")) and _is_count(life.get("errors"))
            and isinstance(life.get("cost_usd"), (int, float)) and isinstance(life.get("by_stage"), dict)
            and isinstance(data.get("days"), dict) and isinstance(data.get("resets"), list)
            and isinstance(data.get("calls"), list))


def _valid_v1(data: object) -> bool:
    return (isinstance(data, dict) and "version" not in data and _is_count(data.get("requests"))
            and _is_count(data.get("errors", 0)) and isinstance(data.get("by_stage", {}), dict)
            and isinstance(data.get("calls", []), list))


def load() -> dict:
    """The counters, renewed for a new Berlin day. Missing file: zero. Anything else that is not a valid counter
    (of this version or of version 1, which is migrated): LiveBudgetUnavailable."""
    if not FILE.exists():
        return _empty()
    try:
        data = json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LiveBudgetUnavailable(f"live budget file unreadable: {type(error).__name__}") from None
    if _valid_v1(data):
        data = _migrate(data)
    elif not _valid(data):
        raise LiveBudgetUnavailable("live budget file does not hold valid counters")
    if data["day"]["date"] != today():  # midnight in Berlin: the day's allowance renews, the history stays
        data["days"][data["day"]["date"]] = data["day"]["requests"]
        data["day"] = {"date": today(), "requests": 0}
    return data


def _save(data: dict) -> None:
    temporary = FILE.with_name(f"{FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, FILE)  # atomic: readers see the old file or the new one, never a part


# --- The run --------------------------------------------------------------------------------------------------------------
_run_lock = threading.Lock()
RUN = {"requests": 0, "errors": 0, "cost_usd": 0.0, "cost_unknown_calls": 0, "by_stage": {}}


def _refuse(reason: str) -> None:
    global EXHAUSTED
    EXHAUSTED = reason
    raise LiveBudgetExhausted(reason)


def reserve() -> int:
    """Counts one request before it is sent: refused at the run limit or at today's limit. Returns today's count."""
    with _run_lock:
        if EXHAUSTED:
            raise LiveBudgetExhausted(EXHAUSTED)
        if RUN["requests"] >= run_limit():
            _refuse(f"per-run limit reached: {RUN['requests']} of {run_limit()} requests in this run")
        with _locked():
            data = load()
            if data["day"]["requests"] >= daily_limit():
                _save(data)  # a renewed day is written even when refused
                _refuse(f"daily limit reached: {data['day']['requests']} of {daily_limit()} requests on "
                        f"{data['day']['date']} (renews at midnight Europe/Berlin)")
            data["day"]["requests"] += 1
            data["lifetime"]["requests"] += 1
            _save(data)
        RUN["requests"] += 1
        return data["day"]["requests"]


def _add(stats: dict, stage: str, tokens_in: int, tokens_out: int, reasoning: int, cost: float | None,
         error: bool) -> None:
    entry = stats["by_stage"].setdefault(stage, {"calls": 0, "tokens_in": 0, "tokens_out": 0})
    entry["calls"] += 1
    entry["tokens_in"] += tokens_in
    entry["tokens_out"] += tokens_out
    entry["reasoning"] = entry.get("reasoning", 0) + reasoning
    if cost is None:
        stats["cost_unknown_calls"] = stats.get("cost_unknown_calls", 0) + 1
    else:
        entry["cost_usd"] = round(entry.get("cost_usd", 0.0) + cost, 6)
        stats["cost_usd"] = round(stats.get("cost_usd", 0.0) + cost, 6)
    stats["errors"] = stats.get("errors", 0) + int(error)


def account(stage: str, tokens_in: int, tokens_out: int, reasoning: int, cost: float | None, error: bool,
            details: dict | None = None) -> None:
    with _run_lock:
        _add(RUN, stage, tokens_in, tokens_out, reasoning, cost, error)
        with _locked():
            data = load()
            _add(data["lifetime"], stage, tokens_in, tokens_out, reasoning, cost, error)
            # One line per call (our numbers only), so runs can be compared call by call.
            data["calls"].append([stage, tokens_in, tokens_out, reasoning, int(error), details or {}])
            _save(data)


def reset_today(confirm: str, by: str = "manual") -> dict:
    """Renews today's allowance on explicit confirmation ("yes"); the lifetime statistics stay, the reset is
    recorded. Never called by the tests themselves."""
    if confirm != "yes":
        raise PermissionError("a manual reset needs explicit confirmation: CONFIRM=yes")
    with _locked():
        data = load()
        data["resets"].append({"at": now().isoformat(timespec="seconds"), "date": data["day"]["date"],
                               "requests_before": data["day"]["requests"], "by": by})
        data["day"]["requests"] = 0
        _save(data)
    return data


class LiveBudget(BaseCallbackHandler):
    raise_error = True  # an exhausted or untrusted budget stops the request, not only logs it

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stage: dict[UUID, str] = {}

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, metadata: dict | None = None,
                            **kwargs: Any) -> None:
        from app.services.usage import ROLES

        node = (metadata or {}).get("langgraph_node", "")
        stage = ROLES.get(node, node or "other")
        if stage == "analysis":  # which extraction: the compact first one or the full follow-up one
            system = str(messages[0][0].content) if messages and messages[0] else ""
            stage += ":first" if system.startswith("Extract search details") else ":follow-up"
        reserve()
        with self._lock:
            self._stage[run_id] = stage

    def on_llm_end(self, response, *, run_id: UUID, **kwargs: Any) -> None:
        tokens_in = tokens_out = reasoning = 0
        cost = None
        try:
            message = response.generations[0][0].message
            usage = message.usage_metadata or {}
            tokens_in, tokens_out = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
            reasoning = int((usage.get("output_token_details") or {}).get("reasoning", 0) or 0)
            reported = ((message.response_metadata or {}).get("token_usage") or {}).get("cost")
            cost = float(reported) if reported is not None else None
            metadata = message.response_metadata or {}
            details = {"finish_reason": metadata.get("finish_reason"),
                       "native_finish_reason": metadata.get("native_finish_reason")}
        except (AttributeError, IndexError, TypeError, ValueError):
            details = {}
        with self._lock:
            stage = self._stage.pop(run_id, "other")
        account(stage, tokens_in, tokens_out, reasoning, cost, error=False, details=details)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """A failed call: what the provider still reported (a length stop carries the whole completion)."""
        from app.agent.llm import finish_details

        global LAST_FAILURE
        completion = getattr(error, "completion", None)
        details = {"error": type(error).__name__} | (finish_details(completion) if completion is not None else {})
        if completion is not None:  # the text, for the test output only (synthetic input): never saved
            with contextlib.suppress(AttributeError, IndexError):
                LAST_FAILURE = completion.choices[0].message.content or ""
        with self._lock:
            stage = self._stage.pop(run_id, "other")
        cost = details.get("cost")
        account(stage, int(details.get("prompt_tokens") or 0), int(details.get("completion_tokens") or 0),
                int(details.get("reasoning_tokens") or 0), float(cost) if cost is not None else None, error=True,
                details=details)


# --- Report ------------------------------------------------------------------------------------------------------------
def _stages(stats: dict) -> list[str]:
    lines = []
    for stage, s in sorted(stats["by_stage"].items()):
        cost = f"  ${s['cost_usd']:.4f}" if "cost_usd" in s else ""
        lines.append(f"  {stage:<20} {s['calls']:>4} calls  {s['tokens_in']:>8} in  {s['tokens_out']:>7} out  "
                     f"{s.get('reasoning', 0):>7} reasoning{cost}")
    return lines


def _cost(stats: dict) -> str:
    unknown = stats.get("cost_unknown_calls", 0)
    if not stats.get("cost_usd") and unknown:
        return f"not reported ({unknown} calls without a cost)"
    suffix = f" ({unknown} calls without a cost)" if unknown else ""
    return f"${stats.get('cost_usd', 0.0):.4f}{suffix}"


def report(data: dict) -> str:
    day, life = data["day"], data["lifetime"]
    lines = [f"Live LLM budget ({FILE})",
             f"Today ({day['date']}, Europe/Berlin): {day['requests']} of {daily_limit()} requests used, "
             f"{max(0, daily_limit() - day['requests'])} remaining; renews at midnight Europe/Berlin",
             f"Per-run limit: {run_limit()} requests",
             f"Lifetime: {life['requests']} requests, {life['errors']} errors, cost {_cost(life)}",
             "Tokens by stage (lifetime):", *_stages(life)]
    if data["resets"]:
        lines.append("Manual resets: " + "; ".join(f"{r['at']} ({r['requests_before']} used before)"
                                                    for r in data["resets"]))
    return "\n".join(lines)


def run_report() -> str:
    lines = [f"This run: {RUN['requests']} of {run_limit()} requests, {RUN['errors']} errors, cost {_cost(RUN)}",
             *_stages(RUN)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tests.live.budget")
    parser.add_argument("command", choices=["show", "reset"])
    parser.add_argument("--confirm", default="")
    args = parser.parse_args(argv)
    try:
        if args.command == "reset":
            data = reset_today(args.confirm)
            print(f"Today's allowance renewed (recorded); {data['lifetime']['requests']} lifetime requests kept.")
        else:
            with _locked():
                data = load()
        print(report(data))
    except PermissionError as error:
        print(f"Refused: {error}", file=sys.stderr)
        return 2
    except LiveBudgetUnavailable as error:
        print(f"Live budget unavailable: {error}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
