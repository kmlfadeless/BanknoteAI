"""A hard, cumulative budget for real OpenRouter requests in live tests (all runs together), and token accounting
per stage. Checked BEFORE every model request: when the budget is spent, the request is never sent.

The counts are kept in a small JSON file (LIVE_BUDGET_FILE, git-ignored): our own numbers only, never prompts,
answers or keys. Automatic retries are off for live tests (max_retries=0), so one counted request is one request.

Safety: every read-modify-write holds a lock file (created exclusively, so concurrent runs in other processes wait
for it); the file is replaced atomically (a temporary file, then os.replace), so a crash never leaves half a file.
It fails closed: an existing counter that cannot be read or does not look right stops every request, and so does a
lock that cannot be taken in time. Only a missing file starts at zero (the very first run).
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from app.services.usage import ROLES

HARD_LIMIT = 50  # over all live runs together; an environment value may only lower it
LIMIT = min(int(os.environ.get("LIVE_LLM_REQUEST_LIMIT", HARD_LIMIT)), HARD_LIMIT)
FILE = Path(os.environ.get("LIVE_BUDGET_FILE", ".live-llm-budget.json"))
LOCK_WAIT = 30.0  # seconds to wait for another run's lock before failing closed


class LiveBudgetExhausted(RuntimeError):
    pass


class LiveBudgetUnavailable(RuntimeError):
    """The counter cannot be trusted (unreadable, corrupted, locked): no request is sent."""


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
                raise LiveBudgetUnavailable(f"live budget locked by another run ({path}); remove a stale lock by hand")
            time.sleep(0.05)
    try:
        os.close(handle)
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def _valid(data: object) -> bool:
    return (isinstance(data, dict) and isinstance(data.get("requests"), int) and data["requests"] >= 0
            and isinstance(data.get("errors", 0), int) and isinstance(data.get("by_stage", {}), dict)
            and isinstance(data.get("calls", []), list))


def load() -> dict:
    """The counters. Missing file: zero. Anything else that is not a valid counter: LiveBudgetUnavailable."""
    if not FILE.exists():
        return {"limit": LIMIT, "requests": 0, "errors": 0, "by_stage": {}}
    try:
        data = json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise LiveBudgetUnavailable(f"live budget file unreadable: {type(error).__name__}") from None
    if not _valid(data):
        raise LiveBudgetUnavailable("live budget file does not hold valid counters")
    data.setdefault("errors", 0)
    data.setdefault("by_stage", {})
    return data


def _save(data: dict) -> None:
    temporary = FILE.with_name(f"{FILE.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, FILE)  # atomic: readers see the old file or the new one, never a part


def reserve() -> int:
    """Counts one request before it is sent; refuses once the limit is reached. Returns the new count."""
    with _locked():
        data = load()
        if data["requests"] >= LIMIT:
            raise LiveBudgetExhausted(f"live budget spent: {data['requests']} of {LIMIT} requests")
        data["requests"] += 1
        _save(data)
        return data["requests"]


class LiveBudget(BaseCallbackHandler):
    raise_error = True  # an exhausted or untrusted budget stops the request, not only logs it

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stage: dict[UUID, str] = {}

    def on_chat_model_start(self, serialized: dict, messages: list, *, run_id: UUID, metadata: dict | None = None,
                            **kwargs: Any) -> None:
        node = (metadata or {}).get("langgraph_node", "")
        stage = ROLES.get(node, node or "other")
        if stage == "analysis":  # which extraction: the compact first one or the full follow-up one
            system = str(messages[0][0].content) if messages and messages[0] else ""
            first = system.startswith("Extract search details")
            stage += ":first" if first else ":follow-up"
        with self._lock:
            reserve()
            self._stage[run_id] = stage

    def on_llm_end(self, response, *, run_id: UUID, **kwargs: Any) -> None:
        tokens_in = tokens_out = reasoning = 0
        try:
            usage = response.generations[0][0].message.usage_metadata or {}
            tokens_in, tokens_out = int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
            reasoning = int((usage.get("output_token_details") or {}).get("reasoning", 0) or 0)
        except (AttributeError, IndexError, TypeError):
            pass
        self._account(run_id, tokens_in, tokens_out, error=False, reasoning=reasoning)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._account(run_id, 0, 0, error=True)

    def _account(self, run_id: UUID, tokens_in: int, tokens_out: int, error: bool, reasoning: int = 0) -> None:
        with self._lock, _locked():
            stage = self._stage.pop(run_id, "other")
            data = load()
            entry = data["by_stage"].setdefault(stage, {"calls": 0, "tokens_in": 0, "tokens_out": 0})
            entry["calls"] += 1
            entry["tokens_in"] += tokens_in
            entry["tokens_out"] += tokens_out
            entry["reasoning"] = entry.get("reasoning", 0) + reasoning
            # One line per call (our numbers only), so a run can be compared call by call.
            data.setdefault("calls", []).append([stage, tokens_in, tokens_out, reasoning, int(error)])
            data["errors"] += int(error)
            _save(data)
