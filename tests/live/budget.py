"""A hard, cumulative budget for real OpenRouter requests in live tests (all runs together), and token accounting
per stage. Checked BEFORE every model request: when the budget is spent, the request is never sent.

The counts are kept in a small JSON file (LIVE_BUDGET_FILE, git-ignored): our own numbers only, never prompts,
answers or keys. Automatic retries are off for live tests (max_retries=0), so one counted request is one request.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from app.services.usage import ROLES

HARD_LIMIT = 50  # over all live runs together; an environment value may only lower it
LIMIT = min(int(os.environ.get("LIVE_LLM_REQUEST_LIMIT", HARD_LIMIT)), HARD_LIMIT)
FILE = Path(os.environ.get("LIVE_BUDGET_FILE", ".live-llm-budget.json"))


class LiveBudgetExhausted(RuntimeError):
    pass


def load() -> dict:
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"limit": LIMIT, "requests": 0, "errors": 0, "by_stage": {}}


def _save(data: dict) -> None:
    FILE.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


class LiveBudget(BaseCallbackHandler):
    raise_error = True  # an exhausted budget stops the request, not only logs it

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
            data = load()
            if data["requests"] >= LIMIT:
                raise LiveBudgetExhausted(f"live budget spent: {data['requests']} of {LIMIT} requests")
            data["requests"] += 1
            _save(data)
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
        with self._lock:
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
