"""Sanitized diagnostics for live runs: per-call outcomes, error categories and application warnings.

Only type names, finish reasons, token counts, costs and code-defined log templates are kept: never prompts,
completions, exception messages, provider payloads or credentials.
"""
import logging
import re
import traceback

from langchain_core.callbacks import BaseCallbackHandler
from openai import LengthFinishReasonError

from app.agent import prompts
from app.agent.llm import finish_details
from app.services.usage import reported_details
from tests.live import budget

NAME = re.compile(r"[A-Za-z_][\w.]{0,80}")
DETAIL_KEYS = ("finish_reason", "native_finish_reason", "prompt_tokens", "completion_tokens", "provider")


def category(error, stage=""):
    """provider, structured_output, application, evaluation, budget or interrupted (from types, never messages)."""
    module, name = type(error).__module__, type(error).__name__
    if isinstance(error, KeyboardInterrupt):
        return "interrupted"
    if isinstance(error, budget.LiveBudgetExhausted):
        return "budget"
    if isinstance(error, budget.LiveBudgetUnavailable) or stage in ("setup", "assessment"):
        return "evaluation"
    if module.split(".")[0] in ("openai", "httpx", "httpcore"):
        return "provider"
    if module.split(".")[0] in ("pydantic", "pydantic_core", "json") or name == "OutputParserException":
        return "structured_output"
    frames = traceback.extract_tb(error.__traceback__)
    origin = frames[-1].filename.replace("\\", "/") if frames else ""
    return "evaluation" if "/tests/" in origin else "application"


def describe(error, stage):
    return {"category": category(error, stage), "stage": stage,
            "exception": f"{type(error).__module__}.{type(error).__name__}"}


class CallLog(BaseCallbackHandler):
    """One entry per model call: turn, step, outcome, finish reasons and usage. Counts the shorter retry."""

    def __init__(self):
        self.calls, self.turn, self.step = [], 0, ""
        self.truncations = self.retries = 0
        self._open = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        call = {"turn": self.turn, "step": (metadata or {}).get("langgraph_node") or self.step}
        if messages and messages[0] and str(messages[0][0].content).endswith(
                (prompts.IDENTIFY_SHORTER, prompts.OVERVIEW_SHORTER)):  # the identification's or the overview's
            # The shorter retry recovers the latest unrecovered length stop of this turn, and only that call.
            self.retries += 1
            call["retry"] = True
            for earlier in reversed(self.calls):
                if (earlier["turn"] == self.turn and earlier.get("error") == "LengthFinishReasonError"
                        and not earlier.get("recovered_by_retry")):
                    earlier["recovered_by_retry"] = True
                    break
        self._open[run_id] = call

    def _close(self, run_id, **fields):
        self.calls.append(self._open.pop(run_id, {"turn": self.turn, "step": self.step}) | fields)

    def on_llm_end(self, response, *, run_id, **kwargs):
        fields = {"outcome": "ok"}
        try:
            message = response.generations[0][0].message
            meta, usage = message.response_metadata or {}, message.usage_metadata or {}
            fields |= {"finish_reason": meta.get("finish_reason"),
                       "native_finish_reason": meta.get("native_finish_reason"),
                       "tokens_in": usage.get("input_tokens"), "tokens_out": usage.get("output_tokens"),
                       "cost_usd": (meta.get("token_usage") or {}).get("cost"), **reported_details(message)}
        except (AttributeError, IndexError, TypeError):
            pass
        if fields.get("finish_reason") == "length" or fields.get("native_finish_reason") == "MAX_TOKENS":
            self.truncations += 1
        self._close(run_id, **fields)

    def on_llm_error(self, error, *, run_id, **kwargs):
        completion = getattr(error, "completion", None)
        details = finish_details(completion) if completion is not None else {}
        if isinstance(error, LengthFinishReasonError):
            self.truncations += 1
        self._close(run_id, outcome="error", error=type(error).__name__, category=category(error),
                    finish_reason=details.get("finish_reason"),
                    native_finish_reason=details.get("native_finish_reason"),
                    tokens_in=details.get("prompt_tokens"), tokens_out=details.get("completion_tokens"),
                    cost_usd=details.get("cost"), provider=details.get("provider"),
                    tokens_cached=details.get("cached_tokens"), tokens_reasoning=details.get("reasoning_tokens"))

    def unrecovered(self):
        return unrecovered(self.calls)


def unrecovered(calls):
    """Failed calls not recovered by their own shorter retry. A manual interrupt is not a provider error."""
    return [c for c in calls if c.get("outcome") == "error" and c.get("error") != "KeyboardInterrupt"
            and not c.get("recovered_by_retry")]


STRUCTURED = {"MalformedReply", "NoAnswer", "ValidationError", "OutputParserException", "JSONDecodeError"}


def absorbed(calls, records):
    """Failures the application swallowed: failed provider calls and schema failures it only logged."""
    return calls + [{"turn": r["turn"], "error": a, "category": "structured_output"} for r in records
                    for a in r["args"] if isinstance(a, str) and a in STRUCTURED]


def _safe(arg):
    if isinstance(arg, str) and NAME.fullmatch(arg):
        return arg
    if isinstance(arg, dict):
        return {k: arg[k] for k in DETAIL_KEYS if k in arg}
    return "…"


class Warnings(logging.Handler):
    """Application warnings swallowed by the run (e.g. a failed identification): template and safe args only."""

    def __init__(self, turn=lambda: 0):
        super().__init__(logging.WARNING)
        self.records, self.turn = [], turn

    def emit(self, record):
        args = record.args if isinstance(record.args, tuple) else (record.args,) if record.args else ()
        self.records.append({"turn": self.turn(), "logger": record.name, "level": record.levelname,
                             "event": str(record.msg)[:200], "args": [_safe(a) for a in args]})
