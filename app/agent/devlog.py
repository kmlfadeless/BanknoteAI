"""Developer log of one chat: what every step of the graph did, so a chat can be handed over for analysis
("why did it ask that?", "why was the right note ranked third?").

Built from the chat's saved graph steps (the checkpointer) and its saved results. Both hold only our own data:
the customer's words, the analyzer's reading, the criteria, the place finder's countries, our LLM identifications,
our query parameters and hit counts, N# with links, local scores and their reasons. No Numista data (titles,
descriptions, mintages): it is never in the state, so it cannot get into the log (Numista's terms).

Privacy: only ALLOWLISTED fields are exported (STATE_FIELDS, RESULT_FIELDS, and per-field shapes below), never the
whole graph state or internal objects. No Google user id, e-mail or profile: the customer is "customer" (an
export-local pseudonym). Every string then passes the central redaction (app/services/redaction.py), so a
credential a customer pasted into the chat never reaches the file. Token counts, model names, costs and durations
are diagnostics and stay.

Only for developers (DEVELOPER_EMAILS). From the command line, inside the app container:
    python -m app.agent.devlog <chat id> > chat-log.json
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from itertools import pairwise
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.agent import compare, numista, prompts, state as graph_state
from app.agent.memory import DEFAULT_TTL_SECONDS
from app.services import failures
from app.services.redaction import redact_obj

FORMAT = "banknoteai-chat-log/2"
START = "__start__"
CUSTOMER = "customer"  # export-local pseudonym (never the account id or e-mail)

# The state fields a developer log may show, each as it is or in a reduced shape (`_shape`).
STATE_FIELDS = (
    "phase", "item_kind", "method", "analysis", "criteria", "objective", "dialogue", "period_asked",
    "clarification_rounds", "identifications", "search_plans", "plans_done", "search_decision", "agent_question",
    "last_search", "catalog_hits", "draft", "results", "search_outcome", "presentation", "considered", "naming",
    "picture_search", "overview", "overview_plan", "rejected_item_ids", "selected_item_ids", "result_revision",
    "published_revision", "search_failed", "search_error", "searched_keys", "searched_pages", "more_search",
    "photo_readings", "photo_text", "photo_failures", "photo_conflict", "photo_left_out", "photo_hypotheses", "ranking", "review", "follow_up_done", "review_asked",
    "wants", "goals",
    "shop_searched", "clarification",
)
REF_FIELDS = ("number", "numista_id", "url", "found_by", "confidence", "verification", "theme_status",
              "shared_hypothesis", "identification", "revision", "pictures", "open_sources", "ai_reasons")
RESULT_FIELDS = ("search_no", "number", "numista_id", "url", "kind", "title", "years", "visible", "chosen",
                 "created_at")
DROPPED_KEYS = {"score", "side_mismatch", "matched_sides"}  # transient catalog-derived values: misleading here
# The diagnostics dicts our code builds are allowlisted key by key too (nested), so a field added to one later is
# not exported until it is listed here. Lists of dicts are allowlisted per item.
_QUERY = frozenset({"query", "hits", "coverage", "total", "plan", "source", "countries", "country", "years", "number",
                    "skipped", "catalog", "description search",
                    "reason", "deferred", "deferred_issuers", "region_filter", "hits_left", "zero_euro_filter"})
_AGENT = {"outcome": None, "model_calls": None, "tools_offered": None, "steps": None, "retrieval": None,
          "selected_by": None, "tool_calls": frozenset({"tool", "outcome", "ms"})}
NESTED: dict[str, dict] = {
    "last_search": {k: None for k in ("mode", "candidates", "candidate_sources", "place_from", "countries",
                                      "related_countries", "regions", "place_text", "era", "requests", "plans",
                                      "plan", "found_by", "left_out", "page_coverage", "error", "skipped",
                                      "overview", "years", "currencies_missing")} | {"queries": _QUERY, "agent": _AGENT},
    "search_decision": dict.fromkeys(("by", "outcome", "code", "reason", "fallback", "fallback_rule")),
    "picture_search": dict.fromkeys(("skipped", "queries", "files", "checked", "rejected", "active"))
    | {"sources": {name: dict.fromkeys(("skipped", "queries", "hits", "records", "matched", "pictures_for", "linked",
                                        "rejected", "errors", "cached"))
                   for name in ("smithsonian",)}},
    "naming": dict.fromkeys(("unnamed", "named", "asked_llm", "llm_notes")),
    "clarification": dict.fromkeys(("source", "added", "replaced", "uncertain")),
    "ranking": dict.fromkeys(("outcome", "model_calls", "tools_offered", "steps", "order", "reasons", "photo_checks",
                              "photo_scores", "pictures_found", "skipped", "photo_comparison", "photos_kept"))
    | {"tool_calls": frozenset({"tool", "outcome", "ms"})},
    "presentation": dict.fromkeys(("code", "presented", "considered", "ruled_out", "contradicted", "shared_hypotheses")),
    "agent_question": dict.fromkeys(("action", "field", "question")),
    "goals": dict.fromkeys(("outcome", "model_calls", "event", "stop"))
    | {"steps": frozenset({"tool", "outcome", "result", "provider", "search", "reason"})},
    "review": dict.fromkeys(("outcome", "model_calls", "steps", "selected_by"))
    | {"decision": dict.fromkeys(("action", "option", "plan", "field"))},
}


def build_log(graph, chat_id: str, results: list[dict], settings: dict | None = None,
              usage: dict | None = None) -> dict[str, Any]:
    config = {"configurable": {"thread_id": chat_id}}
    snapshots = list(reversed(list(graph.get_state_history(config))))  # oldest first
    turns: list[dict] = []
    for before, after in pairwise(snapshots):
        if not before.next:  # the end of a run -> the next run's input: not a step
            continue
        node = ", ".join(before.next)
        new_messages = _new_messages(before.values.get("messages", []), after.values.get("messages", []))
        if node == START or not turns:
            # The version this turn ran with (saved with its checkpoints; None: a turn from before the versions).
            turns.append({"at": after.created_at, "prompt_version": (after.metadata or {}).get("prompt_version"),
                          "customer": None, "steps": [], "replies": []})
        turn = turns[-1]
        if node == START:
            turn["customer"] = next((_text(m) for m in new_messages if isinstance(m, HumanMessage)), None)
            if before.values.get("phase") is None and not new_messages:
                turn["customer"] = "(new chat)"
        changes = _changes(before.values, after.values)
        if node != START or changes:
            turn["steps"].append({"node": node, **({"changes": changes} if changes else {})})
        turn["replies"] += [_text(m) for m in new_messages if isinstance(m, AIMessage)]
    final = snapshots[-1].values if snapshots else {}
    return redact_obj({
        "format": FORMAT,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Our own data only (Numista's terms): customer text, analysis, criteria, LLM identifications, "
                "query parameters and hit counts, N# with links, local scores. Catalog texts are not included; "
                "open the N# links to see the items.",
        "chat": {"id": chat_id, "kind": final.get("item_kind"), "method": final.get("method"),
                 "phase": final.get("phase"), "steps": len(snapshots)},
        "settings": (settings or {}) | {
            "prompt_version": prompts.version(),  # active now; each turn has its own
            "min_specificity_to_search": graph_state.MIN_SPECIFICITY_TO_SEARCH,
            "max_clarification_rounds": graph_state.MAX_CLARIFICATION_ROUNDS,
            "max_results_shown": graph_state.MAX_RESULTS_SHOWN,
            "agreement_threshold": compare.AGREEMENT_THRESHOLD,
            "numista_catalogues": numista.CATALOGUES,
            "numista_max_issuers": numista.MAX_ISSUERS_PER_SEARCH,
            "short_term_memory_seconds": DEFAULT_TTL_SECONDS,
        },
        "langsmith": _langsmith(chat_id),
        "customer": CUSTOMER,
        "usage": usage or {},
        "failures": failures.of_chat(chat_id),  # sanitized: route and exception type only
        "turns": turns,
        "results": [{k: r.get(k) for k in RESULT_FIELDS} for r in results],
        "final_state": {k: _shape(k, final[k]) for k in STATE_FIELDS if k in final},
    })


def _langsmith(chat_id: str) -> dict | None:
    """Where this chat's traces are, when tracing is on: the agent environment (LANGSMITH_AGENT_ID and
    LANGSMITH_AGENT_ENVIRONMENT), or a project when no agent is set; the thread is the chat."""
    if os.environ.get("LANGSMITH_TRACING", "").lower() != "true":
        return None
    agent, environment = os.environ.get("LANGSMITH_AGENT_ID"), os.environ.get("LANGSMITH_AGENT_ENVIRONMENT")
    where = ({"agent_id": agent, "agent_environment": environment} if agent or environment
             else {"project": os.environ.get("LANGSMITH_PROJECT", "default")})
    return where | {"thread_id": chat_id}


def to_json(log: dict) -> str:
    return json.dumps(log, ensure_ascii=False, indent=2, default=_default)


def _new_messages(old: list[BaseMessage], new: list[BaseMessage]) -> list[BaseMessage]:
    seen = {m.id for m in old}
    return [m for m in new if m.id not in seen]


def _text(message: BaseMessage) -> str:
    return str(message.content)  # as saved: our own words (results as N#, number, our identification)


def _changes(old: dict, new: dict) -> dict:
    return {k: _shape(k, new[k]) for k in STATE_FIELDS if k in new and old.get(k) != new[k]}


def _shape(key: str, value: Any) -> Any:
    """An allowlisted field in its export shape: ids and counts instead of lists of records."""
    value = _drop(value)
    if key in NESTED:
        return _allow(value, NESTED[key])
    if key == "draft" and isinstance(value, dict):
        return {k: _shape(k, value[k]) for k in ("results", "overview") if k in value}
    if key == "results" and isinstance(value, list):
        return [{k: _ref_value(k, r[k]) for k in REF_FIELDS if k in r} for r in value if isinstance(r, dict)]
    if key == "catalog_hits" and isinstance(value, list):
        found_by: dict[str, int] = {}
        for hit in value:
            found_by[hit.get("found_by", "")] = found_by.get(hit.get("found_by", ""), 0) + 1
        return {"count": len(value), "found_by": found_by}
    if key == "considered" and isinstance(value, list):
        return {"count": len(value)}
    if key == "searched_pages" and isinstance(value, dict):
        return {"requests": len(value), "hits": sum(len(v) for v in value.values())}
    if key == "searched_keys" and isinstance(value, list):
        return {"count": len(value)}
    return value


def _ref_value(key: str, value: Any) -> Any:
    """A result's pictures and museum records, short: where each came from (open data, never Numista's)."""
    if key == "pictures" and isinstance(value, list):
        return [f"{p.get('source') or 'commons'} ({p.get('check') or 'unchecked'})" for p in value
                if isinstance(p, dict)]
    if key == "open_sources" and isinstance(value, list):
        return [{"source": f.get("source"), "url": f.get("url"),
                 "facts": [n for n in ("years", "material", "dimensions", "notes") if f.get(n)]}
                for f in value if isinstance(f, dict)]
    return value


def _allow(value: Any, allowed: dict | frozenset | None) -> Any:
    """Only the allowlisted keys of a dict (recursively: a dict of allowed sub-keys, or a set of item keys for a
    list of dicts); None: the value as it is (a number, a list of codes)."""
    if allowed is None:
        return value
    if isinstance(value, list):
        return [_allow(v, allowed) for v in value]
    if not isinstance(value, dict):
        return value
    if isinstance(allowed, frozenset):
        return {k: v for k, v in value.items() if k in allowed}
    return {k: _allow(v, allowed[k]) for k, v in value.items() if k in allowed}


def _drop(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _drop(v) for k, v in value.items() if k not in DROPPED_KEYS}
    if isinstance(value, list):
        return [_drop(v) for v in value]
    return value


def _default(value):
    if isinstance(value, datetime):
        return value.isoformat(timespec="seconds")
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return str(value)


def main(argv: list[str]) -> int:
    from app import create_app

    if len(argv) != 1:
        print("usage: python -m app.agent.devlog <chat id>")
        return 2
    app = create_app()
    service = app.extensions.get("chat_service")
    if service is None:
        print("the chat service is not configured")
        return 1
    print(to_json(service.developer_log(argv[0])))
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
