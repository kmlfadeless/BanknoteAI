"""Developer log of one chat: what every step of the graph did, so a chat can be handed over for analysis
("why did it ask that?", "why was the right note ranked third?").

Built from the chat's saved graph steps (the checkpointer) and its saved results. Both hold only our own data:
the customer's words, the analyzer's reading, the criteria, the place finder's countries, our LLM identifications,
our query parameters and hit counts, N# with links, local scores and their reasons. No Numista data (titles,
descriptions, mintages): it is never in the state, so it cannot get into the log (Numista's terms).

Only for developers (DEVELOPER_EMAILS). From the command line, inside the app container:
    python -m app.agent.devlog <chat id> > chat-log.json
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.agent import compare, numista, state as graph_state
from app.agent.memory import DEFAULT_TTL_SECONDS

FORMAT = "banknoteai-chat-log/1"
START = "__start__"


def build_log(graph, chat_id: str, results: list[dict], settings: dict | None = None) -> dict[str, Any]:
    config = {"configurable": {"thread_id": chat_id}}
    snapshots = list(reversed(list(graph.get_state_history(config))))  # oldest first
    turns: list[dict] = []
    for before, after in zip(snapshots, snapshots[1:]):
        if not before.next:  # the end of a run -> the next run's input: not a step
            continue
        node = ", ".join(before.next)
        new_messages = _new_messages(before.values.get("messages", []), after.values.get("messages", []))
        if node == START or not turns:
            turns.append({"at": after.created_at, "customer": None, "steps": [], "replies": []})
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
    return {
        "format": FORMAT,
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "note": "Our own data only (Numista's terms): customer text, analysis, criteria, LLM identifications, "
                "query parameters and hit counts, N# with links, local scores. Catalog texts are not included; "
                "open the N# links to see the items.",
        "chat": {"id": chat_id, "kind": final.get("item_kind"), "method": final.get("method"),
                 "phase": final.get("phase"), "steps": len(snapshots)},
        "settings": (settings or {}) | {
            "min_specificity_to_search": graph_state.MIN_SPECIFICITY_TO_SEARCH,
            "max_clarification_rounds": graph_state.MAX_CLARIFICATION_ROUNDS,
            "max_results_shown": graph_state.MAX_RESULTS_SHOWN,
            "agreement_threshold": compare.AGREEMENT_THRESHOLD,
            "agreement_weight": compare.AGREEMENT_WEIGHT,
            "numista_catalogues": numista.CATALOGUES,
            "numista_max_issuers": numista.MAX_ISSUERS_PER_SEARCH,
            "short_term_memory_seconds": DEFAULT_TTL_SECONDS,
        },
        "langsmith": ({"project": os.environ.get("LANGSMITH_PROJECT", "default"), "thread_id": chat_id}
                      if os.environ.get("LANGSMITH_TRACING", "").lower() == "true" else None),
        "turns": turns,
        "results": results,
        "final_state": {k: v for k, v in final.items() if k != "messages"},
    }


def to_json(log: dict) -> str:
    return json.dumps(log, ensure_ascii=False, indent=2, default=_default)


def _new_messages(old: list[BaseMessage], new: list[BaseMessage]) -> list[BaseMessage]:
    seen = {m.id for m in old}
    return [m for m in new if m.id not in seen]


def _text(message: BaseMessage) -> str:
    return str(message.content)  # as saved: our own words (results as N#, number, our identification)


def _changes(old: dict, new: dict) -> dict:
    return {k: v for k, v in new.items() if k != "messages" and old.get(k) != v}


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
