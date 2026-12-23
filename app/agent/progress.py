"""What the assistant is doing right now, for the waiting animation in the chat.

A LangGraph callback (`Tracker.handler`) notes each graph node as it starts, and when it ends what it found, in
counts ("Found 12 banknotes in the Numista catalog"); the page asks `GET /api/chat/<id>/progress` about once a second
while its request runs and shows the steps in the customer's words. Only step texts and counts are kept (no customer
or catalog data), in this process, while the run lasts.
"""

from __future__ import annotations

import threading
import time

from langchain_core.callbacks import BaseCallbackHandler

# Graph node -> what the customer reads ({kind}: banknote / coin). Nodes not listed are quick, or say nothing new.
STEPS = {
    "analyze_input": "Reading your message",
    "merge_criteria": "Noting the details",
    "set_period": "Noting the period",
    "identify_item": "Working out which {kind} it could be",
    "read_photos": "Reading your photos",
    "settle_photos": "Putting your photos and your answer together",
    "search_catalog": "Searching the Numista catalog",
    "compare_results": "Comparing them with your description",
    "name_items": "Getting more details about them",
    "find_pictures": "Fetching pictures and comparing them with the catalog's",
    "name_currency": "Looking up the currency and its {kind}s",
    "browse_currency": "Getting the currency's {kind}s from Numista",
    "present_results": "Preparing the list",
    "present_overview": "Preparing the list",
    "ask_clarification": "Thinking of a question for you",
    "ask_more_details": "Thinking of a question for you",
    "answer_question": "Thinking about your question",
    "mark_mine": "Updating your Found list",
}


def _count(n: int, kind: str) -> str:
    return f"{n} {kind}" + ("" if n == 1 else "s")


def _result(node: str, out: dict, kind: str) -> str | None:
    """What a finished step found, in counts only; None: the step's own text stays."""
    if node == "identify_item" and out.get("identifications"):
        return f"Our expert has {_count(len(out['identifications']), 'possible ' + kind)} in mind"
    if node == "search_catalog" and "catalog_hits" in out:
        hits = len(out["catalog_hits"])
        return f"Found {_count(hits, kind)} in the Numista catalog" if hits else "Nothing found in the Numista catalog"
    listed = (out.get("draft") or {}).get("results")
    if node == "compare_results" and listed:
        n = len(listed)
        return f"{_count(n, kind)} fit{'s' if n == 1 else ''} your description"
    if node == "browse_currency" and out.get("catalog_hits"):
        return f"Found {_count(len(out['catalog_hits']), kind)} of this currency in the Numista catalog"
    if node == "find_pictures" and listed:
        refs = listed
        with_pictures = sum(1 for r in refs if r.get("pictures"))
        if not with_pictures:
            return "Pictures: the catalog's only"
        return f"Pictures found for {with_pictures} of {_count(len(refs), kind)}"
    return None


class Tracker:
    def __init__(self, clock=time.monotonic):
        self._runs: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._clock = clock

    def start(self, chat_id: str, kind: str | None) -> None:
        with self._lock:
            self._runs[chat_id] = {"kind": kind or "item", "steps": [], "started": self._clock()}

    def finish(self, chat_id: str) -> None:
        with self._lock:
            self._runs.pop(chat_id, None)

    def note(self, chat_id: str, node: str) -> None:
        with self._lock:
            run = self._runs.get(chat_id)
            if run is None or node not in STEPS:
                return
            text = STEPS[node].format(kind=run["kind"])
            if not run["steps"] or run["steps"][-1] != text:
                run["steps"].append(text)
                run["node"] = node

    def finished(self, chat_id: str, node: str, out: object) -> None:
        """A step ended: its text becomes what it found ("Found 12 banknotes in the Numista catalog")."""
        with self._lock:
            run = self._runs.get(chat_id)
            if run is None or run.get("node") != node or not isinstance(out, dict):
                return
            try:
                text = _result(node, out, run["kind"])
            except (TypeError, KeyError, AttributeError):
                text = None
            if text:
                run["steps"][-1] = text

    def of(self, chat_id: str) -> dict:
        """{"running": bool, "steps": [done..., current], "seconds": since the start}."""
        with self._lock:
            run = self._runs.get(chat_id)
            if run is None:
                return {"running": False, "steps": [], "seconds": 0}
            return {"running": True, "steps": list(run["steps"]), "seconds": round(self._clock() - run["started"])}

    def handler(self, chat_id: str) -> BaseCallbackHandler:
        tracker = self

        class NodeSteps(BaseCallbackHandler):
            def __init__(self):
                self.nodes = {}  # run id -> node

            def on_chain_start(self, serialized, inputs, **kwargs):
                node = (kwargs.get("metadata") or {}).get("langgraph_node")
                if node and kwargs.get("name") == node:
                    self.nodes[kwargs.get("run_id")] = node
                    tracker.note(chat_id, node)

            def on_chain_end(self, outputs, **kwargs):
                node = self.nodes.pop(kwargs.get("run_id"), None)
                if node:
                    tracker.finished(chat_id, node, outputs)

        return NodeSteps()
