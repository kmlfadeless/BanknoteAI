"""Search results per chat, and the customer's Found list built from them.

Every result shown in a chat is kept, in our own data only (N#, link, list number, score, and the title, years and
description written by our LLM; never Numista data, see app/agent/schemas.py). A flag says whether it is part of
the chat's current outcome:

* visible: the items the customer chose; or, if nothing was chosen, the latest list shown ("you can stop here: the
  list is saved in your Found list");
* invisible: earlier (broader) lists, the items not chosen, and items the customer rejected ("not this one").

The Found list shows only visible results. The chat itself still shows all of its results.
PostgreSQL in the app (app/db.py); this in-memory version is for tests and for running without a database.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Protocol

from pydantic import BaseModel, Field

from app.agent.schemas import FoundEntry, FoundItem, ItemKind, OpenSourceFact, Picture, ResultRef


class StoredResult(BaseModel):
    """One row of the results table."""

    chat_id: str
    user_id: str
    kind: ItemKind
    search_no: int  # 1, 2, ... per chat: every new list shown
    number: int  # its number in that list
    item_id: str
    numista_id: str  # "" for an AI suggestion without a catalog match
    url: str | None = None
    status: str = ""  # an AI suggestion's status, saved with it ("" for a catalog result)
    # Kept for older rows; new rows store neutral values: catalog-derived scores stay transient.
    score: float = 0.0
    side_mismatch: bool = False
    title: str | None = None  # our model's HYPOTHESIS (None: only the N# is known); never verified by saving
    years: str | None = None
    description: str | None = None
    pictures: list[Picture] = Field(default_factory=list)  # open licence only (never Numista's)
    open_sources: list[OpenSourceFact] = Field(default_factory=list)  # museum records (never Numista's data)
    visible: bool = False
    chosen: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def from_ref(cls, chat_id: str, user_id: str, kind: ItemKind, search_no: int, ref: ResultRef,
                 visible: bool = True) -> StoredResult:
        known = ref.identification
        shared = known is not None and ref.shared_hypothesis > 1  # one hypothesis, several records: never the same
        title = (f"Possible match for: {known.title}" if shared else known.title) if known else None  # precise name
        return cls(chat_id=chat_id, user_id=user_id, kind=kind, search_no=search_no, number=ref.number,
                   item_id=ref.id, numista_id=ref.numista_id, url=ref.url, title=title, status=saved_status(ref),
                   years=known.years() if known else None,
                   description=known.description if known and not shared else None,
                   pictures=ref.pictures, open_sources=ref.open_sources, visible=visible)

    def found_item(self) -> FoundItem:
        return FoundItem(numista_id=self.numista_id, url=self.url, item_id=self.item_id, status=self.status,
                         title=self.title, years=self.years,
                         description=self.description, pictures=self.pictures, open_sources=self.open_sources,
                         title_source="ai_hypothesis" if self.title else "")


def saved_status(ref: ResultRef) -> str:
    """What is known about an AI suggestion, saved with it (Found never shows it as more than it is)."""
    if ref.source != "ai":
        return ""
    if ref.catalog_check == "matched":
        return "AI suggestion, matched in the catalog by your check" + (
            f" (does not fit: {', '.join(ref.conflicts)})" if ref.conflicts else "")
    if ref.catalog_check == "not_found":
        return "AI suggestion, not found in the catalog"
    return "AI suggestion, not verified in the catalog"


class ResultsStore(Protocol):
    def add(self, chat_id: str, user_id: str, kind: ItemKind, refs: list[ResultRef], visible: bool = True) -> None:
        """A new list shown in the chat: saved, and it becomes the chat's visible outcome (also a currency overview's
        page: it shows in Found). visible=False ("Show the others", the results not shown at first): saved only; the
        outcome so far stays, and items become visible when the customer chooses or saves them."""

    def choose(self, chat_id: str, item_ids: list[str]) -> None:
        """The customer chose these items of the latest list: only they stay visible."""

    def save(self, chat_id: str, item_ids: list[str]) -> None:
        """The customer saved these items (thematic search): each becomes visible in its latest list; everything
        saved earlier stays."""

    def update(self, chat_id: str, ref: ResultRef) -> None:
        """A checked AI suggestion in the chat's latest list: its N#, link and status (same row, no new one)."""

    def hide(self, chat_id: str, item_ids: list[str]) -> None:
        """The customer rejected these items."""

    def of_chat(self, chat_id: str) -> list[StoredResult]: ...

    def list_for_user(self, user_id: str, offset: int = 0, limit: int | None = None) -> list[FoundEntry]:
        """The Found list: the visible results, one entry per chat, newest chat first, in a stable order. offset and
        limit count items (a page of the list); an entry holds the items of that page only."""

    def found_counts(self, user_id: str) -> dict[str, int]:
        """How many items of each chat are in Found (chat id -> count)."""

    def remove_from_found(self, user_id: str, chat_id: str, numista_id: str | None = None,
                          item_id: str | None = None) -> int:
        """The customer removed an item (by item_id or numista_id; without either, the whole entry) from Found: it
        becomes invisible.
        Returns how many of the chat's items are still in Found."""

    def set_pictures(self, chat_id: str, pictures: dict[str, list[Picture]],
                     sources: dict[str, list[OpenSourceFact]] | None = None) -> None:
        """Open-licence pictures (and museum records) found after the list was saved (lazy enrichment), for the
        chat's latest list."""

    def delete_chat(self, chat_id: str, keep_found: bool) -> None:
        """The chat is deleted: its results go, except those in Found when the customer keeps them."""


def found_entries(rows: list[StoredResult]) -> list[FoundEntry]:
    """Visible rows -> Found entries (rows ordered by chat, newest first, then by number)."""
    entries: dict[str, FoundEntry] = {}
    for row in rows:
        entry = entries.setdefault(row.chat_id, FoundEntry(chat_id=row.chat_id, user_id=row.user_id, kind=row.kind,
                                                           exact=False, items=[], created_at=row.created_at))
        entry.items.append(row.found_item())
    for entry in entries.values():
        chosen = [r for r in rows if r.chat_id == entry.chat_id and r.chosen]
        entry.exact = len(chosen) == 1 and len(entry.items) == 1
    return list(entries.values())


class InMemoryResultsStore:
    def __init__(self) -> None:
        self.rows: list[StoredResult] = []
        self._lock = threading.Lock()

    def add(self, chat_id: str, user_id: str, kind: ItemKind, refs: list[ResultRef], visible: bool = True) -> None:
        with self._lock:
            search_no = 1 + max((r.search_no for r in self.rows if r.chat_id == chat_id), default=0)
            if visible:
                self._update(chat_id, lambda r: {"visible": False, "chosen": False})
            self.rows += [StoredResult.from_ref(chat_id, user_id, kind, search_no, ref, visible) for ref in refs]

    def choose(self, chat_id: str, item_ids: list[str]) -> None:
        with self._lock:
            latest = max((r.search_no for r in self.rows if r.chat_id == chat_id), default=0)
            self._update(chat_id, lambda r: {"visible": (hit := r.search_no == latest and r.item_id in item_ids),
                                             "chosen": hit})

    def save(self, chat_id: str, item_ids: list[str]) -> None:
        with self._lock:
            latest: dict[str, int] = {}  # item id -> its last search
            for r in self.rows:
                if r.chat_id == chat_id and r.item_id in item_ids:
                    latest[r.item_id] = max(latest.get(r.item_id, 0), r.search_no)
            self._update(chat_id, lambda r: {"visible": True, "chosen": True}
                         if latest.get(r.item_id) == r.search_no else {})

    def update(self, chat_id: str, ref: ResultRef) -> None:
        with self._lock:
            latest = max((r.search_no for r in self.rows if r.chat_id == chat_id), default=0)
            self._update(chat_id, lambda r: {"numista_id": ref.numista_id, "url": ref.url,
                                             "status": saved_status(ref)}
                         if r.search_no == latest and r.item_id == ref.id else {})

    def hide(self, chat_id: str, item_ids: list[str]) -> None:
        with self._lock:
            self._update(chat_id, lambda r: {"visible": False, "chosen": False} if r.item_id in item_ids else {})

    def of_chat(self, chat_id: str) -> list[StoredResult]:
        with self._lock:
            return [r.model_copy() for r in self.rows if r.chat_id == chat_id]

    def list_for_user(self, user_id: str, offset: int = 0, limit: int | None = None) -> list[FoundEntry]:
        with self._lock:
            first_seen: dict[str, datetime] = {}
            for r in self.rows:
                first_seen.setdefault(r.chat_id, r.created_at)
            rows = [r for r in self.rows if r.user_id == user_id and r.visible]
        rows.sort(key=lambda r: (first_seen[r.chat_id], r.chat_id, -r.search_no, -r.number), reverse=True)
        return found_entries(rows[offset:None if limit is None else offset + limit])

    def found_counts(self, user_id: str) -> dict[str, int]:
        with self._lock:
            counts: dict[str, int] = {}
            for r in self.rows:
                if r.user_id == user_id and r.visible:
                    counts[r.chat_id] = counts.get(r.chat_id, 0) + 1
        return counts

    def remove_from_found(self, user_id: str, chat_id: str, numista_id: str | None = None,
                          item_id: str | None = None) -> int:
        with self._lock:
            self.rows = [r.model_copy(update={"visible": False})
                         if r.chat_id == chat_id and r.user_id == user_id and numista_id in (None, r.numista_id)
                         and item_id in (None, r.item_id) else r
                         for r in self.rows]
            return sum(1 for r in self.rows if r.chat_id == chat_id and r.visible)

    def set_pictures(self, chat_id: str, pictures: dict[str, list[Picture]],
                     sources: dict[str, list[OpenSourceFact]] | None = None) -> None:
        """Open-licence pictures (and museum records) found after the list was saved (lazy enrichment): the latest
        list of the chat."""
        sources = sources or {}
        with self._lock:
            latest = max((r.search_no for r in self.rows if r.chat_id == chat_id), default=0)
            self._update(chat_id, lambda r: (
                ({"pictures": pictures[r.item_id]} if r.item_id in pictures else {})
                | ({"open_sources": sources[r.item_id]} if r.item_id in sources else {}))
                if r.search_no == latest else {})

    def delete_chat(self, chat_id: str, keep_found: bool) -> None:
        with self._lock:
            self.rows = [r for r in self.rows if r.chat_id != chat_id or (keep_found and r.visible)]

    def _update(self, chat_id: str, change) -> None:
        self.rows = [r.model_copy(update=change(r)) if r.chat_id == chat_id else r for r in self.rows]
