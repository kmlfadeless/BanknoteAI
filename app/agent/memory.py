"""Short-term memory for catalog (Numista) data of active chats.

Numista's terms allow its data only in short-term memory, like a session: never in the database, the chat history,
a persistent cache or logs. So the data of one chat lives here, in this process only, and is dropped when the chat
has been inactive for `ttl_seconds`. A chat that comes back later shows only what was saved: the N# with its link
and our own texts; asking about an item again fetches it from Numista again.

It also saves Numista requests (the quota is small): an item fetched for a chat is not fetched again while the chat
is active.

`keep` / `recall`: other short-lived data of the chat under the same rules (this process only, dropped with the
chat): a shop search's candidates, so another result with the same search facts is checked on all of them without a
second provider request (app/agent/goal_agent.py).
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from collections.abc import Callable

from app.agent.schemas import ItemDetails

DEFAULT_TTL_SECONDS = 60 * 60  # an hour of inactivity
MAX_CHATS = 500  # bounded: the least recently used chat's data goes first
MAX_ITEMS_PER_CHAT = 300
MAX_KEPT_PER_CHAT = 20
PURGE_INTERVAL = 5 * 60  # scheduled expiry, also when nobody uses the app


class ShortTermMemory:
    def __init__(self, ttl_seconds: float = DEFAULT_TTL_SECONDS, clock: Callable[[], float] = time.monotonic) -> None:
        self._ttl = ttl_seconds
        self._clock = clock
        self._chats: dict[str, tuple[float, dict[str, ItemDetails]]] = {}
        self._absent: dict[str, set[str]] = {}  # ids the catalog answered "no such record" for (our ids only)
        self._kept: dict[str, dict[str, object]] = {}  # keep / recall: other short-lived data of the chat
        self._lock = threading.Lock()

    def put(self, chat_id: str, items: list[ItemDetails]) -> None:
        with self._lock:
            self._expire()
            _, stored = self._chats.get(chat_id, (0.0, {}))
            stored.update({item.id: item.model_copy(deep=True) for item in items})
            while len(stored) > MAX_ITEMS_PER_CHAT:  # oldest entries first (dicts keep insertion order)
                stored.pop(next(iter(stored)))
            self._chats[chat_id] = (self._clock(), stored)
            while len(self._chats) > MAX_CHATS:
                oldest = min(self._chats, key=lambda c: self._chats[c][0])
                del self._chats[oldest]

    def get(self, chat_id: str, item_id: str) -> ItemDetails | None:
        with self._lock:
            self._expire()
            if chat_id not in self._chats:
                return None
            _, stored = self._chats[chat_id]
            self._chats[chat_id] = (self._clock(), stored)  # in use: keep it
            item = stored.get(item_id)
            return item.model_copy(deep=True) if item else None

    def mark_absent(self, chat_id: str, item_id: str) -> None:
        """The catalog answered successfully that it has no such record: not asked again while the chat is active."""
        with self._lock:
            self._expire()
            seen, stored = self._chats.get(chat_id, (0.0, {}))
            self._chats[chat_id] = (self._clock(), stored)
            self._absent.setdefault(chat_id, set()).add(item_id)

    def is_absent(self, chat_id: str, item_id: str) -> bool:
        with self._lock:
            self._expire()
            return chat_id in self._chats and item_id in self._absent.get(chat_id, set())

    def keep(self, chat_id: str, key: str, value: object) -> None:
        with self._lock:
            self._expire()
            _, stored = self._chats.get(chat_id, (0.0, {}))
            self._chats[chat_id] = (self._clock(), stored)
            kept = self._kept.setdefault(chat_id, {})
            kept[key] = copy.deepcopy(value)
            while len(kept) > MAX_KEPT_PER_CHAT:
                kept.pop(next(iter(kept)))

    def recall(self, chat_id: str, key: str) -> object | None:
        with self._lock:
            self._expire()
            if chat_id not in self._chats:
                return None
            self._chats[chat_id] = (self._clock(), self._chats[chat_id][1])
            value = self._kept.get(chat_id, {}).get(key)
            return copy.deepcopy(value) if value is not None else None

    def forget(self, chat_id: str) -> None:
        with self._lock:
            self._chats.pop(chat_id, None)
            self._absent.pop(chat_id, None)
            self._kept.pop(chat_id, None)

    def purge(self) -> int:
        """Drop expired chats now; returns how many chats are kept."""
        with self._lock:
            self._expire()
            return len(self._chats)

    def stats(self) -> dict:
        """For developer diagnostics: counts only."""
        with self._lock:
            return {"chats": len(self._chats), "items": sum(len(s) for _, s in self._chats.values()),
                    "ttl_seconds": self._ttl}

    def start_janitor(self, interval: float = PURGE_INTERVAL, also: tuple[Callable[[], object], ...] = ()
                      ) -> threading.Event:
        """One daemon thread that expires data on schedule (reads by the page's polling do not keep it alive:
        only catalog actions touch it), and runs the other cleanups in `also` (the service's: photos kept for the
        picture check, expired app sign-ins, earlier days' usage counters); one failing cleanup does not stop the
        others or the thread. Returns the event that stops it."""
        stop = threading.Event()

        def run() -> None:
            while not stop.wait(interval):
                self.purge()
                for cleanup in also:
                    try:
                        cleanup()
                    except Exception:  # e.g. the database is briefly unreachable: the next round tries again
                        logging.getLogger(__name__).exception("scheduled cleanup failed")

        threading.Thread(target=run, name="short-term-memory-janitor", daemon=True).start()
        return stop

    def _expire(self) -> None:
        now = self._clock()
        for chat_id in [c for c, (seen, _) in self._chats.items() if now - seen > self._ttl]:
            del self._chats[chat_id]
        for chat_id in [c for c in self._absent if c not in self._chats]:
            del self._absent[chat_id]
        for chat_id in [c for c in self._kept if c not in self._chats]:
            del self._kept[chat_id]
