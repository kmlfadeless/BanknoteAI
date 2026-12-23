"""Chats per customer: owner, title, phase, criteria and messages. PostgreSQL in the app (app/db.py); this in-memory
version is for tests and for running without a database.

A deleted chat loses its messages and state. If the customer keeps its items in Found, a stub of the chat stays
(owner, kind, title, deleted_at) so the Found entry still has a name; it goes once nothing of it is left in Found."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from typing import Protocol

TITLE_LENGTH = 60


def make_title(text: str) -> str:
    """The chat's name in the list: the customer's first description, shortened at a word boundary."""
    text = " ".join(text.split())
    if len(text) <= TITLE_LENGTH:
        return text
    return text[:TITLE_LENGTH].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


class ChatStore(Protocol):
    def remember_user(self, user_id: str, name: str | None, email: str | None) -> None: ...

    def account_since(self, user_id: str) -> str | None:
        """When the account was made (ISO 8601), None if there is none (removed, or never signed in)."""

    def create(self, chat_id: str, user_id: str) -> None:
        """A new chat of an existing account."""

    def owner(self, chat_id: str) -> str | None:
        """The owner of a chat that is not deleted."""

    def record(self, chat_id: str, state: dict, messages: list[tuple[str, str]], title: str | None = None) -> None:
        """After every run: the chat's phase, kind, method and criteria, and the new messages (role, text). The title
        is only set once (the first description)."""

    def chats_of(self, user_id: str, limit: int | None = None, before: tuple | None = None) -> list[dict]:
        """The customer's chats (not deleted), last active first (ties by id, so the order is stable): id, title,
        item_kind, phase, updated_at. limit: at most that many; before: (updated_at, id) of the last chat already
        shown, for the next page (a cursor: chats moving to the top meanwhile are neither repeated nor skipped)."""

    def unused(self, user_id: str) -> str | None:
        """A chat that has not started yet (banknote or coin not chosen): "New chat" opens it instead of another."""

    def titles(self, user_id: str) -> dict[str, dict]:
        """Every chat of the customer, deleted ones included: {id: {"title", "item_kind", "deleted"}}."""

    def delete(self, chat_id: str, keep_stub: bool) -> None:
        """Deletes the chat with its messages; with keep_stub only the stub stays (its items are kept in Found)."""

    def forget_user(self, user_id: str) -> None:
        """Forgets the account (name, email)."""


class InMemoryChatStore:
    def __init__(self) -> None:
        self.users: dict[str, dict] = {}
        self.chats: dict[str, dict] = {}
        self.messages: dict[str, list[tuple[str, str]]] = {}
        self._lock = threading.Lock()

    def remember_user(self, user_id: str, name: str | None, email: str | None) -> None:
        with self._lock:
            since = self.users.get(user_id, {}).get("since") or datetime.now(UTC).isoformat()
            self.users[user_id] = {"name": name, "email": email, "since": since}

    def account_since(self, user_id: str) -> str | None:
        with self._lock:
            return self.users.get(user_id, {}).get("since")

    def create(self, chat_id: str, user_id: str) -> None:
        with self._lock:
            now = datetime.now(UTC)
            self.chats[chat_id] = {"id": chat_id, "user_id": user_id, "phase": "choose_kind", "title": None,
                                   "item_kind": None, "created_at": now, "updated_at": now, "deleted_at": None}
            self.messages[chat_id] = []

    def owner(self, chat_id: str) -> str | None:
        with self._lock:
            chat = self.chats.get(chat_id) or {}
            return None if chat.get("deleted_at") else chat.get("user_id")

    def record(self, chat_id: str, state: dict, messages: list[tuple[str, str]], title: str | None = None) -> None:
        with self._lock:
            chat = self.chats[chat_id]
            chat |= {k: state.get(k) for k in ("item_kind", "method", "phase", "criteria")}
            chat["title"] = chat["title"] or title
            chat["updated_at"] = datetime.now(UTC)
            self.messages[chat_id] += messages

    def chats_of(self, user_id: str, limit: int | None = None, before: tuple | None = None) -> list[dict]:
        with self._lock:
            chats = [c for c in self.chats.values() if c["user_id"] == user_id and not c["deleted_at"]]
        chats.sort(key=lambda c: (c["updated_at"], c["id"]), reverse=True)
        if before is not None:
            chats = [c for c in chats if (c["updated_at"], c["id"]) < before]
        return [{k: c[k] for k in ("id", "title", "item_kind", "phase", "updated_at")} for c in chats[:limit]]

    def unused(self, user_id: str) -> str | None:
        return next((c["id"] for c in self.chats_of(user_id) if c["phase"] == "choose_kind"), None)

    def titles(self, user_id: str) -> dict[str, dict]:
        with self._lock:
            return {c["id"]: {"title": c["title"], "item_kind": c["item_kind"], "deleted": bool(c["deleted_at"])}
                    for c in self.chats.values() if c["user_id"] == user_id}

    def forget_user(self, user_id: str) -> None:
        with self._lock:
            self.users.pop(user_id, None)

    def delete(self, chat_id: str, keep_stub: bool) -> None:
        with self._lock:
            self.messages.pop(chat_id, None)
            if keep_stub:
                self.chats[chat_id] |= {"deleted_at": datetime.now(UTC), "criteria": {}, "phase": "deleted"}
            else:
                self.chats.pop(chat_id, None)
