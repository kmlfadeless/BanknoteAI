"""Sanitized failure records per chat, for the developer log: when, where (route), and the exception's type. Never
the exception message, arguments or traceback (those may carry request data or credentials; the server log keeps a
redacted traceback). In memory, bounded: a restart forgets them."""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from datetime import UTC, datetime

MAX_CHATS = 500
PER_CHAT = 20

_lock = threading.Lock()
_by_chat: OrderedDict[str, deque] = OrderedDict()


def record(chat_id: str | None, route: str, error: BaseException) -> None:
    if not chat_id:
        return
    entry = {"at": datetime.now(UTC).isoformat(timespec="seconds"), "route": route,
             "error_type": type(error).__name__, "status": "failed"}
    with _lock:
        _by_chat.setdefault(chat_id, deque(maxlen=PER_CHAT)).append(entry)
        _by_chat.move_to_end(chat_id)
        while len(_by_chat) > MAX_CHATS:
            _by_chat.popitem(last=False)


def of_chat(chat_id: str) -> list[dict]:
    with _lock:
        return list(_by_chat.get(chat_id, ()))
