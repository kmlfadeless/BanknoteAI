"""The customer's own photos, kept only when they switched "Save my photos" on (Search settings; off by default).

What is kept: the photo as it was sent to the vision model (app/agent/vision.py `prepare`): at most 1280 px a side,
re-encoded as JPEG, without EXIF or location. Only its owner sees it (in the chat where it was sent), and it is
deleted with that chat (also when the chat's items stay in Found). Never sent to any other service.
PostgreSQL: table chat_photos; otherwise memory.
"""

from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass

PREFERENCE = "store_photos"  # models.Preferences key: "1" saves, anything else does not


@dataclass(frozen=True)
class StoredPhoto:
    id: str
    chat_id: str
    user_id: str
    jpeg: bytes


def new_id() -> str:
    return f"ph_{secrets.token_urlsafe(12)}"


class InMemoryPhotoStore:
    def __init__(self) -> None:
        self._photos: dict[str, StoredPhoto] = {}
        self._lock = threading.Lock()

    def save(self, photo: StoredPhoto) -> None:
        with self._lock:
            self._photos[photo.id] = photo

    def get(self, user_id: str, chat_id: str, photo_id: str) -> bytes | None:
        with self._lock:
            photo = self._photos.get(photo_id)
        return photo.jpeg if photo and photo.user_id == user_id and photo.chat_id == chat_id else None

    def delete_chat(self, chat_id: str) -> None:
        with self._lock:
            for photo_id in [k for k, p in self._photos.items() if p.chat_id == chat_id]:
                del self._photos[photo_id]


class PostgresPhotoStore:
    def __init__(self, pool) -> None:
        self._pool = pool

    def save(self, photo: StoredPhoto) -> None:
        with self._pool.connection() as conn:
            conn.execute("INSERT INTO chat_photos (id, chat_id, user_id, jpeg) VALUES (%s, %s, %s, %s)",
                         (photo.id, photo.chat_id, photo.user_id, photo.jpeg))

    def get(self, user_id: str, chat_id: str, photo_id: str) -> bytes | None:
        with self._pool.connection() as conn:
            row = conn.execute("SELECT jpeg FROM chat_photos WHERE id = %s AND chat_id = %s AND user_id = %s",
                               (photo_id, chat_id, user_id)).fetchone()
        return bytes(row["jpeg"]) if row else None

    def delete_chat(self, chat_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM chat_photos WHERE chat_id = %s", (chat_id,))
