"""The customer's own photos, kept only when they switched "Save my photos" on (Search settings; off by default).

What is kept: the photo as it was sent to the vision model (app/agent/vision.py `prepare`): at most 1280 px a side,
re-encoded as JPEG, without EXIF, location or comments. Only its owner sees it (in the chat where it was sent, and on the
"My photos" page, where it can be removed), and it is deleted with that chat (also when the chat's items stay in
Found). Never sent to any other service. PostgreSQL: table chat_photos; otherwise memory.
"""

from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime

from app.domain.images import decode, reduced_jpeg

PREFERENCE = "store_photos"  # models.Preferences key: "1" saves, anything else does not
THUMB_SIDE = 320  # the "My photos" grid shows this small version, made from the saved photo when asked


@dataclass(frozen=True)
class StoredPhoto:
    id: str
    chat_id: str
    user_id: str
    jpeg: bytes
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


def thumbnail(jpeg: bytes, side: int = THUMB_SIDE) -> bytes:
    """A small JPEG of a saved photo (at most `side` px on its longest side), made in memory, never stored."""
    import io

    from PIL import Image

    return decode(lambda: reduced_jpeg(Image.open(io.BytesIO(jpeg)), side, quality=80))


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

    def of_user(self, user_id: str, offset: int = 0, limit: int | None = None) -> list[dict]:
        """The customer's photos, newest first (ties by id), without their bytes; offset/limit: one page."""
        with self._lock:
            photos = [p for p in self._photos.values() if p.user_id == user_id]
        photos.sort(key=lambda p: (-p.created_at.timestamp(), p.id))
        photos = photos[offset:None if limit is None else offset + limit]
        return [{"id": p.id, "chat_id": p.chat_id, "created_at": p.created_at} for p in photos]

    def count_of_user(self, user_id: str) -> int:
        with self._lock:
            return sum(1 for p in self._photos.values() if p.user_id == user_id)

    def ids_of_chat(self, chat_id: str) -> set[str]:
        with self._lock:
            return {k for k, p in self._photos.items() if p.chat_id == chat_id}

    def delete(self, user_id: str, photo_id: str) -> bool:
        with self._lock:
            photo = self._photos.get(photo_id)
            if photo is None or photo.user_id != user_id:
                return False
            del self._photos[photo_id]
            return True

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

    def of_user(self, user_id: str, offset: int = 0, limit: int | None = None) -> list[dict]:
        with self._pool.connection() as conn:
            return conn.execute("SELECT id, chat_id, created_at FROM chat_photos WHERE user_id = %s "
                                "ORDER BY created_at DESC, id OFFSET %s LIMIT %s", (user_id, offset, limit)).fetchall()

    def count_of_user(self, user_id: str) -> int:
        with self._pool.connection() as conn:
            return conn.execute("SELECT count(*) AS n FROM chat_photos WHERE user_id = %s",
                                (user_id,)).fetchone()["n"]

    def ids_of_chat(self, chat_id: str) -> set[str]:
        with self._pool.connection() as conn:
            rows = conn.execute("SELECT id FROM chat_photos WHERE chat_id = %s", (chat_id,)).fetchall()
        return {r["id"] for r in rows}

    def delete(self, user_id: str, photo_id: str) -> bool:
        with self._pool.connection() as conn:
            return conn.execute("DELETE FROM chat_photos WHERE id = %s AND user_id = %s",
                                (photo_id, user_id)).rowcount > 0

    def delete_chat(self, chat_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM chat_photos WHERE chat_id = %s", (chat_id,))


PhotoStore = InMemoryPhotoStore | PostgresPhotoStore
