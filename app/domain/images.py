"""Customer photos: the upload limits, the one way pictures are re-encoded, and the analyzer interface. The analyzer of the app is the vision model
(app/agent/vision.py `VisionAnalyzer`); `DisabledImageAnalyzer` is the stand-in when there is none (tests), and then
the "By photo" button is not offered. Customer photos are separate from the open-licence illustrations of results
(app/agent/pictures.py)."""

from __future__ import annotations

import io
from typing import Protocol

from PIL import Image

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
MAX_IMAGES = 2


def reduced_jpeg(image: Image.Image, side: int, quality: int) -> bytes:
    """The picture as a JPEG of at most `side` pixels a side, with its pixels only. Pillow's JPEG writer takes the
    comment from `image.info` by itself, so the metadata is dropped before writing. `image` itself is shrunk."""
    image.thumbnail((side, side))  # before converting: a JPEG is then decoded at a smaller scale
    clean = image.convert("RGB")
    clean.info = {}
    out = io.BytesIO()
    clean.save(out, "JPEG", quality=quality)
    return out.getvalue()


class ImageAnalyzer(Protocol):
    name: str

    def available(self) -> bool: ...


class DisabledImageAnalyzer:
    """No analyzer: never reads anything, never pretends to."""

    name = "disabled"

    def available(self) -> bool:
        return False
