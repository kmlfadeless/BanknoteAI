"""Customer photos: the upload limits, the one way pictures are re-encoded, and the analyzer interface. The analyzer of the app is the vision model
(app/agent/vision.py `VisionAnalyzer`); `DisabledImageAnalyzer` is the stand-in when there is none (tests), and then
photos are not offered. Customer photos are separate from the open-licence illustrations of results
(app/agent/pictures.py)."""

from __future__ import annotations

import io
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

from PIL import Image

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
MAX_HEAVY_PIXELS = 12_000_000  # WebP (its decoder holds four copies of the picture) and CMYK (print) JPEGs
MAX_IMAGES = 2
MAX_UPLOAD = MAX_IMAGES * MAX_BYTES + 256 * 1024  # a whole request: both photos and the form around them
# Every photo and downloaded picture is decoded in this one thread, one at a time: 24 megapixels take about 100 MB, and
# the server has 512 MB for all its requests (docs/operations.md, "Memory"). One thread and not a lock: the C library
# keeps freed picture memory per thread, so eight request threads would hold on to eight pictures' worth.
_DECODER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode")


def decode[T](work: Callable[[], T]) -> T:
    """Runs work (which decodes a picture) in the decoder thread and returns its result, or raises its error. Never
    call it from inside such work."""
    return _DECODER.submit(work).result()


def shrink(image: Image.Image, side: int) -> None:
    """At most `side` pixels a side, in place and before anything else is done with the pixels: a JPEG is decoded at a
    smaller scale. The scale is asked for in the picture's own proportions (`thumbnail` alone asks for a square, which a
    landscape photo cannot give, and then decodes every pixel)."""
    scale = max(image.size) / side
    if scale > 1:
        image.draft(None, (round(2 * image.width / scale), round(2 * image.height / scale)))
    image.thumbnail((side, side))


def reduced_jpeg(image: Image.Image, side: int, quality: int) -> bytes:
    """The picture as a JPEG of at most `side` pixels a side, with its pixels only. Pillow's JPEG writer takes the
    comment from `image.info` by itself, so the metadata is dropped before writing. `image` itself is shrunk."""
    shrink(image, side)
    clean = image.convert("RGB")
    clean.info = {}
    out = io.BytesIO()
    clean.save(out, "JPEG", quality=quality)
    return out.getvalue()


class ImageAnalyzer(Protocol):
    name: str

    def available(self) -> bool: ...

    def read(self, photo_b64: str, kind: str, config: dict | None = None) -> Any: ...  # vision.PhotoReading


class DisabledImageAnalyzer:
    """No analyzer: never reads anything, never pretends to."""

    name = "disabled"

    def available(self) -> bool:
        return False

    def read(self, photo_b64: str, kind: str, config: dict | None = None) -> Any:
        raise RuntimeError("no image analyzer")
