"""Customer photos: the upload limits and the analyzer interface. The analyzer of the app is the vision model
(app/agent/vision.py `VisionAnalyzer`); `DisabledImageAnalyzer` is the stand-in when there is none (tests), and then
the "By photo" button is not offered. Customer photos are separate from the open-licence illustrations of results
(app/agent/pictures.py)."""

from __future__ import annotations

from typing import Protocol

MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
MAX_IMAGES = 2


class ImageAnalyzer(Protocol):
    name: str

    def available(self) -> bool: ...


class DisabledImageAnalyzer:
    """No analyzer: never reads anything, never pretends to."""

    name = "disabled"

    def available(self) -> bool:
        return False
