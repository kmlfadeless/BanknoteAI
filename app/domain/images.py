"""Identification from the customer's photos: interfaces and the disabled implementation (recognition is OFF).

Prepared now, switched on later (ENABLE_IMAGE_RECOGNITION, ENABLE_OCR; both false by default). Nothing here reads
pixels, calls a vision model or adds an image dependency. Customer photos are separate from the Wikimedia Commons
illustrations of results (app/agent/pictures.py).

Design for the later implementation (docs/images.md):
- Input: description, photo, or both; one or two images, each side "obverse", "reverse" or "unknown" (the customer
  may swap them: the analyzer reports which side it sees, and the customer can correct it).
- Limits: JPEG / PNG / WebP only, at most 8 MB and 24 megapixels per image, at most 2 images per message.
- Storage: bytes only in a temporary store outside graph state, PostgreSQL, logs, traces and prompts; the graph sees
  an opaque reference ("img_<random>") that expires with the chat's short-term memory (1 hour) and is deleted after
  analysis. No base64 in state or prompts by default.
- Cost: a separate vision budget per message (calls and pixels), like the catalog budget.
- Output: `ImageAnalysisResult` with every reading as an observation with its source and confidence; merged with
  the customer's words and local rules into the same search criteria (app/domain/observations.py), conflicts kept.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Literal, Protocol

Side = Literal["obverse", "reverse", "unknown"]
ALLOWED_TYPES = ("image/jpeg", "image/png", "image/webp")
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
MAX_IMAGES = 2


class ImageUnavailable(RuntimeError):
    """Photo identification is not available (switched off, or the analyzer failed)."""

    def __init__(self, reason: str = "disabled", message: str = "Identification by photo is coming soon.") -> None:
        super().__init__(message)
        self.reason, self.message = reason, message


@dataclass(frozen=True)
class ImageInput:
    """A customer's photo as the agent sees it: an opaque, expiring reference, never the bytes."""

    ref: str  # "img_<random>": key of a temporary store
    side: Side = "unknown"
    media_type: str = "image/jpeg"
    size_bytes: int = 0
    width: int = 0
    height: int = 0

    @staticmethod
    def new_ref() -> str:
        return f"img_{secrets.token_urlsafe(12)}"

    def problems(self) -> list[str]:
        out = []
        if self.media_type not in ALLOWED_TYPES:
            out.append("only JPEG, PNG or WebP")
        if self.size_bytes > MAX_BYTES:
            out.append("larger than 8 MB")
        if self.width * self.height > MAX_PIXELS:
            out.append("more than 24 megapixels")
        return out


@dataclass
class Reading:
    """One thing read from a photo, with how sure the analyzer is (0..1)."""

    field: Literal["country", "denomination", "currency", "year", "text", "color", "feature", "side", "issuer"]
    value: str
    confidence: float
    side: Side = "unknown"


@dataclass
class ImageAnalysisResult:
    readings: list[Reading] = field(default_factory=list)
    ocr_text: list[str] = field(default_factory=list)
    sides_seen: dict[str, Side] = field(default_factory=dict)  # image ref -> side the analyzer sees
    uncertainty: str = ""  # e.g. "blurred", "only one side"
    provenance: str = ""  # which analyzer and model version produced it


class ImageAnalyzer(Protocol):
    name: str

    def available(self) -> bool: ...

    def analyze(self, images: list[ImageInput]) -> ImageAnalysisResult: ...


class OcrEngine(Protocol):
    def read(self, image: ImageInput) -> list[str]: ...


class DisabledImageAnalyzer:
    """The shipped analyzer: always unavailable, never reads anything, never pretends to."""

    name = "disabled"

    def available(self) -> bool:
        return False

    def analyze(self, images: list[ImageInput]) -> ImageAnalysisResult:
        raise ImageUnavailable()


def analyzer_for(enable_recognition: bool, enable_ocr: bool, model=None):
    """The analyzer for this deployment: the vision model (app/agent/vision.py) when recognition is on and a model
    is given; otherwise the disabled one (the "By photo" button is then not offered). OCR has no engine of its own:
    the vision model reads the printed text."""
    if enable_recognition and model is not None:
        from app.agent.vision import VisionAnalyzer

        return VisionAnalyzer(model)
    return DisabledImageAnalyzer()
