"""Does a Wikimedia Commons picture show the same note as Numista's picture of the item? Local program logic.

Both pictures are downloaded into memory, reduced to small signatures and compared; Numista's picture is never saved,
logged or sent anywhere (its signature is dropped with it). A Commons picture that looks different is not used: the
file name fitted, but the picture shows another note (or the catalog result is not the customer's note).

Signature: the picture trimmed to the note (plain background cut off), then
* a difference hash (9x8 greyscale: is each pixel brighter than its right neighbour), compared by Hamming distance;
* a colour layout (8x4 RGB), compared by the mean difference.
The front of the Commons picture is compared with both of Numista's pictures (front and back); a portrait picture is
also compared turned a quarter both ways. If Numista's picture cannot be downloaded (or the host refuses), nothing is checked and checks pause for a while.
"""

from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import requests
from PIL import Image, ImageChops, ImageOps

from app.agent.schemas import Picture

log = logging.getLogger(__name__)

MAX_BYTES = 4_000_000
REFUSED_PAUSE = 600  # seconds without picture checks after the picture host refused us
# Alike: (shape bits <= 11 and colour <= 0.09) or (shape bits <= 20 and colour <= 0.05). Calibrated on real pictures
# (karbovanets 1991-1996, 18 Dec 2026): 34 Commons pictures vs Numista's of the same item and 68 vs another value of
# the same series (same layout, other colours): no other value passed; 22 of the 34 same-item pairs did (the rest:
# photos at an angle, or files of another issue).
TIERS = ((11, 0.09), (20, 0.05))
# A browser-like User-Agent: Numista's picture host challenges other clients (Cloudflare). The site owner's
# decision (18 Dec 2026): pictures are only compared in memory, a few per shown item. Tested: the short "Mozilla/5.0"
# passes; a full Chrome string from Python is challenged (it does not match the connection), as is no User-Agent.
USER_AGENT = "Mozilla/5.0"


@dataclass(frozen=True)
class Signature:
    bits: int
    colours: tuple[int, ...]


def signature(data: bytes) -> list[Signature]:
    """The picture's signature, and those of the picture turned a quarter both ways if it is upright."""
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    image = _trim(image)
    turns = [image] + ([image.rotate(90, expand=True), image.rotate(-90, expand=True)]
                       if image.height > image.width else [])
    return [_sign(i) for i in turns]


def _trim(image: Image.Image) -> Image.Image:
    """Cut off a plain background (the colour of the corner), if what is left is still a fair part of the picture."""
    background = Image.new("RGB", image.size, image.getpixel((0, 0)))
    box = ImageChops.difference(image, background).convert("L").point(lambda v: 255 if v > 40 else 0).getbbox()
    if box and (box[2] - box[0]) * (box[3] - box[1]) > 0.3 * image.width * image.height:
        return image.crop(box)
    return image


def _sign(image: Image.Image) -> Signature:
    grey = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(grey.get_flattened_data())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = bits << 1 | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    colours = tuple(v for pixel in image.resize((8, 4), Image.Resampling.BOX).get_flattened_data() for v in pixel)
    return Signature(bits, colours)


def distance(a: Signature, b: Signature) -> tuple[int, float]:
    """(different bits of the hash, mean colour difference 0..1)."""
    colour = sum(abs(x - y) for x, y in zip(a.colours, b.colours)) / (255 * len(a.colours))
    return bin(a.bits ^ b.bits).count("1"), round(colour, 3)


def alike(ours: list[Signature], theirs: list[Signature]) -> bool:
    return any(bits <= max_bits and colour <= max_colour
               for a in ours for b in theirs for bits, colour in [distance(a, b)] for max_bits, max_colour in TIERS)


# Similarity 0..1 for the ranking agent: half the shape (hash bits, 32 different = unrelated), half the colour layout
# (0.25 mean difference = unrelated). A rough signal: a photo at an angle or on a busy background scores lower.
SHAPE_UNRELATED, COLOUR_UNRELATED = 32, 0.25


def similarity(ours: list[Signature], theirs: list[Signature]) -> float:
    """The best pair's similarity 0..1 (1: the same picture)."""
    best = 0.0
    for a in ours:
        for b in theirs:
            bits, colour = distance(a, b)
            score = 1 - 0.5 * min(bits / SHAPE_UNRELATED, 1) - 0.5 * min(colour / COLOUR_UNRELATED, 1)
            best = max(best, score)
    return round(best, 2)


def photo_signatures(photos_b64: list[str]) -> list[Signature]:
    """The customer's photos (base64 JPEG, in memory) as signatures; unreadable ones are skipped."""
    import base64

    out: list[Signature] = []
    for photo in photos_b64:
        try:
            out += signature(base64.b64decode(photo))
        except Exception as error:
            log.info("photo signature: %s", type(error).__name__)
    return out


MAX_PHOTO_PICTURES = 6  # pictures compared with the customer's photos in the one vision call
REFERENCE_SIDE = 640  # pixels: a reference picture as sent to the vision model


class PhotoCheck:
    """A second check, by our vision model: do open-licence pictures show the item of the customer's photos? Used
    when the catalog's picture could not confirm them (not downloadable, or no picture). ONE call for all of them
    (app/agent/vision.py `same_note`); only the customer's photos and those pictures are sent, never catalog data.
    (photos, pictures, kind, config) -> (the pictures that show it, a verdict for the developer log)."""

    def __init__(self, same_note, timeout: float = 6.0, session: requests.Session | None = None):
        self._same_note = same_note
        self._session = session or requests.Session()
        self._session.headers["User-Agent"] = "banknote-finder/1.0 (picture check)"
        self._timeout = timeout

    def __call__(self, photos: list[str], found: list[Picture], kind: str,
                 config: dict | None = None) -> tuple[list[Picture], str]:
        if not photos or not found:
            return [], ""
        asked = found[:MAX_PHOTO_PICTURES]
        with ThreadPoolExecutor(max_workers=4) as pool:
            downloaded = list(pool.map(self._reference, [p.image for p in asked]))
        usable = [(p, d) for p, d in zip(asked, downloaded) if d]
        if not usable:
            return [], "not checked (pictures not downloaded)"
        try:
            same = self._same_note(photos, [d for _, d in usable], kind, config)
        except Exception as error:  # no answer: nothing confirmed, never a failed list
            log.warning("photo check failed: %s", type(error).__name__)
            return [], f"not checked ({type(error).__name__})"
        kept = [p for i, (p, _) in enumerate(usable) if i in same]
        return kept, f"{len(kept)} of {len(usable)} show the photographed note"

    def _reference(self, url: str) -> str | None:
        """The picture as a small base64 JPEG; None if it cannot be downloaded or read."""
        import base64

        try:
            response = self._session.get(url, timeout=self._timeout)
            response.raise_for_status()
            if len(response.content) > MAX_BYTES or not response.headers.get("Content-Type", "").startswith("image/"):
                return None
            with Image.open(io.BytesIO(response.content)) as image:
                image.thumbnail((REFERENCE_SIDE, REFERENCE_SIDE))
                out = io.BytesIO()
                image.convert("RGB").save(out, "JPEG", quality=80)
            return base64.b64encode(out.getvalue()).decode("ascii")
        except Exception as error:
            log.info("photo check download: %s", type(error).__name__)
            return None


class PictureCheck:
    """Called by the graph (`Dependencies.pictures_check`): (Commons pictures, Numista picture links) ->
    (the Commons pictures that look like one of Numista's, a short verdict for the developer log)."""

    def __init__(self, timeout: float = 6.0, session: requests.Session | None = None, clock=time.monotonic):
        self._session = session or requests.Session()
        self._session.headers["User-Agent"] = USER_AGENT
        self._timeout, self._clock = timeout, clock
        self._refused_until = 0.0  # Numista's picture host refused us (Cloudflare challenge): no tries until then

    def __call__(self, found: list[Picture], numista: list[str]) -> tuple[list[Picture], str]:
        if not found:
            return [], ""
        if self._clock() < self._refused_until:
            return found, "not checked (Numista refuses picture downloads)"
        with ThreadPoolExecutor(max_workers=4) as pool:  # Numista's first: without them nothing to compare
            theirs = [s for group in pool.map(self._signatures, numista[:2]) if group for s in group]
            if not theirs:
                return found, "not checked (no Numista picture)"
            ours_all = list(pool.map(self._signatures, [p.image for p in found]))
        kept = [p for p, ours in zip(found, ours_all) if ours and alike(ours, theirs)]
        return kept, f"{len(kept)} of {len(found)} look alike"

    def photo_similarity(self, photos: list[Signature], numista: list[str]) -> dict:
        """The customer's photos (signatures) vs the item's catalog pictures (front, back; downloaded into memory
        only, never kept): {"score": 0..1, "alike": the strict picture check's verdict} or {"score": None, "why"}.
        Only these numbers leave this function (the ranking agent gets them, never the pictures)."""
        if not photos:
            return {"score": None, "why": "no customer photo"}
        if self._clock() < self._refused_until:
            return {"score": None, "why": "catalog pictures unavailable"}
        if not numista:
            return {"score": None, "why": "the catalog has no picture"}
        with ThreadPoolExecutor(max_workers=2) as pool:
            theirs = [s for group in pool.map(self._signatures, numista[:2]) if group for s in group]
        if not theirs:
            return {"score": None, "why": "catalog picture not downloadable"}
        return {"score": similarity(photos, theirs), "alike": alike(photos, theirs)}

    def _signatures(self, url: str) -> list[Signature] | None:
        try:
            response = self._session.get(url, timeout=self._timeout)
            refused = response.status_code in (403, 429) or response.headers.get("cf-mitigated")
            if refused and "numista" in url:
                # A challenge or a limit: respected, never worked around. Checks pause for a while.
                self._refused_until = self._clock() + REFUSED_PAUSE
                return None
            if refused:
                return None
            response.raise_for_status()
            if len(response.content) > MAX_BYTES or not response.headers.get("Content-Type", "").startswith("image/"):
                return None
            return signature(response.content)
        except Exception as error:  # an unreadable picture: not compared
            log.info("picture check: %s", type(error).__name__)
            return None
