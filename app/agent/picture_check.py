"""Does a Wikimedia Commons picture show the same note as Numista's picture of the item? Local program logic.

Both pictures are downloaded into memory, reduced to small signatures and compared; Numista's picture is never saved,
logged or sent anywhere (its signature is dropped with it). A Commons picture that looks different is not used: the
file name fitted, but the picture shows another note (or the catalog result is not the customer's note).

Signature: the picture trimmed to the note (plain background cut off), then
* a difference hash (9x8 greyscale: is each pixel brighter than its right neighbour), compared by Hamming distance;
* a colour layout (8x4 RGB), compared by the mean difference;
pictures the signatures miss (a photo at an angle, another scan) can still pass by feature matching (below).
The front of the Commons picture is compared with both of Numista's pictures (front and back); a portrait picture is
also compared turned a quarter both ways. If Numista's pictures cannot be downloaded, nothing is checked (the Commons
pictures are kept); if its host refuses (a challenge or a rate limit), checks also pause for REFUSED_PAUSE seconds.
"""

from __future__ import annotations

import io
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import requests
from PIL import Image, ImageChops, ImageOps

from app.agent.schemas import Picture
from app.domain.images import decode, reduced_jpeg

log = logging.getLogger(__name__)

MAX_BYTES = 4_000_000
MAX_PIXELS = 12_000_000  # a small file can hold a huge picture
CHUNK = 64 * 1024
FORMATS = ("JPEG", "PNG", "WEBP", "GIF")
REFUSED_PAUSE = 600  # seconds without picture checks after the picture host refused us
# Alike: (shape bits <= 11 and colour <= 0.09) or (shape bits <= 20 and colour <= 0.05). Calibrated on real pictures
# (karbovanets 1991-1996): 34 Commons pictures vs Numista's of the same item and 68 vs another value of
# the same series (same layout, other colours): no other value passed; 22 of the 34 same-item pairs did (the rest:
# photos at an angle, or files of another issue).
TIERS = ((11, 0.09), (20, 0.05))
# A browser-like User-Agent: Numista's picture host challenges other clients (Cloudflare). The project owner's
# decision: pictures are only compared in memory, a few per shown item. Tested: the short "Mozilla/5.0"
# passes; a full Chrome string from Python is challenged (it does not match the connection), as is no User-Agent.
USER_AGENT = "Mozilla/5.0"


def _opened(data: bytes) -> Image.Image:
    """A downloaded picture, its size checked before the pixels are decoded."""
    image = Image.open(io.BytesIO(data), formats=FORMATS)
    if image.width * image.height > MAX_PIXELS:
        raise ValueError("too many pixels")
    return image


def _picture_body(response: requests.Response, deadline: float) -> bytes | None:
    """The body of a streamed answer, read only while it is a picture of at most MAX_BYTES that arrives in time
    (deadline: time.monotonic(); the request's own timeout is per read, not for the whole picture)."""
    if not response.headers.get("Content-Type", "").startswith("image/"):
        return None
    declared = response.headers.get("Content-Length", "")
    if declared.isdecimal() and int(declared) > MAX_BYTES:
        return None
    body = bytearray()
    for chunk in response.iter_content(CHUNK):
        body += chunk
        if len(body) > MAX_BYTES or time.monotonic() > deadline:
            return None
    return bytes(body)


@dataclass(frozen=True)
class Signature:
    bits: int
    colours: tuple[int, ...]


def signature(data: bytes) -> list[Signature]:
    """The picture's signature, and those of the picture turned a quarter both ways if it is upright."""
    def sign() -> list[Signature]:
        image = _trim(ImageOps.exif_transpose(_opened(data)).convert("RGB"))
        turns = (0, 90, -90) if image.height > image.width else (0,)
        return [_sign(image.rotate(turn, expand=True) if turn else image) for turn in turns]
    return decode(sign)


def _trim(image: Image.Image) -> Image.Image:
    """Cut off a plain background (the colour of the corner), if what is left is still a fair part of the picture."""
    background = Image.new("RGB", image.size, image.getpixel((0, 0)))
    box = ImageChops.difference(image, background).convert("L").point(lambda v: 255 if v > 40 else 0).getbbox()
    if box and (box[2] - box[0]) * (box[3] - box[1]) > 0.3 * image.width * image.height:
        return image.crop(box)
    return image


def _sign(image: Image.Image) -> Signature:
    grey = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = grey.tobytes()  # one byte per pixel
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = bits << 1 | (pixels[row * 9 + col] > pixels[row * 9 + col + 1])
    colours = tuple(image.resize((8, 4), Image.Resampling.BOX).tobytes())  # red, green, blue of each pixel
    return Signature(bits, colours)


def distance(a: Signature, b: Signature) -> tuple[int, float]:
    """(different bits of the hash, mean colour difference 0..1)."""
    colour = sum(abs(x - y) for x, y in zip(a.colours, b.colours)) / (255 * len(a.colours))
    return bin(a.bits ^ b.bits).count("1"), round(colour, 3)


def alike(ours: list[Signature], theirs: list[Signature]) -> bool:
    return any(bits <= max_bits and colour <= max_colour
               for a in ours for b in theirs for bits, colour in [distance(a, b)] for max_bits, max_colour in TIERS)


# --- Same printed design: feature matching (OpenCV ORB) -----------------------------------------------------------
# Keypoints of both pictures (greyscale), matched (ratio test) and checked for one consistent perspective (RANSAC
# homography): the points that agree. Robust to a photo at an angle, on a table, in other light.
# The customer's photo is scaled down to at most MATCH_SIDE; a catalog picture (the reference) is scaled to exactly
# MATCH_SIDE on its longer side, small ones enlarged: a 180 px catalog thumbnail compared at its own size has too few
# keypoints, and its points are noise (docs/tools.md, "Photo comparison": the measurements behind these numbers).
MATCH_SIDE = 800
# Customer photo vs a catalog picture enlarged to MATCH_SIDE (38 simulated photos and 1 real one, 100 same-design
# and 1,344 other pairs): the same design scored 74 or more; other designs up to 56, all of those notes of the same
# series (shared frames and patterns), which the earlier threshold of 25 points (COMMONS_SAME_DESIGN) let through.
SAME_DESIGN = 60  # points from which the photo shows the catalog picture's design (not its exact issue or year)
OTHER_DESIGN = 15  # below: another design
FULL_SCORE = 120  # points that count as a score of 1
# The smallest catalog picture (longer side, before it is enlarged) for either verdict: the catalog's search
# thumbnails, 179-180 px, are the smallest size measured. Anything smaller stays inconclusive.
MIN_REFERENCE_SIDE = 179
# Commons file check (`PictureCheck`): a Commons picture vs the catalog's, both at their own size (at most
# MATCH_SIDE), with the earlier threshold. That pairing was not part of the measurements above, so it is unchanged.
COMMONS_SAME_DESIGN = 25
# The verdicts of a comparison (what the ranking may use): the same design, another design, no evidence either way,
# or nothing to compare.
SAME, DIFFERENT, INCONCLUSIVE, NOT_COMPARED = "same_design", "different_design", "inconclusive", "not_compared"



_AVAILABLE: bool | None = None


def available() -> bool:
    """Whether the feature matching can run here (OpenCV and numpy installed). An image built before they were
    required (e.g. an old local image with the code mounted) has neither: the comparison is then
    unavailable, which is never the same as "the customer's photo is gone"."""
    global _AVAILABLE
    if _AVAILABLE is None:
        try:
            import cv2  # noqa: F401
            import numpy  # noqa: F401
            _AVAILABLE = True
        except ImportError:
            _AVAILABLE = False
            log.warning("photo comparison unavailable: OpenCV or numpy is not installed (rebuild the image)")
    return _AVAILABLE


@dataclass(frozen=True)
class Design:
    keypoints: tuple
    descriptors: Any  # numpy array
    size: tuple[int, int] = (0, 0)  # the picture's width and height before it was scaled down (diagnostics)


def design(data: bytes, reference: bool = False) -> Design | None:
    """The picture's keypoints; None if it cannot be read (or OpenCV is not installed). A customer's photo (and a
    picture in the Commons file check) is scaled down to at most MATCH_SIDE; a catalog `reference` is scaled to
    exactly MATCH_SIDE on its longer side, enlarged if smaller (bicubic) or reduced (pixel area)."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    try:
        image = decode(lambda: ImageOps.exif_transpose(_opened(data)).convert("L"))
        size = image.size
        if reference:
            scale = MATCH_SIDE / max(size)
            pixels = cv2.resize(np.array(image), (max(1, round(size[0] * scale)), max(1, round(size[1] * scale))),
                                interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        else:
            image.thumbnail((MATCH_SIDE, MATCH_SIDE))
            pixels = np.array(image)
        keypoints, descriptors = cv2.ORB.create(nfeatures=3000).detectAndCompute(pixels, None)
    except Exception as error:
        log.info("picture features: %s", type(error).__name__)
        return None
    if descriptors is None or len(keypoints) < 8:
        return None
    return Design(tuple(keypoints), descriptors, size)


def matched_points(a: Design, b: Design) -> int:
    """How many keypoints of the two pictures agree on one perspective (0: none)."""
    import cv2
    import numpy as np

    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a.descriptors, b.descriptors, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0
    source = np.array([a.keypoints[m.queryIdx].pt for m in good], dtype=np.float32)
    target = np.array([b.keypoints[m.trainIdx].pt for m in good], dtype=np.float32)
    _, mask = cv2.findHomography(source, target, cv2.RANSAC, 6.0)
    return int(mask.sum()) if mask is not None else 0


def judge(inliers: list[int], reference_sides: list[int]) -> dict:
    """The verdict from the matched points on each catalog picture and the pictures' longer sides (pixels), counting
    only pictures large enough to show their design (MIN_REFERENCE_SIDE): the same design at SAME_DESIGN points or
    more on one of them; another design under OTHER_DESIGN points when every picture compared is large enough (one of
    them may be the side the photo shows); otherwise inconclusive, no evidence either way. The score
    (points / FULL_SCORE) is kept for the developer log, never as evidence on its own."""
    points = max(inliers, default=0)
    usable = [n for n, side in zip(inliers, reference_sides) if side >= MIN_REFERENCE_SIDE]
    if max(usable, default=0) >= SAME_DESIGN:
        verdict = SAME
    elif points < OTHER_DESIGN and usable and len(usable) == len(inliers):
        verdict = DIFFERENT
    else:
        verdict = INCONCLUSIVE
    return {"verdict": verdict, "points": points, "same_design": verdict == SAME,
            "score": round(min(1.0, points / FULL_SCORE), 2)}


def photo_designs(photos_b64: list[str]) -> list[Design]:
    """The customer's photos (base64 JPEG, in memory) as keypoints; unreadable ones are skipped."""
    import base64

    out = []
    for photo in photos_b64:
        try:
            found = design(base64.b64decode(photo))
        except Exception:
            found = None
        if found is not None:
            out.append(found)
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
            with self._session.get(url, timeout=self._timeout, stream=True) as response:
                response.raise_for_status()
                data = _picture_body(response, time.monotonic() + self._timeout)
            if data is None:
                return None
            jpeg = decode(lambda: reduced_jpeg(_opened(data), REFERENCE_SIDE, quality=80))
            return base64.b64encode(jpeg).decode("ascii")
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
            theirs = [r for r in pool.map(self._read, numista[:2]) if r is not None]
            if not theirs:
                return found, "not checked (no Numista picture)"
            ours_all = list(pool.map(self._read, [p.image for p in found]))
        kept = [p for p, ours in zip(found, ours_all) if ours is not None and self._same(ours, theirs)]
        return kept, f"{len(kept)} of {len(found)} look alike"

    def _read(self, url: str) -> tuple[list[Signature], Design | None] | None:
        """One download: the picture's signatures and its keypoints."""
        data = self._download(url)
        if not data:
            return None
        try:
            return signature(data), design(data)
        except Exception as error:
            log.info("picture check: %s", type(error).__name__)
            return None

    @staticmethod
    def _same(ours, theirs) -> bool:
        """Alike by the signatures, or the same printed design by feature matching (a photo at an angle, another
        scan: the signatures miss about a third of those)."""
        if alike(ours[0], [s for sig, _ in theirs for s in sig]):
            return True
        return ours[1] is not None and any(d is not None and matched_points(ours[1], d) >= COMMONS_SAME_DESIGN
                                           for _, d in theirs)

    def photo_similarity(self, photos: list[Design], numista: list[str]) -> dict:
        """The customer's photos vs the item's catalog pictures (front, back; downloaded into memory only, never
        kept): {"verdict", "points", "same_design", "score", "references", "photo_keypoints"} or {"verdict":
        "not_compared", "why"}. Only these numbers leave this function (never the pictures); see `judge`.
        "references": [width, height, keypoints, matched points] per catalog picture."""
        if not photos:
            return {"verdict": NOT_COMPARED, "score": None, "why": "no customer photo"}
        if self._clock() < self._refused_until:
            return {"verdict": NOT_COMPARED, "score": None, "why": "catalog pictures unavailable"}
        if not numista:
            return {"verdict": NOT_COMPARED, "score": None, "why": "the catalog has no picture"}
        with ThreadPoolExecutor(max_workers=2) as pool:
            theirs = [d for d in pool.map(self._design, numista[:2]) if d is not None]
        if not theirs:
            return {"verdict": NOT_COMPARED, "score": None, "why": "catalog picture not downloadable"}
        inliers = [max(matched_points(a, b) for a in photos) for b in theirs]
        return {**judge(inliers, [max(b.size) for b in theirs]),
                "references": [[*b.size, len(b.keypoints), n] for b, n in zip(theirs, inliers)],
                "photo_keypoints": [len(a.keypoints) for a in photos]}

    def _design(self, url: str) -> Design | None:
        data = self._download(url)
        return design(data, reference=True) if data else None

    def _download(self, url: str) -> bytes | None:
        try:
            with self._session.get(url, timeout=self._timeout, stream=True) as response:
                refused = response.status_code in (403, 429) or response.headers.get("cf-mitigated")
                if refused and "numista" in url:
                    # A challenge or a limit: respected, never worked around. Checks pause for a while.
                    self._refused_until = self._clock() + REFUSED_PAUSE
                if refused:
                    return None
                response.raise_for_status()
                return _picture_body(response, time.monotonic() + self._timeout)
        except Exception as error:  # not downloadable: not compared
            log.info("picture download: %s", type(error).__name__)
            return None
