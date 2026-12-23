"""Identification by photo: one structured vision call per customer photo, then the same search as a description.

Flow (app/agent/service.py `submit_photos`): the page sends one or two photos; each is checked and re-encoded here
(`prepare`), read by our vision model into a `PhotoReading` (one call per photo, within the turn's `photo_reads`
budget), and the readings become what a description gives: the customer's facts (`criteria_update`) and our
hypotheses (`identifications`), searched by the existing pipeline (graph node `read_photos`).

Two photos: normally the front and back of one item (`groups` keeps them together unless they clearly disagree:
another country, face value or kind); two different items become two hypotheses of ONE search, shown in one list.

After a search, `VisionAnalyzer.same_note` may compare the photos with open-licence pictures of the results (Wikimedia
Commons, museum sources): ONE call, the photos and those pictures only, never catalog data (app/agent/picture_check.py
`PhotoCheck`). For that, the reduced photos stay in the server's memory for at most an hour (`RecentPhotos`).

Privacy: the bytes exist only in memory during the request (and, reduced, in `RecentPhotos`). They are re-encoded (EXIF with any location,
comments and other metadata removed; at most MAX_SIDE pixels a side) and sent to the LLM provider only: never to the catalog or the picture
sources, never to the database, the checkpoints, the logs or LangSmith (tracing is off for the call; LangSmith gets a
metadata-only run around it: counts, whether it worked, time). What is kept is the typed reading: our model's words
about the photo.
"""

from __future__ import annotations

import base64
import io
import logging
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from app.agent import countries, evidence, prompts
from app.agent.schemas import CriteriaUpdate, Identification, SideDescription, ValueText, Year
from app.domain.denomination import unit_of
from app.domain.images import MAX_BYTES, MAX_HEAVY_PIXELS, MAX_IMAGES, MAX_PIXELS, decode, reduced_jpeg, shrink
from app.services.redaction import metadata_run

log = logging.getLogger(__name__)

MAX_SIDE = 1280  # pixels: enough to read a note's text, few image tokens
FORMATS = ("JPEG", "PNG", "WEBP")  # the only decoders an upload can reach


class PhotoRejected(ValueError):
    """A file that is not a photo we accept (the message is shown to the customer)."""


def prepare(data: bytes) -> str:
    """The photo as a base64 JPEG for the vision call: checked (JPEG, PNG or WebP by content, at most 8 MB and 24
    megapixels, WebP and CMYK 12), turned upright, shrunk and re-encoded, which drops EXIF, comments and any other metadata."""
    from PIL import UnidentifiedImageError

    if not data:
        raise PhotoRejected("An empty file was sent.")
    if len(data) > MAX_BYTES:
        raise PhotoRejected("Each photo may be at most 8 MB.")
    try:
        jpeg = decode(lambda: _upright(data))
    except PhotoRejected:
        raise
    except UnidentifiedImageError:  # not a picture, or a format we do not take
        raise PhotoRejected("This file could not be read as a photo. Please send JPEG, PNG or WebP photos.") from None
    except Exception as error:  # damaged pixels or metadata: the decoders raise many kinds of errors
        log.info("photo not readable: %s", type(error).__name__)
        raise PhotoRejected("This file could not be read as a photo.") from None
    return base64.b64encode(jpeg).decode("ascii")


def _upright(data: bytes) -> bytes:
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data), formats=FORMATS) as image:
        if image.format not in FORMATS:  # MPO: a JPEG with several frames, opened by the JPEG decoder
            raise PhotoRejected("Please send JPEG, PNG or WebP photos.")
        if image.width * image.height > MAX_PIXELS:  # checked before the pixels are decoded
            raise PhotoRejected("A photo may have at most 24 megapixels.")
        if (image.format == "WEBP" or image.mode == "CMYK") and image.width * image.height > MAX_HEAVY_PIXELS:
            raise PhotoRejected("A WebP or CMYK photo may have at most 12 megapixels. Please send an ordinary JPEG.")
        shrink(image, MAX_SIDE)  # before it is turned: turning copies every pixel
        return reduced_jpeg(ImageOps.exif_transpose(image), MAX_SIDE, quality=85)


def _cut(limit: int, length: int = 120):
    def clean(value):
        items = value if isinstance(value, list) else []
        texts = (" ".join(str(v).split())[:length] for v in items if isinstance(v, (str, int, float)))
        return [t for t in texts if t][:limit]
    return clean


def failure_code(error: BaseException) -> str:
    """Why a photo reading call failed, as a code for the developer log (the type only, never its text)."""
    name = type(error).__name__
    if isinstance(error, ValidationError) or "OutputParser" in name or "LengthFinish" in name:
        return "invalid_output"
    if "Timeout" in name or isinstance(error, TimeoutError):
        return "timeout"
    return "provider_error"


class PhotoReading(BaseModel):
    """What one photo shows. Only what is visible or recognised; leave a field empty when unsure."""

    shows_item: bool = Field(False, description="a banknote or coin is clearly visible")
    kind: Literal["banknote", "coin", "other"] = "other"
    side: Literal["obverse", "reverse", "unknown"] = "unknown"
    country: str | None = None
    denomination: ValueText = Field(None, description='face value with its unit as printed, e.g. "1000 hryvnia"')
    currency: str | None = None
    unit: str | None = None
    year_from: Year = None
    year_to: Year = None
    pick: str | None = Field(None, description="Pick or KM number, only if you know it")
    title: str | None = Field(None, description='the item if you recognise it, e.g. "1000 Hryvnia 2019, Ukraine"')
    inscriptions: list[str] = Field(default_factory=list, description="main printed words, verbatim, at most 6")
    features: list[str] = Field(default_factory=list, description="what is shown, a few words each, at most 6")
    colors: list[str] = Field(default_factory=list, description="at most 4")
    confidence: Literal["high", "medium", "low"] = "low"
    problem: str | None = Field(None, description="why it cannot be read: blurred, too dark, cropped, ...")
    # Ours, never the model's: why the call failed (provider_error, timeout, invalid_output, no_answer).
    failure: SkipJsonSchema[str | None] = None

    _lists = field_validator("inscriptions", "features", mode="before")(_cut(6))
    _colors = field_validator("colors", mode="before")(_cut(4, 30))

    @field_validator("country", "currency", "unit", "pick", "title", "problem", mode="before")
    @classmethod
    def _short(cls, value):
        return " ".join(str(value).split())[:120] or None if isinstance(value, (str, int, float)) else None

    @model_validator(mode="after")
    def _from_title(self):
        """Observed in practice: about one answer in two names the item only in its title ("1000 Hryven 2019,
        Ukraine") and leaves country and face value empty. They are taken from the title when it says them plainly: a known
        country after the last comma, a number and its unit at the start."""
        if not self.title:
            return self
        if not self.country and ", " in self.title:
            tail = self.title.rsplit(", ", 1)[1]
            if countries.find_places(tail).countries:
                self.country = tail
        if not self.denomination and (match := re.match(r"\s*(\d[\d\s.,']*\s*[^\W\d_]+)", self.title)):
            self.denomination = match.group(1).strip()
        return self

    def usable(self, kind: str) -> bool:
        """A visible item of this chat's kind ("other": the model did not say; only the other kind is refused)
        with something to search by."""
        return self.shows_item and self.kind in (kind, "other") and bool(self.country or self.denomination
                                                                          or self.title)

    def why_not(self, kind: str) -> str:
        if self.shows_item and self.kind not in (kind, "other"):
            return f"it shows a {self.kind}, and this chat is about a {kind}"
        if not self.shows_item:
            return self.problem or f"no {kind} is clearly visible"
        return self.problem or "too little could be read"


class SameNote(BaseModel):
    """Which reference pictures show the customer's item (their numbers, from 1)."""

    same: list[int] = Field(default_factory=list, description="numbers of the reference pictures showing the item")


class RecentPhotos:
    """The customer's reduced photos of a chat, in the server's memory only, for the picture check after the search
    (`PhotoCheck`); gone after MAX_AGE seconds (`purge`, run by the service's janitor every few minutes, also when
    nobody uses the chat again), when the chat is deleted, or when the server restarts."""

    MAX_AGE = 3600
    MAX_CHATS = 200
    MAX_TOTAL = 40 * 1024 * 1024  # characters of all photos together: the oldest chats go first
    MAX_PHOTOS = 4  # per chat: both sides of one item, sent in one turn or two

    def __init__(self, clock=None) -> None:
        import threading
        import time

        self._clock = clock or time.monotonic
        self._photos: dict[str, tuple[float, list[str]]] = {}
        self._lock = threading.Lock()

    def keep(self, chat_id: str, photos: list[str], add: bool = False) -> None:
        """This turn's photos; `add`: they show the other side of the item already kept (the review step asked
        for it), so both sides are compared, not only the last one. Otherwise they replace the
        earlier ones: a photo of another item is never compared as if it were the same."""
        with self._lock:
            self._expire()
            earlier = self._photos.pop(chat_id, None)
            kept = [*(earlier[1] if add and earlier else []), *photos][-self.MAX_PHOTOS:]
            self._photos[chat_id] = (self._clock(), kept)
            while len(self._photos) > 1 and (len(self._photos) > self.MAX_CHATS or self._size() > self.MAX_TOTAL):
                self._photos.pop(next(iter(self._photos)))

    def of(self, chat_id: str) -> list[str]:
        with self._lock:
            kept = self._photos.get(chat_id)
            if kept and self._clock() - kept[0] < self.MAX_AGE:
                return list(kept[1])
            self._photos.pop(chat_id, None)
            return []

    def forget(self, chat_id: str) -> None:
        with self._lock:
            self._photos.pop(chat_id, None)

    def purge(self) -> int:
        """Drops every expired chat's photos now; returns how many chats still have photos."""
        with self._lock:
            self._expire()
            return len(self._photos)

    def _size(self) -> int:
        return sum(len(photo) for _, photos in self._photos.values() for photo in photos)

    def _expire(self) -> None:
        now = self._clock()
        for chat_id in [c for c, (kept, _) in self._photos.items() if now - kept >= self.MAX_AGE]:
            del self._photos[chat_id]


class VisionAnalyzer:
    """Reads a photo with the vision model of this run (role "vision": the customer's model if it can read images,
    else the default). One call per photo; never traced (the photo would be in the trace)."""

    name = "vision"

    def __init__(self, model) -> None:
        self._source = model

    def available(self) -> bool:
        return True

    def read(self, photo_b64: str, kind: str, config: dict | None = None) -> PhotoReading:
        from langchain_core.messages import HumanMessage, SystemMessage

        from app.agent.llm import compact_schema

        model = self._source.for_role("vision") if hasattr(self._source, "for_role") else self._source
        reader = model.with_structured_output(compact_schema(PhotoReading))
        messages = [SystemMessage(prompts.PHOTO_SYSTEM.format(kind=kind)),
                    HumanMessage(content=[{"type": "text", "text": f"The customer's photo of a {kind}:"},
                                          {"type": "image_url",
                                           "image_url": {"url": f"data:image/jpeg;base64,{photo_b64}"}}])]
        with _metadata_run("vision_read_photo", config, {"kind": kind, "photos": 1}) as span:
            answer = reader.invoke(messages, config=config)  # not traced: the photo would be in the trace
            reading = PhotoReading.model_validate(answer) if answer else \
                PhotoReading(problem="it could not be analysed just now", failure="no_answer")
            span.add_outputs({"read": reading.problem is None})
        return reading

    def same_note(self, photos: list[str], references: list[str], kind: str, config: dict | None = None) -> set[int]:
        """ONE call: which of the reference pictures (base64 JPEG) show the item of the customer's photos. The
        indexes (from 0) of those that do. Never traced (the photos would be in the trace)."""
        from langchain_core.messages import HumanMessage, SystemMessage

        from app.agent.llm import NoAnswer, compact_schema

        model = self._source.for_role("vision") if hasattr(self._source, "for_role") else self._source
        reader = model.with_structured_output(compact_schema(SameNote))
        image = lambda b64: {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}  # noqa: E731
        content: list[str | dict] = [{"type": "text", "text": f"The customer's photo{'s' if len(photos) > 1 else ''}:"}]
        content += [image(p) for p in photos]
        for number, reference in enumerate(references, 1):
            content += [{"type": "text", "text": f"Reference picture {number}:"}, image(reference)]
        messages = [SystemMessage(prompts.SAME_NOTE_SYSTEM.format(kind=kind)), HumanMessage(content=content)]
        with _metadata_run("vision_same_note", config,
                           {"kind": kind, "photos": len(photos), "references": len(references)}) as span:
            answer = reader.invoke(messages, config=config)  # not traced
            if answer is None:  # not "no picture matches": the caller reports the check as not made
                raise NoAnswer
            same = SameNote.model_validate(answer).same
            matching = {n - 1 for n in same if isinstance(n, int) and 1 <= n <= len(references)}
            span.add_outputs({"matching": len(matching)})
        return matching


def _metadata_run(name: str, config: dict | None, inputs: dict):
    """A LangSmith run that only says a vision call happened: counts in, counts out, time and the type of an error, and
    the prompt version; never a picture or a reading. The caller's chat (config metadata `thread_id`) puts it in the
    chat's thread."""
    thread = ((config or {}).get("metadata") or {}).get("thread_id")
    return metadata_run(name, inputs, {"prompt_version": prompts.version()} | ({"thread_id": thread} if thread else {}))


# --- From readings to the search ---------------------------------------------------------------------------------
def same_item(a: PhotoReading, b: PhotoReading) -> bool:
    """Front and back of one item unless they clearly disagree (another country or face value)."""
    return evidence.compatible(a.denomination, a.country, b.denomination, b.country)


def groups(readings: list[PhotoReading], kind: str) -> list[list[PhotoReading]]:
    """The usable readings by item: one group (one or two photos of one item) or two (two different items)."""
    usable = [r for r in readings[:MAX_IMAGES] if r.usable(kind)]
    if len(usable) == 2 and same_item(*usable):
        return [usable]
    return [[r] for r in usable]


def _first(group: list[PhotoReading], name: str):
    """A field from the most confident photo that has it."""
    order = {"high": 0, "medium": 1, "low": 2}
    return next((getattr(r, name) for r in sorted(group, key=lambda r: order[r.confidence]) if getattr(r, name)), None)


def sure(group: list[PhotoReading], field: str) -> bool:
    """Is the reading of this fact (evidence.DISPUTABLE) more than a guess? The most confident photo that has it says."""
    def shows(r: PhotoReading) -> object:
        return {"country": r.country, "denomination": r.denomination, "currency": r.currency or unit_of(r.denomination),
                "period": r.year_from}[field]
    return any(shows(r) and r.confidence != "low" for r in group)


def issuer(group: list[PhotoReading]) -> str | None:
    """The item's country: the reading's, or a more specific issuer the item itself shows. The reading's country is
    the model's summary; what it saw printed or shown (inscriptions, emblems: "Coat of arms of the RSFSR") is
    evidence. When that evidence names exactly one predecessor or successor of the reading's country that existed
    in the item's years, and not that country itself, the item names its own issuer (e.g. a 1923 note
    read as "Soviet Union" with the RSFSR's arms is searched under the RSFSR, where the catalog lists it). Never
    without a year: the related countries of a period only."""
    country = _first(group, "country")
    year_from = _first(group, "year_from")
    if not country or not year_from:
        return country
    year_to = _first(group, "year_to") or year_from
    own = countries.find_places(country, year_from, year_to)
    named = {code for reading in group for text in (*reading.features, *reading.inscriptions)
             for code in countries.find_places(text, year_from, year_to).countries}
    specific = [code for code in named if code in own.related]
    if len(specific) == 1 and not named & set(own.countries):
        return countries.name_of(specific[0])
    return country


def _sides(group: list[PhotoReading]) -> list[SideDescription]:
    return [SideDescription(claimed_side=r.side, features=r.features, colors=r.colors, inscriptions=r.inscriptions)
            for r in group if r.features or r.colors or r.inscriptions]


def criteria_update(found: list[list[PhotoReading]]) -> CriteriaUpdate:
    """What the photos show, as if the customer had said it. Two different items: only their countries (each item's
    own details are in its hypothesis, never mixed into one description). Never a catalogue number: a Pick or KM
    number is not printed on the item, so it is our model's guess, not the customer's number. It stays on the
    hypothesis (`identification`), where the lookup tries it only after the country-and-years page; as the
    customer's number it would be searched first and alone (a wrong guess such as "P-21" for 100 hryvnia 1918
    would then hide the right results)."""
    if len(found) == 1:
        group = found[0]
        year_from, year_to = _first(group, "year_from"), _first(group, "year_to")
        return CriteriaUpdate(place=issuer(group), denomination=_first(group, "denomination"),
                              currency=_first(group, "currency"), year_from=year_from,
                              year_to=year_to if year_to and year_from and year_to >= year_from else None,
                              sides=_sides(group))
    places = [place for g in found if (place := issuer(g))]
    return CriteriaUpdate(place=" or ".join(dict.fromkeys(places)) if len(places) == len(found) else None)


def name_of(group: list[PhotoReading]) -> str:
    """The item on the photo(s) by the title read, else by its facts."""
    value = " ".join(t for t in (_first(group, "denomination"), _first(group, "currency")) if t)
    return _first(group, "title") or ", ".join(t for t in (value, issuer(group)) if t)


def identification(group: list[PhotoReading]) -> Identification | None:
    """Our hypothesis for one item, straight from its photo(s): no further LLM call. None without a country."""
    country = issuer(group)
    if not country:
        return None
    value, currency = _first(group, "denomination"), _first(group, "currency")
    year_from, year_to = _first(group, "year_from"), _first(group, "year_to")
    title = name_of(group)
    side_text = {r.side: ", ".join(r.features[:3]) for r in group if r.features}
    return Identification(title=title, country=country, denomination=value, currency=currency,
                          year_from=year_from, year_to=year_to if year_to and year_from and year_to >= year_from
                          else year_from, pick=_first(group, "pick"), unit=_first(group, "unit"),
                          description=PHOTO_DESCRIPTION, obverse=side_text.get("obverse") or None,
                          reverse=side_text.get("reverse") or None,
                          country_read=read if (read := _first(group, "country")) != country else None)


PHOTO_DESCRIPTION = evidence.PHOTO_DESCRIPTION
SIDE_WORDS = {"obverse": "front", "reverse": "back", "unknown": ""}


def is_summary(text: str) -> bool:
    """A message of a chat that `summary` wrote."""
    return bool(re.match(r"Photo \d(?: \(\w+\))?: ", text))


def summary(readings: list[PhotoReading], kind: str) -> str:
    """The customer's turn as saved in the chat: what each photo was read as (our words, never the photo)."""
    lines = []
    for number, reading in enumerate(readings, 1):
        side = SIDE_WORDS[reading.side]
        head = f"Photo {number}" + (f" ({side})" if side else "")
        if not reading.usable(kind):
            lines.append(f"{head}: not used ({reading.why_not(kind)}).")
            continue
        years = "–".join(str(y) for y in dict.fromkeys((reading.year_from, reading.year_to)) if y)
        facts = ", ".join(t for t in (reading.denomination, reading.country, years) if t)
        parts = [f"{head}: {facts if reading.denomination or reading.country else reading.title or facts}."]
        if reading.features:
            parts.append(f"Shows: {', '.join(reading.features)}.")
        if reading.inscriptions:
            parts.append(f"Text: {' / '.join(reading.inscriptions[:4])}.")
        lines.append(" ".join(parts))
    return "\n".join(lines)
