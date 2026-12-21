"""Open-licence pictures and museum records beyond Wikimedia Commons: the museum source of the picture enrichment
(app/services/enrichment.py), after Commons:

- Smithsonian Open Access (`SMITHSONIAN_API_KEY`): CC0 pictures and CC0 museum metadata (the National Numismatic
  Collection first, then the whole Smithsonian if it has nothing).

(Europeana was a second source in earlier versions; records saved from it still load: app/agent/schemas.py.)
A source exists only when its credentials are set (`configured_sources`). What is sent: the same short queries as
for Commons, made from OUR OWN data only (app/agent/pictures.py `queries`): no Numista data leaves the app. What
comes back may be saved with a result (pictures with author and licence; museum facts with their link): it is never
Numista's data.

Every source: one short timeout, answers cached in memory for a day, and any error (network, 401, 429, an unexpected
answer) gives no finds, never a failed search. Errors are logged by type only: a request URL may carry a key.

The parser follows the API's record structure (Smithsonian Open Access v1.0); it reads every field defensively (a
missing or differently shaped field is skipped), and only the fields named below are kept. `status(query)` says
what the last search of a query returned (raw hits, usable records, the error's kind) for the developer log.
"""

from __future__ import annotations

import logging
import re
import threading
import time

import requests
from pydantic import BaseModel

from app.agent.schemas import OpenSourceFact, Picture

log = logging.getLogger(__name__)

TIMEOUT = 7.0  # seconds per request
CACHE_SECONDS = 24 * 3600
CACHE_SIZE = 300
ROWS = 20  # records per search: one request
TEXT_LIMIT = 500  # characters kept of a museum description


class OpenFind(BaseModel):
    """One record found: its picture (open licence, may be saved) and, for a museum record, its facts."""

    picture: Picture
    facts: OpenSourceFact | None = None


class OpenSource:
    """The shared part: the day-long cache, the timeout and the silent failure. Subclasses read one answer."""

    name = ""  # Picture.source key

    def __init__(self, timeout: float = TIMEOUT, session: requests.Session | None = None, clock=time.monotonic):
        self._session = session or requests.Session()
        self._timeout, self._clock = timeout, clock
        self._cache: dict[str, tuple[float, list[OpenFind], int]] = {}
        self._status: dict[str, dict] = {}  # per query: the last search's hits, records, error (no key, no URL)
        self._lock = threading.Lock()

    def search(self, query: str) -> list[OpenFind]:
        key = query.lower()
        with self._lock:
            cached = self._cache.get(key)
            if cached and self._clock() - cached[0] < CACHE_SECONDS:
                self._status[key] = {"hits": cached[2], "records": len(cached[1]), "cached": True}
                return cached[1]
        try:
            found, hits = self._search(query)
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as error:
            problem = _problem(error)
            log.warning("%s search failed: %s", self.name, problem)
            with self._lock:
                self._status[key] = {"hits": 0, "records": 0, "error": problem}
            return []  # not cached: tried again next time
        with self._lock:
            if len(self._cache) >= CACHE_SIZE:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (self._clock(), found, hits)
            self._status[key] = {"hits": hits, "records": len(found)}
        return found

    def status(self, query: str) -> dict:
        """What the last search of this query returned: {"hits", "records", "error"?, "cached"?}."""
        with self._lock:
            return dict(self._status.get(query.lower(), {}))

    def _get(self, url: str, params: dict, headers: dict | None = None) -> dict:
        response = self._session.get(url, params=params, headers=headers, timeout=self._timeout)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("unexpected answer")
        return body

    def _search(self, query: str) -> tuple[list[OpenFind], int]:
        """(the usable records, how many the source returned)."""
        raise NotImplementedError


def _problem(error: Exception) -> str:
    """The error's kind only (an HTTP status at most): its text may contain the request URL with a key."""
    if isinstance(error, requests.HTTPError) and error.response is not None:
        return f"HTTP {error.response.status_code}"
    return type(error).__name__


# --- Smithsonian Open Access -------------------------------------------------------------------------------------
class SmithsonianSource(OpenSource):
    """`GET https://api.si.edu/openaccess/api/v1.0/search`: CC0 records with pictures. The National Numismatic
    Collection (unit NMAH) first; the whole Smithsonian only if that has nothing for the query (a second request)."""

    API = "https://api.si.edu/openaccess/api/v1.0/search"
    name = "smithsonian"

    def __init__(self, api_key: str, **kwargs):
        super().__init__(**kwargs)
        self._key = api_key

    def _search(self, query: str) -> tuple[list[OpenFind], int]:
        for q in (f"{query} AND unit_code:NMAH AND online_media_type:Images", f"{query} AND online_media_type:Images"):
            body = self._get(self.API, {"api_key": self._key, "q": q, "rows": ROWS, "start": 0})
            rows = [r for r in (body.get("response") or {}).get("rows") or [] if isinstance(r, dict)]
            if rows:
                return [f for f in (_smithsonian(row) for row in rows) if f], len(rows)
        return [], 0


def _smithsonian(row: dict) -> OpenFind | None:
    """`title`; `content.descriptiveNonRepeating`: `record_link` (or `guid`), `online_media.media[]` (`thumbnail`,
    `content`, `usage.access`); `content.freetext` (`date`, `physicalDescription`, `notes`: label / content lists);
    `content.indexedStructured.date`. Only a CC0 picture is used (and its record's facts kept)."""
    content = row.get("content") or {}
    plain = content.get("descriptiveNonRepeating") or {}
    if (plain.get("metadata_usage") or {}).get("access") not in (None, "CC0"):
        return None  # a record marked other than CC0: neither its picture nor its facts
    title = _text(row.get("title") or (plain.get("title") or {}).get("content"))
    page = _link(plain.get("record_link")) or _link(plain.get("guid"))
    media = [m for m in ((plain.get("online_media") or {}).get("media") or [])
             if isinstance(m, dict) and m.get("type") in (None, "Images")
             and (m.get("usage") or {}).get("access") == "CC0"]
    image = next((_link(m.get("thumbnail")) or _link(m.get("content")) for m in media
                  if _link(m.get("thumbnail")) or _link(m.get("content"))), "")
    if not (title and page and image):
        return None
    free = content.get("freetext") or {}
    physical = [e for e in free.get("physicalDescription") or [] if isinstance(e, dict)]
    measured = [e for e in physical if re.search(r"dimension|measure|size", str(e.get("label", "")), re.I)]
    material = _labelled([e for e in physical if e not in measured], ())
    dimensions = _labelled(measured, ())
    years = _labelled(free.get("date") or [], ()) or ", ".join(
        str(y) for y in ((content.get("indexedStructured") or {}).get("date") or []) if y)
    notes = _labelled(free.get("notes") or [], ())
    source = _text(plain.get("data_source")) or "Smithsonian Institution"
    picture = Picture(file=title, image=image, page=page, author=source[:200], licence="CC0",
                      side=_side(title), source="smithsonian")
    facts = OpenSourceFact(source="Smithsonian", url=page, licence="CC0", title=title[:200], years=years[:100],
                           material=material[:200], dimensions=dimensions[:200], notes=notes[:TEXT_LIMIT])
    return OpenFind(picture=picture, facts=facts)


def _labelled(entries: list, labels: tuple[str, ...]) -> str:
    """The content of the freetext entries with one of these labels ("Medium", "Dimensions"); any label if none."""
    found = [_text(e.get("content")) for e in entries if isinstance(e, dict)
             and (not labels or str(e.get("label", "")).strip().lower() in labels)]
    return "; ".join(dict.fromkeys(f for f in found if f))


# --- Helpers and configuration -----------------------------------------------------------------------------------
def _text(value) -> str:
    return " ".join(str(value).split()) if isinstance(value, (str, int, float)) else ""


def _link(value) -> str:
    """A web link from another service, or "": only http(s) links ever reach a page (never "javascript:")."""
    text = _text(value)
    return text if re.match(r"https?://[^\s\"'<>]+$", text) else ""


def _side(title: str) -> str:
    from app.agent.pictures import side_of

    return side_of(title)


def configured_sources(settings: dict) -> list[OpenSource]:
    """The fallback sources whose credentials are set, in their priority order (none: Commons only)."""
    found: list[OpenSource] = []
    if settings.get("SMITHSONIAN_API_KEY"):
        found.append(SmithsonianSource(settings["SMITHSONIAN_API_KEY"]))
    return found
