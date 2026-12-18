"""Open-licence pictures and museum records beyond Wikimedia Commons: the fallback sources of the picture enrichment
(app/services/enrichment.py), in this order after Commons:

1. Smithsonian Open Access (`SMITHSONIAN_API_KEY`): CC0 pictures and CC0 museum metadata (the National Numismatic
   Collection first, then the whole Smithsonian if it has nothing);
2. Europeana (`EUROPEANA_API_KEY`): open-licence pictures; its metadata is CC0;
3. Openverse (`OPENVERSE_CLIENT_ID` + `OPENVERSE_CLIENT_SECRET`): open-licence pictures only.

A source exists only when its credentials are set (`configured_sources`). What is sent: the same short queries as
for Commons, made from OUR OWN data only (app/agent/pictures.py `queries`): no Numista data leaves the app. What
comes back may be saved with a result (pictures with author and licence; museum facts with their link): it is never
Numista's data.

Every source: one short timeout, answers cached in memory for a day, and any error (network, 401, 429, an unexpected
answer) gives no finds, never a failed search. Errors are logged by type only: a request URL may carry a key.

The parsers follow the APIs' record structure (Smithsonian Open Access v1.0, Europeana Search API v2 with
`profile=rich`, Openverse v1); they read every field defensively (a missing or differently shaped field is skipped),
and only the fields named below are kept. `status(query)` says what the last search of a query returned (raw hits,
usable records, the error's kind) for the developer log.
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

    name = ""  # Picture.source / OpenSourceFact.source key
    has_facts = False  # museum metadata besides pictures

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
    has_facts = True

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


# --- Europeana ---------------------------------------------------------------------------------------------------
# Open licences only (the search asks for reusability=open): the rights statement's link -> its short name.
OPEN_RIGHTS = (("publicdomain/zero", "CC0"), ("publicdomain/mark", "Public Domain Mark"),
               ("licenses/by-sa/", "CC BY-SA"), ("licenses/by/", "CC BY"))


class EuropeanaSource(OpenSource):
    """`GET https://api.europeana.eu/record/v2/search.json` with `reusability=open` and `media=true`. The record's
    API link carries the key: never kept; the public page is built from the record id."""

    API = "https://api.europeana.eu/record/v2/search.json"
    PAGE = "https://www.europeana.eu/item"
    name = "europeana"
    has_facts = True

    def __init__(self, api_key: str, **kwargs):
        super().__init__(**kwargs)
        self._key = api_key

    def _search(self, query: str) -> tuple[list[OpenFind], int]:
        body = self._get(self.API, {"wskey": self._key, "query": query, "reusability": "open", "media": "true",
                                    "rows": ROWS, "profile": "rich"})
        if body.get("success") is False:
            raise ValueError("unsuccessful answer")
        items = [item for item in body.get("items") or [] if isinstance(item, dict)]
        return [f for f in (self._find(item) for item in items) if f], len(items)

    def _find(self, item: dict) -> OpenFind | None:
        """`id` (the public page: PAGE + id; `link` and `guid` may carry the key: never read), `title`,
        `edmPreview` / `edmIsShownBy`, `rights`, `dcCreator` / `dataProvider` / `edmDataProvider`, `year`,
        `dcDescription`, `dcFormat` (lists of strings, sometimes language maps)."""
        record = _text(item.get("id"))
        if not re.fullmatch(r"/[\w\-./]+", record):
            return None
        page = f"{self.PAGE}{record}"
        title = _first(item.get("title"))
        image = _link(_first(item.get("edmPreview")) or _first(item.get("edmIsShownBy")))
        rights = _first(item.get("rights"))
        licence = next((name for part, name in OPEN_RIGHTS if part in rights), "")
        version = re.search(r"/(\d\.\d)/?$", rights)
        if licence.startswith("CC BY") and version:  # "CC BY-SA 4.0": the licence asks for its version
            licence += f" {version.group(1)}"
        if not (title and image and licence):
            return None
        author = _first(item.get("dcCreator")) or _first(item.get("dataProvider")) or _first(
            item.get("edmDataProvider"))
        picture = Picture(file=title, image=image, page=page, author=author[:200], licence=licence,
                          side=_side(title), source="europeana")
        facts = OpenSourceFact(source="Europeana", url=page, licence="CC0", title=title[:200],
                               years=_first(item.get("year"))[:100], material=_first(item.get("dcFormat"))[:200],
                               notes=_first(item.get("dcDescription"))[:TEXT_LIMIT])
        return OpenFind(picture=picture, facts=facts)


# --- Openverse -----------------------------------------------------------------------------------------------------
LICENCE_NAMES = {"cc0": "CC0", "pdm": "Public Domain Mark"}


class OpenversePictures(OpenSource):
    """`GET https://api.openverse.org/v1/images/` (pictures that may be used and changed commercially), with a
    bearer token from `POST /v1/auth_tokens/token/` (client credentials), kept in memory until shortly before it
    expires. If the token cannot be had, the search goes without one (Openverse allows anonymous searches, with a
    lower rate limit)."""

    API = "https://api.openverse.org/v1/images/"
    TOKEN = "https://api.openverse.org/v1/auth_tokens/token/"
    name = "openverse"

    def __init__(self, client_id: str, client_secret: str, **kwargs):
        super().__init__(**kwargs)
        self._client = (client_id, client_secret)
        self._token: tuple[str, float] | None = None  # (token, expiry on our clock): memory only, never logged
        self._token_lock = threading.Lock()

    def _bearer(self) -> str:
        with self._token_lock:
            if self._token and self._clock() < self._token[1]:
                return self._token[0]
            try:
                response = self._session.post(self.TOKEN, data={
                    "grant_type": "client_credentials", "client_id": self._client[0],
                    "client_secret": self._client[1]}, timeout=self._timeout)
                response.raise_for_status()
                body = response.json()
                token, lifetime = str(body["access_token"]), float(body.get("expires_in") or 3600)
            except (requests.RequestException, ValueError, KeyError, TypeError) as error:
                log.warning("openverse token failed: %s", _problem(error))
                return ""
            self._token = (token, self._clock() + max(60.0, lifetime - 60))
            return token

    def _search(self, query: str) -> tuple[list[OpenFind], int]:
        token = self._bearer()
        body = self._get(self.API, {"q": query[:200], "license_type": "commercial,modification", "page_size": ROWS},
                         headers={"Authorization": f"Bearer {token}"} if token else None)
        results = [r for r in body.get("results") or [] if isinstance(r, dict)]
        return [f for f in (_openverse(r) for r in results) if f], len(results)


def _openverse(result: dict) -> OpenFind | None:
    title, image, page = _text(result.get("title")), _link(result.get("thumbnail")), _link(
        result.get("foreign_landing_url"))
    code = _text(result.get("license")).lower()
    if not (title and image and page and code):
        return None
    version = _text(result.get("license_version"))
    licence = LICENCE_NAMES.get(code) or f"CC {code.upper()}{f' {version}' if version else ''}"
    return OpenFind(picture=Picture(file=title, image=image, page=page, author=_text(result.get("creator"))[:200],
                                    licence=licence, side=_side(title), source="openverse"))


# --- Helpers and configuration -----------------------------------------------------------------------------------
def _text(value) -> str:
    return " ".join(str(value).split()) if isinstance(value, (str, int, float)) else ""


def _link(value) -> str:
    """A web link from another service, or "": only http(s) links ever reach a page (never "javascript:")."""
    text = _text(value)
    return text if re.match(r"https?://[^\s\"'<>]+$", text) else ""


def _first(value) -> str:
    """Europeana fields are lists (sometimes language maps): the first plain value."""
    if isinstance(value, list):
        return next((t for t in (_text(v) for v in value) if t), "")
    if isinstance(value, dict):
        return next((_first(v) for v in value.values() if _first(v)), "")
    return _text(value)


def _side(title: str) -> str:
    from app.agent.pictures import side_of

    return side_of(title)


def configured_sources(settings: dict) -> list[OpenSource]:
    """The fallback sources whose credentials are set, in their priority order (none: Commons only)."""
    found: list[OpenSource] = []
    if settings.get("SMITHSONIAN_API_KEY"):
        found.append(SmithsonianSource(settings["SMITHSONIAN_API_KEY"]))
    if settings.get("EUROPEANA_API_KEY"):
        found.append(EuropeanaSource(settings["EUROPEANA_API_KEY"]))
    if settings.get("OPENVERSE_CLIENT_ID") and settings.get("OPENVERSE_CLIENT_SECRET"):
        found.append(OpenversePictures(settings["OPENVERSE_CLIENT_ID"], settings["OPENVERSE_CLIENT_SECRET"]))
    return found
