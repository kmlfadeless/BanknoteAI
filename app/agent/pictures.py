"""Pictures from Wikimedia Commons: free licences, so a picture's link may be saved (Found) with its author and
licence. Numista's pictures may not: they live only in the short-term memory (docs/agent-graph.md).

* `CommonsPictures.search(query)`: TWO requests to the Commons API, cached for a day: the names of up to 500 files
  (a file search), then the picture links, author and licence of up to 50 of them that name the query's face value
  (Commons gives picture links for at most 50 files a request: one search alone saw only its first 50 files). Errors (also "too many requests") give no pictures, never a failed search.
* `queries(...)`: what to search for, from OUR OWN data only (the LLM identification, the currency overview, the
  customer's words): no Numista data leaves the app. Commons search needs every word, so the queries are short.
* `pictures_for(item, found)`: program logic, local: which of the found files show this item. A file must name the
  item's face value and, if it names years, one in the item's years; a Pick number in the file name decides alone.
  Our LLM is not involved, and the Numista data used for matching stays in the app.
"""

from __future__ import annotations

import html
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import requests

from app.agent import countries
from app.agent.catalog import base_number, catalog_number
from app.domain.denomination import ISO_CODES, MULTIPLIERS, canonical_unit, item_value, names_meet, unit_of_record
from app.agent.schemas import CurrencyOverview, Identification, ItemDetails, ItemKind, Picture, SearchCriteria

log = logging.getLogger(__name__)

API = "https://commons.wikimedia.org/w/api.php"
DEFAULT_USER_AGENT = "banknote-finder/1.0 (Wikimedia Commons picture search)"
PAGE_SIZE = 50  # files whose pictures are asked for: one request (Commons' limit for picture links)
NAMES = 200  # file names a search reads first (one request), to choose those PAGE_SIZE from
THUMB_WIDTH = 480
MAX_QUERIES = 3  # per search (Wikimedia limits searches per client)
PARALLEL = 1  # one at a time: Commons answers parallel searches from one client "too busy" sooner
RETRY_AFTER = (1.0, 2.5)  # seconds before the 2nd and 3rd try when Commons search is "too busy"
PREFIX_NAMES = 50  # file names one prefix lookup reads
CACHE_SECONDS = 24 * 3600
CACHE_SIZE = 500


class PictureSource(Protocol):
    def search(self, query: str) -> list[Picture]: ...


def prefixes_of(query: str) -> list[str]:
    """File-name beginnings for a query that starts with a face value, as Commons files are often named: "10
    hryvnia", "10-Hryvnia". Used when the search is too busy (a prefix lookup does not use the search engine)."""
    words = query.split()
    if len(words) < 2 or not words[0][:1].isdigit():
        return []
    head = words[:2]
    return list(dict.fromkeys([f"{head[0]} {head[1].lower()}", "-".join([head[0], head[1].capitalize()])]))


class CommonsPictures:
    """The Wikimedia Commons API. Its etiquette asks for a User-Agent naming the app and a contact
    (config COMMONS_USER_AGENT: built from the app's name and public contact); unnamed clients are
    throttled sooner."""

    def __init__(self, user_agent: str = "", timeout: float = 8.0, session: requests.Session | None = None,
                 clock=time.monotonic):
        self._session = session or requests.Session()
        self._session.headers["User-Agent"] = user_agent or DEFAULT_USER_AGENT
        self._timeout, self._clock = timeout, clock
        self._cache: dict[str, tuple[float, list[Picture]]] = {}
        self._lock = threading.Lock()

    def search(self, query: str) -> list[Picture]:
        key = query.lower()
        with self._lock:
            cached = self._cache.get(key)
            if cached and self._clock() - cached[0] < CACHE_SECONDS:
                return cached[1]
        listed = self._ask({"action": "query", "format": "json", "formatversion": "2", "list": "search",
                            "srsearch": f"{query} filetype:bitmap", "srnamespace": "6", "srlimit": str(NAMES),
                            "srprop": ""})
        if listed is None:  # the search is too busy: the files whose names begin like the query
            names = [n for prefix in prefixes_of(query) for n in self._names_from(prefix)]
            if not names:
                return []  # not cached: tried again next time
        else:
            names = [h["title"] for h in listed.get("search", []) if isinstance(h, dict) and h.get("title")]
        return self._pictures(key, _naming_the_value(query, list(dict.fromkeys(names)))[:PAGE_SIZE])

    def by_prefix(self, prefix: str) -> list[Picture]:
        """The files whose names begin with the prefix ("10UAH", "10-Hryvnia"): a lookup by name, not the search
        engine (never "too busy"). Case matters after the first letter."""
        prefix = " ".join(prefix.split())[:80]
        key = f"prefix:{prefix}"
        with self._lock:
            cached = self._cache.get(key)
            if cached and self._clock() - cached[0] < CACHE_SECONDS:
                return cached[1]
        return self._pictures(key, self._names_from(prefix)[:PAGE_SIZE]) if prefix else []

    def _names_from(self, prefix: str) -> list[str]:
        listed = self._ask({"action": "query", "format": "json", "formatversion": "2", "list": "allimages",
                            "aiprefix": prefix, "ailimit": str(PREFIX_NAMES)})
        found = (listed or {}).get("allimages", [])
        return [f"File:{i['name'].replace('_', ' ')}" for i in found if isinstance(i, dict) and i.get("name")]

    def _pictures(self, key: str, chosen: list[str]) -> list[Picture]:
        pages: list[dict] = []
        if chosen:
            described = self._ask({"action": "query", "format": "json", "formatversion": "2",
                                   "titles": "|".join(chosen), "prop": "imageinfo", "iiprop": "url|extmetadata",
                                   "iiurlwidth": str(THUMB_WIDTH), "iiextmetadatafilter": "LicenseShortName|Artist"})
            if described is None:
                return []
            pages = described.get("pages", [])
        order = {name: i for i, name in enumerate(chosen)}
        found = [p for p in (_picture(page) for page in sorted(pages, key=lambda p: order.get(p.get("title"), 1e9)))
                 if p]
        with self._lock:
            if len(self._cache) >= CACHE_SIZE:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = (self._clock(), found)
        return found

    def _ask(self, params: dict) -> dict | None:
        """The answer's "query" part; None on an error. Commons answers a busy search with HTTP 200 and an "error" (e.g.
        cirrussearch-too-busy-error), and too many requests with 429: both are tried once more."""
        for attempt in range(len(RETRY_AFTER) + 1):
            try:
                response = self._session.get(API, params=params, timeout=self._timeout)
                response.raise_for_status()
                body = response.json()
            except requests.HTTPError as error:
                problem = f"HTTP {error.response.status_code if error.response is not None else 'error'}"
            except (requests.RequestException, ValueError) as error:
                problem = type(error).__name__
            else:
                if "error" not in body:
                    return body.get("query", {})
                problem = body["error"].get("code", "error")
            if attempt < len(RETRY_AFTER):
                time.sleep(RETRY_AFTER[attempt])
        log.warning("Commons picture search failed: %s", problem)
        return None


def _naming_the_value(query: str, names: list[str]) -> list[str]:
    """The file names that name the query's face value (its first word: "10 hryvnia" keeps "10 Ukrainian hryvnia in
    2015 Obverse.jpg", not "100 hryvnia ..."), in Commons' order. A query without a face value keeps them all."""
    first = query.split()[0] if query.split() else ""
    wanted = values_in(first) if first[:1].isdigit() else set()
    return [n for n in names if not wanted or wanted & values_in(_name(n))]


def _picture(page: dict) -> Picture | None:
    info = (page.get("imageinfo") or [{}])[0]
    image, link = info.get("thumburl") or info.get("url"), info.get("descriptionurl")
    if not (image and link):
        return None
    meta = info.get("extmetadata", {})
    plain = lambda name: html.unescape(re.sub(r"<[^>]+>", "", meta.get(name, {}).get("value", ""))).strip()
    return Picture(file=page.get("title", ""), image=image, page=link, author=plain("Artist")[:200],
                   licence=plain("LicenseShortName")[:100], side=_side(page.get("title", "")))


def search_with_prefixes(source: PictureSource, queries_: list[str], prefixes: list[str] | None = None) -> list[Picture]:
    """The searches (`search_all`), then the files whose names begin with each prefix (a source without a prefix
    lookup: the searches only), each file once."""
    found = search_all(source, queries_)
    by_prefix = getattr(source, "by_prefix", None)
    if by_prefix is not None:
        seen = {p.image for p in found}
        for prefix in prefixes or []:
            found += [p for p in by_prefix(prefix) if p.image not in seen and not seen.add(p.image)]
    return found


def search_all(source: PictureSource, queries_: list[str]) -> list[Picture]:
    """The queries in parallel (a few at most); the files of all of them, each once, in the order found."""
    if not queries_:
        return []
    with ThreadPoolExecutor(max_workers=min(len(queries_), PARALLEL)) as pool:
        results = list(pool.map(source.search, queries_))
    seen, merged = set(), []
    for found in results:
        for picture in found:
            if picture.file not in seen:
                seen.add(picture.file)
                merged.append(picture)
    return merged


# --- What to search for: our own data only ----------------------------------------------------------------------
def _short_place(name: str) -> str:
    return re.sub(r"\s*\(.*?\)", "", name).strip()


def queries(kind: ItemKind, identifications: list[Identification], criteria: SearchCriteria,
            overview: CurrencyOverview | None = None) -> list[str]:
    """Short queries (Commons needs every word): "1000 hryvnia 2019", "1000 Ukraine banknote", "Karbovantsiv".
    The face value goes into every query of an identification that has one: without it, a currency and a year
    find dozens of other notes of that year (live, 19 Dec 2026: "Hryvnia 2019" matched none of 50 files)."""
    noun = "banknote" if kind == "banknote" else "coin"
    found: list[str] = []
    if overview is not None:
        found += [w for w in overview.catalog_words if w]
        found.append(f"{_short_place(overview.country)} {noun}")
    for one in identifications:
        unit = (one.currency or "").split()[-1:]  # "Ukrainian karbovanets" -> "karbovanets"
        value = _value_words(one.denomination)
        if value:
            found.append(" ".join(str(w) for w in (value, unit[0] if unit else noun, one.year_from) if w))
            if one.country:
                found.append(f"{value} {_short_place(one.country)} {noun}")
            continue
        if unit and one.year_from:
            found.append(f"{unit[0]} {one.year_from}")  # "karbovanets 1995"
        if one.country and one.year_from:
            found.append(f"{_short_place(one.country)} {noun} {one.year_from}")
    if not found:  # no identification: the customer's own words
        place = criteria.place_text or ""
        value = " ".join(v for v in (criteria.denomination, criteria.currency) if v)
        if value:
            found.append(f"{value} {noun}")
        if place:
            found.append(" ".join(str(v) for v in (place, noun, criteria.year_from) if v))
    unique = list(dict.fromkeys(q for q in (_once(q) for q in found) if q))
    return unique[:MAX_QUERIES]


def _once(query: str) -> str:
    """Each word once, case ignored, in its first place: a face value that already names its unit plus the
    currency gave "100 hryvnia hryvnia banknote", which Commons matched to nothing (live, 19 Dec 2026)."""
    seen: set[str] = set()
    words = []
    for word in query.split():
        if word.casefold() not in seen:
            seen.add(word.casefold())
            words.append(word)
    return " ".join(words)


def _value_words(denomination: str | None) -> str:
    """The face value as one word for a search: "1 000 000" / "1,000,000 Karbovantsiv" -> "1000000"; "" if none."""
    match = re.match(r"\s*(\d[\d\s.,']*)", denomination or "")
    if not match:
        return ""
    number = match.group(1).strip(" .,'")
    return re.sub(r"(?<=\d)[\s.,'](?=\d{3}(?!\d))", "", number) if _GROUPED.fullmatch(number) else number


# --- Which files show the item: local program logic ------------------------------------------------------------
_GROUPED = re.compile(r"\d{1,3}(?:([,.'\u2019 \u00a0\u202f])\d{3})(?:\1\d{3})*(?!\d)")
_NUMBER = re.compile(r"(?<![A-Za-z\d.,])(\d{1,3}(?:([,.'\u2019 \u00a0\u202f])\d{3})(?:\2\d{3})*(?!\d)|\d+(?:[.,]\d{1,2}(?!\d))?)")
_YEAR = re.compile(r"(?<!\d)(1[6-9]\d\d|20\d\d)(?!\d)")
_PICK = re.compile(r"(?<![A-Z])P-?#?(\d{1,4})[a-z]?(?!\d)")
_OBVERSE = re.compile(r"obverse|front|avers|recto|(?:^|[\s_\-(])[af](?=[\s_.)\-]|$)", re.I)
_REVERSE = re.compile(r"reverse|back|revers|verso|(?:^|[\s_\-(])[br](?=[\s_.)\-]|$)", re.I)
_NOT_THE_ITEM = re.compile(r"stamp|printing plate|detail|cropped|straps|bundle|wallet|counterfeit", re.I)
# A file about the other kind of item: a coin's for a banknote, a banknote's for a coin.
_COIN = re.compile(r"\bcoins?\b|\bsilver\b|\bgold\b|\bbimetal|\bmint\b|\bproof\b", re.I)
_NOTE = re.compile(r"banknote|\bbill\b|\bnotes?\b|\bpaper money", re.I)
_MONEY = re.compile(r"bill|banknote|\bnote|coin|kupon|coupon|[$€£¥₴₽]", re.I)  # a file about money
_GENERIC = {"banknote", "banknotes", "note", "notes", "coin", "coins", "bill", "series", "obverse", "reverse",
            "front", "back", "issue", "state", "bank", "national", "republic", "of", "the", "and", "jpg", "png"}


# A state's own name before its form in a file name: "Khorezm People's Soviet Republic", "Russian Empire".
_STATE_NOUNS = {"republic", "kingdom", "empire", "emirate", "khanate", "sultanate", "principality", "duchy",
                "confederation"}
_STATE_FORMS = {"people's", "people’s", "peoples", "soviet", "socialist", "democratic", "federative", "federal",
                "autonomous", "popular", "islamic", "arab"}


def unknown_states(name: str, own_country: str = "") -> list[str]:
    """States a file names that our country data does not know, so not our item's issuer: the capitalised words
    before "Republic", "Kingdom", "Empire", ... and its forms ("People's Soviet"). "25 Rubles - Khorezm People's
    Soviet Republic (1923)" -> ["Khorezm"]: its "Soviet" alone would name the Soviet Union. A known name
    ("Ukrainian People's Republic", "Central African Republic") or our item's own country is not one."""
    text = name.replace("_", " ")
    spans = list(re.finditer(r"[^\W\d_][\w'’]*", text))
    words = [m.group(0) for m in spans]

    def joined(k: int) -> bool:  # words k-1 and k are one phrase: only spaces between them
        return not text[spans[k - 1].end():spans[k].start()].strip()

    ours = _words(own_country)
    unknown = []
    for i, word in enumerate(words):
        if word.lower() not in _STATE_NOUNS or not word[0].isupper():
            continue
        end = i
        while end > 0 and joined(end) and words[end - 1].lower() in _STATE_FORMS:
            end -= 1
        start = end
        while start > 0 and joined(start) and words[start - 1][0].isupper() and not canonical_unit(
                words[start - 1]) and words[start - 1].lower() not in _GENERIC | _STATE_NOUNS | _STATE_FORMS:
            start -= 1
        own = " ".join(words[start:end])
        if not own or _words(own) & ours:
            continue
        if not (countries.find_places(own).countries or countries.find_places(f"{own} {word}").countries):
            unknown.append(own)
    return unknown


def _name(file: str) -> str:
    return re.sub(r"^File:|\.[A-Za-z0-9]+$", "", file)


def _side(file: str) -> str:
    name = _name(file)
    return "reverse" if _REVERSE.search(name) else "obverse" if _OBVERSE.search(name) else ""


side_of = _side  # also for the titles of the other open sources (app/integrations/open_sources.py)


def values_in(text: str) -> set[float]:
    """Face values a file name names: "1,000,000 Karbovantsiv", "UkraineP93b-5000Karbovantsiv", "$10 billion"."""
    found = set()
    for match in _NUMBER.finditer(text):
        raw = match.group(1)
        grouped = _GROUPED.fullmatch(raw)
        number = float(re.sub(r"\D", "", raw)) if grouped else float(raw.replace(",", "."))
        word = re.match(r"\s*([a-z]+)", text[match.end():].lower())
        found.add(number * MULTIPLIERS.get(word.group(1) if word else "", 1))
    return found


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[^\W\d_]{4,}", text.lower()) if w not in _GENERIC}


def _codes(text: str) -> set[str]:
    """Three-letter codes in a file name: "10UAH2015avers" -> {"uah"}, "100 RUB" -> {"rub"}."""
    return {w.lower() for w in re.findall(r"(?<![A-Za-z])[A-Z]{3}(?![a-z])", text)}


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[^\W\d_]{4,}", text.lower()) if w not in _GENERIC}


def pictures_for(item: ItemDetails, found: list[Picture]) -> list[Picture]:
    """The files that show this item: at most the front and the back."""
    return front_and_back(fitting(item, found))


def front_and_back(fitting_: list[Picture]) -> list[Picture]:
    front = [p for p in fitting_ if p.side == "obverse"][:1]
    back = [p for p in fitting_ if p.side == "reverse"][:1]
    return front + back or fitting_[:1]


def fitting(item: ItemDetails, found: list[Picture]) -> list[Picture]:
    """All files whose names fit this item (program logic), in the order Commons found them."""
    value = item_value(item.denomination, item.title)
    years = [int(y) for y in _YEAR.findall(item.years or "")]
    pick = catalog_number(item.catalog_ids.pick)
    pick = base_number(pick) if pick else None
    place = _stems(item.country)
    money = _stems(f"{item.currency} {item.title}") - place  # the currency's name
    # Its other forms ("hryvnia" / "hryven") and its ISO codes ("10UAH2015avers.jpg").
    money_words = _words(f"{item.currency} {item.title}") - _words(item.country)
    unit = canonical_unit(unit_of_record(item.denomination, item.title)) or canonical_unit(item.currency)
    codes = set(ISO_CODES.get(unit, ()))
    issuer = countries.identify_issuer(item.country)
    other_kind = _COIN if item.kind == "banknote" else _NOTE
    kept, dated = [], set()
    for picture in found:
        name = _name(picture.file)
        if _NOT_THE_ITEM.search(name) or other_kind.search(name.replace("_", " ")):
            continue
        picks = {base_number(p) for p in _PICK.findall(name)}
        if pick and picks:
            if pick in picks:
                kept.append(picture)
            continue
        if value is None or value not in values_in(name):
            continue
        named_years = [int(y) for y in _YEAR.findall(name)]
        if years and named_years and not any(min(years) <= y <= max(years) for y in named_years):
            continue
        if years and named_years:
            dated.add(picture.image)  # names a year of the item: before files without a year
        named_words = _stems(name)
        if not (money & named_words or names_meet(money_words, _words(name)) or codes & _codes(picture.file)
                or unit and any(canonical_unit(w) == unit for w in _words(name))  # "roubles" for "ruble"
                or place & named_words and _MONEY.search(name)):
            continue  # the currency, or the country and a word for money ("Ukraine-1992-Bill-100"), must be named
        named = countries.find_places(name.replace("_", " ").replace("-", " "))
        if issuer and named.countries and issuer not in named.countries:  # another country's note
            continue
        if unknown_states(name, item.country):  # a state we do not know: another issuer, whatever "Soviet" says
            continue
        kept.append(picture)
    return [p for p in kept if p.image in dated] + [p for p in kept if p.image not in dated]
