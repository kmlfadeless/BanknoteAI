"""Where to buy a listed item: shop pages found by a web search, in the customer's country.

Asked only when the customer said they want to buy one (the choice at the start of the chat): the website and the
app then show the offers for the first result at once, and a "Where to buy" button under the others.

What is sent: OUR OWN name of the item (our model's identification, e.g. "10 Billion Dollars 2008, Zimbabwe") and
the kind, never Numista data, never anything about the customer; the customer's country (a setting, Germany by
default) only as the search's country. What comes back is shown, never saved: page title, link, the site, and a
price when the page's own snippet states one (read by program logic, not by a model).

Providers, in order:
1. Tavily (`TAVILY_API_KEY`): one basic search (1 credit), results boosted from the country;
2. when Tavily is not configured, its credits or limits are used up (401, 429, 432, 433) or it fails: OpenRouter's
   web search (the existing `OPENROUTER_API_KEY`; Exa, about $0.007 per search plus a few tokens). Only the
   links it cites are used (`url_citation` annotations); the model's own text is dropped. Exa cannot be limited to
   a country: the country is named in the request, and pages on the country's domain come first.
Answers are cached in memory for an hour per (name, kind, country). Errors are logged by type only.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import asdict, dataclass
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)

PREFERENCE = "offers_country"  # models.Preferences key
DEFAULT = "DE"
# The countries a customer may choose: code -> (name shown, Tavily's country value, the country's web domain).
COUNTRIES: dict[str, tuple[str, str, str]] = {
    "AT": ("Austria", "austria", ".at"), "BE": ("Belgium", "belgium", ".be"), "CA": ("Canada", "canada", ".ca"),
    "CH": ("Switzerland", "switzerland", ".ch"), "DE": ("Germany", "germany", ".de"),
    "DK": ("Denmark", "denmark", ".dk"), "ES": ("Spain", "spain", ".es"), "FI": ("Finland", "finland", ".fi"),
    "FR": ("France", "france", ".fr"), "GB": ("United Kingdom", "united kingdom", ".uk"),
    "GR": ("Greece", "greece", ".gr"), "HU": ("Hungary", "hungary", ".hu"), "IE": ("Ireland", "ireland", ".ie"),
    "IT": ("Italy", "italy", ".it"), "NL": ("Netherlands", "netherlands", ".nl"), "NO": ("Norway", "norway", ".no"),
    "PL": ("Poland", "poland", ".pl"), "PT": ("Portugal", "portugal", ".pt"), "RO": ("Romania", "romania", ".ro"),
    "SE": ("Sweden", "sweden", ".se"), "UA": ("Ukraine", "ukraine", ".ua"),
    "US": ("United States", "united states", ".com"),
    "AU": ("Australia", "australia", ".au"),
}
TIMEOUT = 12.0
CACHE_SECONDS = 3600
CACHE_SIZE = 200
MAX_RESULTS = 8
SHOWN = 6
NOT_SHOPS = ("wikipedia.org", "youtube.com", "reddit.com", "pinterest.", "facebook.com", "instagram.com",
             "tiktok.com", "x.com", "twitter.com")
FALLBACK_STATUSES = (401, 429, 432, 433, 434)
_PRICE = re.compile(
    r"(?:(?P<sym>[€$£])\s?(?P<a>\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)"
    r"|(?P<b>\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)\s?(?P<sym2>€|EUR|USD|GBP|CHF|PLN|UAH|zł))")


def valid(code: object) -> bool:
    return isinstance(code, str) and code in COUNTRIES


def choices() -> list[dict]:
    return [{"code": code, "name": name} for code, (name, _, _) in sorted(COUNTRIES.items(), key=lambda c: c[1][0])]


def price_in(text: str) -> str | None:
    """The first price a snippet states ("€ 12,50", "12.50 EUR", "$8"), as written; None without one."""
    match = _PRICE.search(text or "")
    if not match:
        return None
    if match.group("sym"):
        return f"{match.group('sym')}{match.group('a').strip()}"
    return f"{match.group('b').strip()} {match.group('sym2')}"


@dataclass
class Offer:
    title: str
    url: str
    site: str
    price: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class OfferSearch:
    def __init__(self, tavily_key: str = "", openrouter_key: str = "", openrouter_url: str = "",
                 openrouter_model: str = "", session: requests.Session | None = None, clock=time.monotonic):
        self._tavily, self._openrouter = tavily_key, openrouter_key
        self._openrouter_url, self._model = openrouter_url.rstrip("/"), openrouter_model
        self._session, self._clock = session or requests.Session(), clock
        self._cache: dict[tuple, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        return bool(self._tavily or self._openrouter)

    def search(self, name: str, kind: str, country: str) -> dict:
        """{"offers": [Offer dicts], "source": "tavily" | "openrouter" | None, "country": name shown}."""
        code = country if valid(country) else DEFAULT
        key = (name.lower(), kind, code)
        with self._lock:
            cached = self._cache.get(key)
            if cached and self._clock() - cached[0] < CACHE_SECONDS:
                return cached[1] | {"cached": True}
        query = f"buy {name} {kind}"
        found, source = None, None
        if self._tavily:
            found = self._from_tavily(query, code)
            source = "tavily" if found is not None else None
        if found is None and self._openrouter:
            found = self._from_openrouter(query, code)
            source = "openrouter" if found is not None else None
        answer = {"offers": [o.to_dict() for o in _rank(found or [], code)], "source": source,
                  "country": COUNTRIES[code][0]}
        if found is not None:  # a failure is not cached: tried again next time
            with self._lock:
                if len(self._cache) >= CACHE_SIZE:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[key] = (self._clock(), answer)
        return answer

    def _from_tavily(self, query: str, code: str) -> list[Offer] | None:
        try:
            response = self._session.post(
                "https://api.tavily.com/search", timeout=TIMEOUT,
                headers={"Authorization": f"Bearer {self._tavily}"},
                json={"query": query, "topic": "general", "search_depth": "basic", "max_results": MAX_RESULTS,
                      "country": COUNTRIES[code][1], "include_answer": False, "exclude_domains": list(_EXCLUDED)})
            if response.status_code in FALLBACK_STATUSES:
                log.warning("tavily unavailable: HTTP %s", response.status_code)
                return None
            response.raise_for_status()
            results = response.json().get("results") or []
        except (requests.RequestException, ValueError, AttributeError) as error:
            log.warning("tavily search failed: %s", type(error).__name__)
            return None
        return [o for o in (_offer(r.get("title"), r.get("url"), r.get("content")) for r in results
                            if isinstance(r, dict)) if o]

    def _from_openrouter(self, query: str, code: str) -> list[Offer] | None:
        country = COUNTRIES[code][0]
        try:
            response = self._session.post(
                f"{self._openrouter_url}/chat/completions", timeout=TIMEOUT * 3,
                headers={"Authorization": f"Bearer {self._openrouter}"},
                json={"model": self._model, "max_tokens": 200,
                      "messages": [{"role": "user", "content": f"Find online shops in {country} where one can "
                                                              f"{query}. List the shop pages."}],
                      "plugins": [{"id": "web", "engine": "exa", "max_results": MAX_RESULTS,
                                   "exclude_domains": list(_EXCLUDED)}]})
            response.raise_for_status()
            message = (response.json().get("choices") or [{}])[0].get("message") or {}
        except (requests.RequestException, ValueError, AttributeError, IndexError) as error:
            log.warning("openrouter web search failed: %s", type(error).__name__)
            return None
        offers = []
        for note in message.get("annotations") or []:
            cited = note.get("url_citation") if isinstance(note, dict) and note.get("type") == "url_citation" else None
            if isinstance(cited, dict) and (offer := _offer(cited.get("title"), cited.get("url"),
                                                            cited.get("content"))):
                offers.append(offer)
        return offers


_EXCLUDED = ("wikipedia.org", "youtube.com", "reddit.com", "pinterest.com", "facebook.com", "instagram.com")


def _offer(title, url, content) -> Offer | None:
    if not isinstance(url, str) or not url.startswith("https://"):
        return None
    site = (urlparse(url).hostname or "").removeprefix("www.")
    if not site or any(bad in site for bad in NOT_SHOPS):
        return None
    title = " ".join(str(title or site).split())[:140]
    return Offer(title=title, url=url, site=site, price=price_in(f"{title} {content or ''}"))


def _rank(offers: list[Offer], code: str) -> list[Offer]:
    """One page per site; pages on the country's own domain first, then with a price, in the search's order."""
    seen, unique = set(), []
    for offer in offers:
        if offer.site not in seen:
            seen.add(offer.site)
            unique.append(offer)
    domain = COUNTRIES[code][2]
    order = {id(o): i for i, o in enumerate(unique)}
    unique.sort(key=lambda o: (not o.site.endswith(domain), o.price is None, order[id(o)]))
    return unique[:SHOWN]
