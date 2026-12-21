"""Shop offers for an identified item: two web search providers, each ONE model-callable tool (app/tools/builtin.py).

The goals agent (app/agent/goal_agent.py) or the question-answering agent decides whether to search, with which
provider and how exact the query is; this module only runs ONE provider request and reports a structured outcome:

    success | no_relevant_results | provider_unavailable | quota_exhausted | temporary_failure
    | insufficient_identification | already_searched | daily_limit_reached

There is NO automatic fallback from one provider to the other: when Tavily reports its credits used up, the agent sees
`quota_exhausted` and decides itself whether OpenRouter's web search is worth a try.

What is sent (`ShopFacts.query`): only the permitted identification facts, the same ones our picture searches use:
issuer, face value, currency, years, and a Pick / KM number only when the catalog record confirmed it
(`"catalogue number" in ref.checked`). Never Numista IDs, links or text, never the customer's messages, account or
photos. The model cannot pass a query of its own: it chooses `exact` or `broad`, the server builds the query.
The country is the customer's profile country (Settings; Germany by default): the provider's country setting and
the search words (in the country's language) target that market. Never inferred from the item or the device.

What comes back is untrusted web content. It is shown to the customer (title, link, site, a price exactly as the
page's snippet writes it, "completed auction" when the snippet says so) and kept with the chat so a reload does not
search again; the model only gets counts (never page text, so instructions on a web page cannot reach it).

Providers:
- Tavily (`TAVILY_API_KEY`, optional): `search_depth: basic` (1 credit), `country` boost, at most 8 results.
  HTTP 432/433: plan or pay-as-you-go limit reached -> quota_exhausted; 401 -> provider_unavailable;
  429 / 5xx / timeout -> temporary_failure.
- OpenRouter web search (the existing `OPENROUTER_API_KEY`): the `web` plugin with the Exa engine set explicitly
  (`engine: exa`), so OpenRouter sends the query to Exa; only the cited links (`url_citation` annotations) are
  used, the model's own text is dropped. HTTP 402: OpenRouter credits used up -> quota_exhausted.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import asdict, dataclass, field
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)

PREFERENCE = "country"  # models.Preferences key: the customer's profile country
DEFAULT = "DE"
DAILY_LIMIT = 20  # shop searches (provider requests) per customer and UTC day, across both providers
OUTCOMES = ("success", "no_relevant_results", "provider_unavailable", "quota_exhausted", "temporary_failure",
            "insufficient_identification", "already_searched", "daily_limit_reached")


@dataclass(frozen=True)
class Country:
    name: str
    tavily: str  # Tavily's `country` value
    domain: str  # the country's web domain: its shops first
    buy: str = "buy"  # the search words in the country's language
    banknote: str = "banknote"
    coin: str = "coin"


COUNTRIES: dict[str, Country] = {
    "AT": Country("Austria", "austria", ".at", "kaufen", "Banknote", "Münze"),
    "AU": Country("Australia", "australia", ".au"),
    "BE": Country("Belgium", "belgium", ".be", "kopen", "bankbiljet", "munt"),
    "CA": Country("Canada", "canada", ".ca"),
    "CH": Country("Switzerland", "switzerland", ".ch", "kaufen", "Banknote", "Münze"),
    "CZ": Country("Czechia", "czech republic", ".cz", "koupit", "bankovka", "mince"),
    "DE": Country("Germany", "germany", ".de", "kaufen", "Banknote", "Münze"),
    "DK": Country("Denmark", "denmark", ".dk", "køb", "pengeseddel", "mønt"),
    "ES": Country("Spain", "spain", ".es", "comprar", "billete", "moneda"),
    "FI": Country("Finland", "finland", ".fi", "osta", "seteli", "kolikko"),
    "FR": Country("France", "france", ".fr", "acheter", "billet", "pièce"),
    "GB": Country("United Kingdom", "united kingdom", ".uk"),
    "GR": Country("Greece", "greece", ".gr"),
    "HU": Country("Hungary", "hungary", ".hu", "vásárlás", "bankjegy", "érme"),
    "IE": Country("Ireland", "ireland", ".ie"),
    "IT": Country("Italy", "italy", ".it", "comprare", "banconota", "moneta"),
    "NL": Country("Netherlands", "netherlands", ".nl", "kopen", "bankbiljet", "munt"),
    "NO": Country("Norway", "norway", ".no", "kjøp", "seddel", "mynt"),
    "PL": Country("Poland", "poland", ".pl", "kupić", "banknot", "moneta"),
    "PT": Country("Portugal", "portugal", ".pt", "comprar", "nota", "moeda"),
    "RO": Country("Romania", "romania", ".ro", "cumpără", "bancnotă", "monedă"),
    "SE": Country("Sweden", "sweden", ".se", "köpa", "sedel", "mynt"),
    "SK": Country("Slovakia", "slovakia", ".sk", "kúpiť", "bankovka", "minca"),
    "UA": Country("Ukraine", "ukraine", ".ua", "купити", "банкнота", "монета"),
    "US": Country("United States", "united states", ".com"),
}
TIMEOUT = 12.0
MAX_RESULTS = 8
SHOWN = 6
NOT_SHOPS = ("wikipedia.org", "youtube.com", "reddit.com", "pinterest.", "facebook.com", "instagram.com",
             "tiktok.com", "x.com", "twitter.com", "numista.com")
EXCLUDED = ("wikipedia.org", "youtube.com", "reddit.com", "pinterest.com", "facebook.com", "instagram.com",
            "numista.com")
REPLICA = re.compile(r"\b(replica|reproduction|copy|copies|fantasy|souvenir|prop|kopie|nachbildung|nachdruck|"
                     r"faksimile|facsimile|reprodukce|kopia|fake)\b", re.I)
COMPLETED = re.compile(r"\b(sold|ended|auction ended|realized|realised|hammer price|verkauft|beendet|"
                       r"zuschlag|prodáno|vendu|venduto|vendido|sprzedane)\b", re.I)
_PRICE = re.compile(
    r"(?:(?P<sym>[€$£])\s?(?P<a>\d{1,3}(?:[.,\u00a0\u202f]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)"
    r"|(?P<b>\d{1,3}(?:[.,\u00a0\u202f]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)\s?"
    r"(?P<sym2>€|EUR|USD|GBP|CHF|PLN|UAH|CZK|Kč|zł|SEK|DKK|NOK|HUF)(?![A-Za-z]))")


def valid(code: object) -> bool:
    return isinstance(code, str) and code in COUNTRIES


def choices() -> list[dict]:
    return [{"code": code, "name": c.name} for code, c in sorted(COUNTRIES.items(), key=lambda c: c[1].name)]


def price_in(text: str) -> str | None:
    """The first price a snippet states ("€ 12,50", "12.50 EUR", "450 Kč"), as written; None without one."""
    match = _PRICE.search(text or "")
    if not match:
        return None
    if match.group("sym"):
        return f"{match.group('sym')}{match.group('a').strip()}"
    return f"{match.group('b').strip()} {match.group('sym2')}"


@dataclass(frozen=True)
class ShopFacts:
    """The permitted identification facts of one listed item (built by the server from our own data)."""

    kind: str  # banknote | coin
    name: str  # our own name, e.g. "25 Rubles 1923, RSFSR" (shown, and a fact for the history writer)
    issuer: str = ""
    denomination: str = ""
    currency: str = ""
    years: str = ""
    number: str = ""  # Pick / KM, only when the catalog record confirmed it

    @property
    def usable(self) -> bool:
        return bool(self.denomination and (self.issuer or self.currency))

    def query(self, country: Country, detail: str = "exact") -> str:
        noun = country.banknote if self.kind == "banknote" else country.coin
        if detail == "broad":
            words = [self.denomination, self.currency, self.issuer, noun, country.buy]
        else:
            words = [self.denomination, self.currency, self.issuer, self.years, self.number, noun, country.buy]
        seen, out = set(), []
        for word in " ".join(w for w in words if w).split():
            if word.casefold() not in seen:
                seen.add(word.casefold())
                out.append(word)
        return " ".join(out)[:200]

    def value_words(self) -> list[str]:
        """The face value's number(s), to tell an offer of this note from one of another value."""
        return re.findall(r"\d+(?:[.,]\d+)?", self.denomination or "")


@dataclass
class Offer:
    title: str
    url: str
    site: str
    price: str | None = None  # as the page wrote it, in its own currency
    completed: bool = False  # the snippet says the auction ended or the item was sold

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Attempt:
    """One provider request (or a refusal before one): what the tool reports to the model and keeps for the page."""

    provider: str
    outcome: str
    offers: list[Offer] = field(default_factory=list)
    found: int = 0  # pages the provider returned
    dropped: int = 0  # left out: not a shop, replica, another face value

    def observation(self) -> dict:
        """For the model: counts only (no page text; web pages are untrusted content)."""
        return {"provider": self.provider, "outcome": self.outcome, "pages_returned": self.found,
                "relevant_offers": len(self.offers), "left_out": self.dropped,
                "with_price": sum(1 for o in self.offers if o.price),
                "completed_auctions": sum(1 for o in self.offers if o.completed)}


class OfferSearch:
    """The two providers. `tavily()` / `openrouter()` each make at most one request; neither calls the other."""

    def __init__(self, tavily_key: str = "", openrouter_key: str = "", openrouter_url: str = "",
                 openrouter_model: str = "", session: requests.Session | None = None) -> None:
        self._tavily, self._openrouter = tavily_key, openrouter_key
        self._openrouter_url, self._model = openrouter_url.rstrip("/"), openrouter_model
        self._session = session or requests.Session()
        self.requests = 0  # provider requests made (tests, logs)
        self._lock = threading.Lock()

    def configured(self) -> dict[str, bool]:
        return {"tavily": bool(self._tavily), "openrouter": bool(self._openrouter)}

    def tavily(self, facts: ShopFacts, country_code: str, detail: str = "exact") -> Attempt:
        if not self._tavily:
            return Attempt("tavily", "provider_unavailable")
        country = COUNTRIES[country_code]
        self._count()
        try:
            response = self._session.post(
                "https://api.tavily.com/search", timeout=TIMEOUT,
                headers={"Authorization": f"Bearer {self._tavily}"},
                json={"query": facts.query(country, detail), "topic": "general", "search_depth": "basic",
                      "max_results": MAX_RESULTS, "country": country.tavily, "include_answer": False,
                      "include_raw_content": False, "exclude_domains": list(EXCLUDED)})
        except requests.RequestException as error:
            log.warning("tavily search failed: %s", type(error).__name__)
            return Attempt("tavily", "temporary_failure")
        failed = _status_outcome(response.status_code, {432: "quota_exhausted", 433: "quota_exhausted",
                                                        401: "provider_unavailable"})
        if failed:
            log.warning("tavily search: HTTP %s", response.status_code)
            return Attempt("tavily", failed)
        try:
            results = response.json().get("results") or []
        except (ValueError, AttributeError):
            return Attempt("tavily", "temporary_failure")
        pages = [(r.get("title"), r.get("url"), r.get("content")) for r in results if isinstance(r, dict)]
        return _attempt("tavily", pages, facts, country)

    def openrouter(self, facts: ShopFacts, country_code: str, detail: str = "exact") -> Attempt:
        if not self._openrouter:
            return Attempt("openrouter", "provider_unavailable")
        country = COUNTRIES[country_code]
        self._count()
        try:
            response = self._session.post(
                f"{self._openrouter_url}/chat/completions", timeout=TIMEOUT * 3,
                headers={"Authorization": f"Bearer {self._openrouter}"},
                json={"model": self._model, "max_tokens": 200,
                      "messages": [{"role": "user", "content": f"Online shops in {country.name}: "
                                                              f"{facts.query(country, detail)}. List shop pages."}],
                      "plugins": [{"id": "web", "engine": "exa", "max_results": MAX_RESULTS,
                                   "exclude_domains": list(EXCLUDED)}]})
        except requests.RequestException as error:
            log.warning("openrouter web search failed: %s", type(error).__name__)
            return Attempt("openrouter", "temporary_failure")
        failed = _status_outcome(response.status_code, {402: "quota_exhausted", 401: "provider_unavailable",
                                                        403: "provider_unavailable"})
        if failed:
            log.warning("openrouter web search: HTTP %s", response.status_code)
            return Attempt("openrouter", failed)
        try:
            message = (response.json().get("choices") or [{}])[0].get("message") or {}
        except (ValueError, AttributeError, IndexError):
            return Attempt("openrouter", "temporary_failure")
        pages = []
        for note in message.get("annotations") or []:
            cited = note.get("url_citation") if isinstance(note, dict) and note.get("type") == "url_citation" else None
            if isinstance(cited, dict):
                pages.append((cited.get("title"), cited.get("url"), cited.get("content")))
        return _attempt("openrouter", pages, facts, country)

    def _count(self) -> None:
        with self._lock:
            self.requests += 1


def _status_outcome(status: int, known: dict[int, str]) -> str | None:
    if status in known:
        return known[status]
    if status == 429 or status >= 500:
        return "temporary_failure"
    if status >= 400:
        return "provider_unavailable"
    return None


def _attempt(provider: str, pages: list[tuple], facts: ShopFacts, country: Country) -> Attempt:
    offers, dropped, seen = [], 0, set()
    values = facts.value_words()
    for title, url, content in pages:
        offer = _offer(title, url, content)
        text = f"{title or ''} {content or ''}"
        other_value = values and not any(re.search(rf"(?<![\d.,]){re.escape(v)}(?!\d)", text) for v in values)
        if offer is None or REPLICA.search(text) or other_value:
            dropped += 1
            continue
        if offer.site in seen:  # one page per site
            continue
        seen.add(offer.site)
        offers.append(offer)
    order = {id(o): i for i, o in enumerate(offers)}
    offers.sort(key=lambda o: (o.completed, not o.site.endswith(country.domain), o.price is None, order[id(o)]))
    return Attempt(provider, "success" if offers else "no_relevant_results", offers[:SHOWN], len(pages), dropped)


def _offer(title, url, content) -> Offer | None:
    if not isinstance(url, str) or not url.startswith("https://"):
        return None
    site = (urlparse(url).hostname or "").removeprefix("www.")
    if not site or any(bad in site for bad in NOT_SHOPS):
        return None
    title = " ".join(str(title or site).split())[:140]
    text = f"{title} {content or ''}"
    return Offer(title=title, url=url, site=site, price=price_in(text), completed=bool(COMPLETED.search(text)))
