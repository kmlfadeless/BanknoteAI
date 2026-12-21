"""Shop offers for an identified item: two web search providers, each ONE model-callable tool (app/tools/builtin.py).

The goals agent (app/agent/goal_agent.py) or the question-answering agent decides whether to search, with which
provider and which search strategy (market language or English, currency spelling, with or without the year and the
catalogue reference); this module runs ONE provider request, evaluates what came back and reports an outcome:

    relevant_offers_found | partial_matches_only | no_relevant_offers            (the provider answered)
    provider_unavailable | provider_quota_exhausted | temporary_failure          (it did not)
    insufficient_identification | already_searched | daily_limit_reached         (refused before a request)

A provider's HTTP 200 is NOT success: every page it returns is a CANDIDATE that is assessed before anything is shown.
There is no automatic fallback from one provider to the other: the agent reads the outcome and decides.

What is sent (`ShopFacts.query`): only permitted, validated identification facts: issuer, face value, a currency
spelling the server offers (our identification's own words or the market language's usual name), the year, a
catalogue reference only when it is verified (the catalog record's own Pick / KM number, or our model's one when the
record confirmed it; never a number our model merely guessed), "banknote"/"coin" and the purchase words of the
customer's profile country. Never Numista IDs, links or text, never the customer's messages, account or photos. The
model cannot pass a query of its own: it chooses among the strategy options, the server builds the words.

Candidate assessment (`assess`), in two layers:
1. Deterministic (title-based for conflicts, so page noise does not reject a good offer): a non-shop or reference site
   (encyclopaedias, government and central-bank sites); a search, category or article page by its URL; another face
   value next to a currency word; a year outside the item type's years; another catalogue number; the other item
   type (a coin for a banknote); replicas and souvenirs; sold or ended listings. A candidate needs POSITIVE evidence
   (our face value in its title, and our year or our catalogue reference) to be a relevant offer at all.
2. Semantic (`judge`, optional: one model call on the remaining candidates' titles and snippets, as untrusted data):
   is it a single offer (not a category page or an article), is it the same item, is it still on sale.
Only candidates that pass both are shown. One relevant offer is better than six weak ones; zero is an honest answer.

Prices: only for a relevant offer, only when its title and snippet state exactly ONE price (several prices: a list,
not one offer), never one next to shipping words; a starting bid is labelled as such. Otherwise no price is shown.

What comes back is untrusted web content. It is shown to the customer (title, link, site, a price as the page
writes it) and kept with the chat; the agents get only structured fields we computed (sites, matched facts, reason
codes), never page text, so instructions on a web page cannot reach them.

Providers:
- Tavily (`TAVILY_API_KEY`, optional): `search_depth: basic` (1 credit), `country` boost, at most 8 results.
  HTTP 432/433 -> provider_quota_exhausted; 401 -> provider_unavailable; 429 / 5xx / timeout -> temporary_failure.
- OpenRouter web search (the existing `OPENROUTER_API_KEY`): the `web` plugin with the Exa engine set explicitly
  (`engine: exa`): OpenRouter sends the query to Exa; only the cited links (`url_citation` annotations, Exa's
  results) are used, the model's own text is dropped. HTTP 402 -> provider_quota_exhausted.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from urllib.parse import parse_qs, urlparse

import requests

log = logging.getLogger(__name__)

PREFERENCE = "country"  # models.Preferences key: the customer's profile country
DEFAULT = "DE"
DAILY_LIMIT = 20  # shop searches (provider requests) per customer and UTC day, across both providers
OUTCOMES = ("relevant_offers_found", "partial_matches_only", "no_relevant_offers", "provider_unavailable",
            "provider_quota_exhausted", "temporary_failure", "insufficient_identification", "already_searched",
            "daily_limit_reached")
# The outcome kept with the chat for the pages (the website and the Android app read these older codes).
SHOWN_OUTCOME = {"relevant_offers_found": "success", "partial_matches_only": "no_relevant_results",
                 "no_relevant_offers": "no_relevant_results", "provider_quota_exhausted": "quota_exhausted"}
LANGUAGES = ("local", "english")


@dataclass(frozen=True)
class Country:
    name: str
    tavily: str  # Tavily's `country` value
    domain: str  # the country's web domain: its shops first
    buy: str = "for sale"  # the purchase words in the country's language
    banknote: str = "banknote"
    coin: str = "coin"
    lang: str = "en"


COUNTRIES: dict[str, Country] = {
    "AT": Country("Austria", "austria", ".at", "kaufen", "Banknote", "Münze", "de"),
    "AU": Country("Australia", "australia", ".au"),
    "BE": Country("Belgium", "belgium", ".be", "kopen", "bankbiljet", "munt", "nl"),
    "CA": Country("Canada", "canada", ".ca"),
    "CH": Country("Switzerland", "switzerland", ".ch", "kaufen", "Banknote", "Münze", "de"),
    "CZ": Country("Czechia", "czech republic", ".cz", "koupit", "bankovka", "mince", "cs"),
    "DE": Country("Germany", "germany", ".de", "kaufen", "Banknote", "Münze", "de"),
    "DK": Country("Denmark", "denmark", ".dk", "køb", "pengeseddel", "mønt", "da"),
    "ES": Country("Spain", "spain", ".es", "comprar", "billete", "moneda", "es"),
    "FI": Country("Finland", "finland", ".fi", "osta", "seteli", "kolikko", "fi"),
    "FR": Country("France", "france", ".fr", "acheter", "billet", "pièce", "fr"),
    "GB": Country("United Kingdom", "united kingdom", ".uk"),
    "GR": Country("Greece", "greece", ".gr"),
    "HU": Country("Hungary", "hungary", ".hu", "vásárlás", "bankjegy", "érme", "hu"),
    "IE": Country("Ireland", "ireland", ".ie"),
    "IT": Country("Italy", "italy", ".it", "comprare", "banconota", "moneta", "it"),
    "NL": Country("Netherlands", "netherlands", ".nl", "kopen", "bankbiljet", "munt", "nl"),
    "NO": Country("Norway", "norway", ".no", "kjøp", "seddel", "mynt", "no"),
    "PL": Country("Poland", "poland", ".pl", "kupić", "banknot", "moneta", "pl"),
    "PT": Country("Portugal", "portugal", ".pt", "comprar", "nota", "moeda", "pt"),
    "RO": Country("Romania", "romania", ".ro", "cumpără", "bancnotă", "monedă", "ro"),
    "SE": Country("Sweden", "sweden", ".se", "köpa", "sedel", "mynt", "sv"),
    "SK": Country("Slovakia", "slovakia", ".sk", "kúpiť", "bankovka", "minca", "sk"),
    "UA": Country("Ukraine", "ukraine", ".ua", "купити", "банкнота", "монета", "uk"),
    "US": Country("United States", "united states", ".com"),
}

# Currency names as collectors' shops write them, by market language (common currencies; others use our
# identification's own words). `aliases`: how our identification may write it. `code`: the ISO code shops use too.
CURRENCIES: tuple[dict, ...] = (
    {"aliases": ("hryvnia", "hryvnias", "hryven", "hryvnya", "hryvni", "hrywnja", "griwna", "гривня", "гривень"),
     "code": "UAH", "en": ("Hryvnia", "Hryven"), "de": ("Hrywnja", "Griwna"), "pl": ("hrywien", "hrywna"),
     "cs": ("hřiven",), "uk": ("гривень",)},
    {"aliases": ("ruble", "rubles", "rouble", "roubles", "rubel", "rubl", "рубль", "рублей"), "code": "RUB",
     "en": ("Rubles", "Roubles"), "de": ("Rubel",), "pl": ("rubli",), "cs": ("rublů",), "uk": ("рублів",)},
    {"aliases": ("dollar", "dollars"), "code": "", "en": ("Dollars",), "de": ("Dollar",), "fr": ("dollars",)},
    {"aliases": ("mark", "marks", "reichsmark", "deutsche mark"), "code": "", "en": ("Mark",), "de": ("Mark",)},
    {"aliases": ("zloty", "zlotych", "złotych", "złoty", "zlotys"), "code": "PLN", "en": ("Zloty", "Zlotych"),
     "de": ("Zloty",), "pl": ("złotych",)},
    {"aliases": ("koruna", "korun", "korunas", "koruny"), "code": "CZK", "en": ("Korun", "Koruna"),
     "de": ("Kronen",), "cs": ("korun",), "sk": ("korún",)},
    {"aliases": ("forint", "forints"), "code": "HUF", "en": ("Forint",), "de": ("Forint",), "hu": ("forint",)},
    {"aliases": ("dinar", "dinara", "dinars"), "code": "", "en": ("Dinara", "Dinars"), "de": ("Dinar",)},
    {"aliases": ("lira", "lire", "liras"), "code": "", "en": ("Lira", "Lire"), "de": ("Lira",), "it": ("lire",)},
    {"aliases": ("franc", "francs", "franken"), "code": "", "en": ("Francs",), "de": ("Franken", "Francs"),
     "fr": ("francs",)},
    {"aliases": ("yuan", "jiao", "renminbi"), "code": "CNY", "en": ("Yuan",), "de": ("Yuan",)},
    {"aliases": ("rupee", "rupees", "rupien"), "code": "INR", "en": ("Rupees",), "de": ("Rupien",)},
)
_MULTIPLIERS = ("thousand", "million", "millions", "billion", "billions", "trillion", "trillions", "tausend",
                "millionen", "milliarden", "billionen", "trillionen")

TIMEOUT = 12.0
MAX_RESULTS = 8
SHOWN = 6
JUDGED = 8  # candidates the semantic check sees at most
NOT_SHOPS = ("wikipedia.org", "wikimedia.org", "wikiwand.com", "youtube.com", "reddit.com", "facebook.com",
             "instagram.com", "tiktok.com", "x.com", "twitter.com", "numista.com", "quora.com")
EXCLUDED = ("wikipedia.org", "youtube.com", "reddit.com", "pinterest.com", "facebook.com", "instagram.com",
            "numista.com")
# Reference sites: governments, central banks and encyclopaedias describe banknotes, they do not sell them.
_REFERENCE_HOST = re.compile(r"(^|\.)(gov(\.[a-z]{2})?|gv\.at|admin\.ch|europa\.eu)$|(^|\.)bank\.gov\.|"
                             r"(central|national|bundes|reserve)-?bank|wiki|encyclop|(^|\.)nina\.az$")
_LIST_PATH = re.compile(r"/(search|suche|s|b|c|cat|category|categories|kategorie|kategorien|collections|browse|tag|"
                        r"tags|list|listing|shop-category|shops)(/|$)|(cat|category|search|maCategory|list)\.php$",
                        re.I)
_LIST_PARAMS = ("q", "query", "search", "searchstr", "_nkw", "keyword", "keywords", "s", "suche")
_ARTICLE_PATH = re.compile(r"/([^/]*blog[^/]*|news|article|articles|wiki|guide|guides|magazin|ratgeber|exchange|"
                           r"lexikon)(/|$)", re.I)
REPLICA = re.compile(r"\b(replica|reproduction|copy|copies|fantasy|souvenir|prop|kopie|nachbildung|nachdruck|"
                     r"faksimile|facsimile|reprodukce|kopia|fake)\b|сувенир|копия", re.I)
COMPLETED = re.compile(r"\b(sold out|this item (has been|was) sold|auction (has )?ended|listing (has )?ended|"
                       r"no longer available|ausverkauft|nicht mehr verfügbar|auktion beendet|angebot beendet|"
                       r"zuschlag|prodáno|vendu|venduto|vendido|sprzedane)\b|продано", re.I)
_NOTE_WORDS = re.compile(r"banknot|\bnote\b|\bnotes\b|schein|billet|bankovk|bankjegy|seddel|sedel|seteli|"
                         r"paper money|банкнот|купюр", re.I)
_COIN_WORDS = re.compile(r"\bcoins?\b|münze|munze|moneta|mince|pièce|érme|mønt|mynt|kolikko|монет", re.I)
_YEAR = re.compile(r"(?<!\d)(1[6-9]\d\d|20\d\d)(?!\d)")
_REF = {"banknote": re.compile(r"\b(?:pick|p)\s*[#.\-]?\s*(?:p\s*[\-.]?\s*)?(\d{1,4})\s*\.?\s*([a-z]{0,2})\b", re.I),
        "coin": re.compile(r"\bkm\s*[#.\-]?\s*(\d{1,4})\s*\.?\s*([a-z]{0,2})\b", re.I)}
_AMOUNT = r"\d{1,3}(?:[.,\u00a0\u202f]\d{3})*(?:[.,]\d{1,2})?(?!\d)|\d+(?:[.,]\d{1,2})?(?!\d)"
# A symbol before the amount ("€ 12,50", "US$ 20"; not "Z$100", a face value), or a code after it ("12,50 EUR").
_PRICE = re.compile(
    rf"(?:(?P<sym>US\$|[€£]|(?<![A-Za-z])\$)\s?(?P<a>{_AMOUNT})"
    rf"|(?<![\w.,])(?P<b>{_AMOUNT})\s?(?P<sym2>€|EUR|US\$|USD|GBP|CHF|PLN|UAH|CZK|Kč|zł|SEK|DKK|NOK|HUF)(?![A-Za-z]))")
# A shipping cost: "Versand: 4,90 €", "zzgl. Versand 4,90 €", "+ 7,50 EUR" (not a label such as "Worldwide shipping").
_SHIPPING = re.compile(r"((versand|shipping|postage|porto|delivery|lieferung|doprava|wysyłka)\s*(kosten|costs?)?\s*[:]"
                       r"|zzgl\.?\s*\S*|zuzüglich\s*\S*|\+)\s*$", re.I)
# Where a page lists other items: no price after this is the offer's.
_OTHER_ITEMS = re.compile(r"other items|similar items|related (items|products)|you may also like|more from this|"
                          r"weitere artikel|ähnliche artikel|andere artikel|das könnte|customers also", re.I)
_SHIPPING_AFTER = re.compile(r"\s*(shipping|versand|postage|porto|delivery|lieferung)\b", re.I)
_BID = re.compile(r"(starting bid|start(ing)? price|startpreis|mindestgebot|gebot|current bid|\bbid)\W*\S*\W*$", re.I)


def valid(code: object) -> bool:
    return isinstance(code, str) and code in COUNTRIES


def choices() -> list[dict]:
    return [{"code": code, "name": c.name} for code, c in sorted(COUNTRIES.items(), key=lambda c: c[1].name)]


def price_in(text: str, face_value: str = "", face_code: str = "") -> str | None:
    """The one price a text states ("€ 12,50", "12.50 EUR", "450 Kč"), as written; "(starting bid)" when it says
    so. None without a price, with several different prices (a list, not one offer), or for a shipping cost only.
    The same price in two currencies side by side ("164,52 EUR 179.99 US$") counts once (the first). The item's own
    face value in its own currency ("10 UAH" for a 10 hryvnia note) is not a price."""
    text = text or ""
    if cut := _OTHER_ITEMS.search(text):
        text = text[:cut.start()]
    found: list[tuple[str, bool]] = []
    last_end = -10
    for match in _PRICE.finditer(text):
        start, end = match.span()
        before = text[max(0, start - 30):start]
        amount = (match.group("a") or match.group("b")).strip()
        code = match.group("sym") or match.group("sym2")
        beside = start - last_end <= 3 and not text[last_end:start].strip()
        last_end = end
        if _SHIPPING.search(before) or _SHIPPING_AFTER.match(text, end) or beside:
            continue
        own = {"$", "US$", "USD"} if face_code == "$" else {face_code.upper()}
        if face_value and amount == face_value and code.upper() in own:
            continue
        value = f"{code}{amount}" if match.group("sym") else f"{amount} {code}"
        if value not in (f for f, _ in found):
            found.append((value, bool(_BID.search(before))))
    if len(found) != 1:
        return None
    value, bid = found[0]
    return f"{value} (starting bid)" if bid else value


def _norm(word: str) -> str:
    return " ".join((word or "").casefold().split())


def _ref_key(number: str) -> tuple[str, str] | None:
    """"P#119A", "P-119a", "Pick 119.A", "KM# 123" -> ("119", "a")."""
    match = re.search(r"(\d{1,4})\s*\.?\s*([A-Za-z]{0,2})\s*$", number or "")
    return (match.group(1), match.group(2).lower()) if match else None


@dataclass(frozen=True)
class ShopFacts:
    """The permitted identification facts of one listed item: our own identification, plus (from the catalog record
    in short-term memory, never persisted, logged or shown) a verified catalogue number and the type's years."""

    kind: str  # banknote | coin
    name: str  # our own name, e.g. "25 Rubles 1923, RSFSR" (shown, a fact for the history writer; never searched)
    issuer: str = ""
    denomination: str = ""  # "10 hryven", "100 Trillion Dollars"
    currency: str = ""  # "Hryvnia"
    years: str = ""  # our identification's year(s): "2013", "1961-1965"
    number: str = ""  # a VERIFIED Pick / KM number ("P#119A")
    type_years: str = ""  # the item type's years: another date of the same type is a partial match

    @property
    def value(self) -> str:
        """The face value's number and multiplier: "10", "100 Trillion"."""
        words = (self.denomination or "").split()
        if not words or not re.fullmatch(r"\d+(?:[.,]\d+)?", words[0]):
            return ""
        return " ".join(words[:2] if len(words) > 1 and words[1].casefold() in _MULTIPLIERS else words[:1])

    @property
    def unit(self) -> str:
        """The denomination's currency word ("hryven"), when it has one."""
        return " ".join((self.denomination or "").split()[len(self.value.split()):])

    @property
    def usable(self) -> bool:
        return bool(self.value and (self.issuer or self.currency or self.unit))

    def known_currency(self) -> dict:
        words = {_norm(self.currency), _norm(self.unit)}
        return next((c for c in CURRENCIES if words & set(c["aliases"])), {})

    def spellings(self, country: Country) -> list[str]:
        """The currency spellings the agent may choose from: the market language's usual names, English, and our
        identification's own words."""
        known = self.known_currency()
        out: list[str] = []
        for word in (*known.get(country.lang, ()), *known.get("en", ()), self.unit, self.currency):
            word = " ".join((word or "").split())
            if word and _norm(word) not in {_norm(w) for w in out} and not re.search(r"\d", word):
                out.append(word)
        return out[:5]

    def reference(self) -> tuple[str, str] | None:
        return _ref_key(self.number) if self.number else None

    def year_range(self, of_type: bool = False) -> tuple[int, int] | None:
        years = [int(y) for y in _YEAR.findall(self.years or "")]
        if of_type:
            years += [int(y) for y in _YEAR.findall(self.type_years or "")]
        return (min(years), max(years)) if years else None

    def query(self, country: Country, language: str = "local", spelling: str = "", with_year: bool = True,
              with_reference: bool = True) -> str:
        english = language == "english" or country.lang == "en"
        if not spelling or _norm(spelling) not in {_norm(w) for w in self.spellings(country)}:
            known = self.known_currency()
            spelling = next(iter(known.get("en" if english else country.lang, ())), "") or self.currency or self.unit
        noun = ("banknote" if self.kind == "banknote" else "coin") if english else (
            country.banknote if self.kind == "banknote" else country.coin)
        buy = "for sale" if english else country.buy
        years = self.year_range()
        year = str(years[0]) if with_year and years and years[0] == years[1] else ""
        reference = ""
        if with_reference and (key := self.reference()):
            if self.kind == "banknote":
                reference = f"P-{key[0]}{key[1].upper()}" if english else f"Pick {key[0]}{key[1].upper()}"
            else:
                reference = f"KM# {key[0]}{key[1]}"
        words = [self.issuer, self.value, spelling, year, reference, noun, buy]
        seen, out = set(), []
        for word in " ".join(w for w in words if w).split():
            if word.casefold() not in seen:
                seen.add(word.casefold())
                out.append(word)
        return " ".join(out)[:200]

    def price_code(self) -> str:
        """The item's own currency as prices write it (its face value is not a price)."""
        if "dollar" in f"{self.currency} {self.unit}".casefold():
            return "$"
        return self.known_currency().get("code", "")

    def currency_pattern(self) -> str:
        """A regex of currency words (known spellings, the ISO code) to find face values in a title."""
        known = self.known_currency()
        words = {w for k, v in known.items() if k not in ("code",) for w in v}
        words |= {self.currency, self.unit, known.get("code", "")}
        stems = sorted({re.escape(w.casefold()[:5]) for w in words if w and len(w) >= 3}, key=len, reverse=True)
        if "dollar" in f"{self.currency} {self.unit}".casefold():
            stems.append(r"z?\$")
        return "(?:" + "|".join(stems) + ")" if stems else ""


@dataclass
class Offer:
    title: str
    url: str
    site: str
    price: str | None = None  # as the page wrote it, in its own currency; None unless reliable for this offer
    completed: bool = False  # kept for chats saved earlier; sold or ended listings are no longer shown

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Candidate:
    """One page a provider returned and what we found out about it (our codes)."""

    title: str
    url: str
    site: str
    snippet: str = ""
    verdict: str = "open"  # relevant | partial | rejected
    reason: str = ""  # why rejected, or what is unsure for a partial match
    matches: list[str] = field(default_factory=list)  # value, issuer, year, catalogue_reference
    price: str | None = None

    def offer(self) -> Offer:
        return Offer(self.title, self.url, self.site, self.price)


@dataclass
class Attempt:
    """One provider request (or a refusal before one): what the tool reports to the model and keeps for the page."""

    provider: str
    outcome: str
    candidates: list[Candidate] = field(default_factory=list)
    judged: str = "not_needed"  # used | unavailable | not_needed

    @property
    def offers(self) -> list[Offer]:
        return [c.offer() for c in self.candidates if c.verdict == "relevant"][:SHOWN]

    def reasons(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.candidates:
            if c.verdict == "rejected":
                counts[c.reason] = counts.get(c.reason, 0) + 1
        return counts

    def observation(self) -> dict:
        """For the model: what we computed about the candidates (sites, matched facts, reason codes), never page
        text (web pages are untrusted content)."""
        relevant = [c for c in self.candidates if c.verdict == "relevant"]
        partial = [c for c in self.candidates if c.verdict == "partial"]
        return {"provider": self.provider, "outcome": self.outcome, "candidates_returned": len(self.candidates),
                "relevant_offers": [{"site": c.site, "matches": c.matches, "price_stated": bool(c.price)}
                                    for c in relevant[:SHOWN]],
                "partial_matches": [{"site": c.site, "matches": c.matches, "unsure": c.reason}
                                    for c in partial[:SHOWN]],
                "rejected": self.reasons(), "semantic_check": self.judged}

    def diagnostics(self) -> dict:
        """For the developer log: counts and reason codes only."""
        return {"candidates": len(self.candidates),
                "accepted": sum(1 for c in self.candidates if c.verdict == "relevant"),
                "partial": sum(1 for c in self.candidates if c.verdict == "partial"),
                "rejected": sum(1 for c in self.candidates if c.verdict == "rejected"),
                "reasons": self.reasons(), "semantic_check": self.judged}


# (item facts, candidates [{id, site, title, snippet}]) -> {id: {"page", "same_item", "status"}}
Judge = Callable[[dict, list[dict]], dict[int, dict]]


class OfferSearch:
    """The two providers. Each search makes at most one provider request; neither calls the other."""

    def __init__(self, tavily_key: str = "", openrouter_key: str = "", openrouter_url: str = "",
                 openrouter_model: str = "", session: requests.Session | None = None) -> None:
        self._tavily, self._openrouter = tavily_key, openrouter_key
        self._openrouter_url, self._model = openrouter_url.rstrip("/"), openrouter_model
        self._session = session or requests.Session()
        self.requests = 0  # provider requests made (tests, logs)
        self._lock = threading.Lock()

    def configured(self) -> dict[str, bool]:
        return {"tavily": bool(self._tavily), "openrouter": bool(self._openrouter)}

    def search(self, provider: str, facts: ShopFacts, country_code: str, query: str,
               judge: Judge | None = None) -> Attempt:
        pages = self.tavily(query, country_code) if provider == "tavily" else self.openrouter(query, country_code)
        if isinstance(pages, str):
            return Attempt(provider, pages)
        return assess(provider, pages, facts, COUNTRIES[country_code], judge)

    def tavily(self, query: str, country_code: str) -> list[tuple] | str:
        """The pages Tavily returned (title, url, snippet), or the failure's outcome code."""
        if not self._tavily:
            return "provider_unavailable"
        self._count()
        try:
            response = self._session.post(
                "https://api.tavily.com/search", timeout=TIMEOUT,
                headers={"Authorization": f"Bearer {self._tavily}"},
                json={"query": query, "topic": "general", "search_depth": "basic", "max_results": MAX_RESULTS,
                      "country": COUNTRIES[country_code].tavily, "include_answer": False,
                      "include_raw_content": False, "exclude_domains": list(EXCLUDED)})
        except requests.RequestException as error:
            log.warning("tavily search failed: %s", type(error).__name__)
            return "temporary_failure"
        failed = _status_outcome(response.status_code, {432: "provider_quota_exhausted",
                                                        433: "provider_quota_exhausted", 401: "provider_unavailable"})
        if failed:
            log.warning("tavily search: HTTP %s", response.status_code)
            return failed
        try:
            results = response.json().get("results") or []
        except (ValueError, AttributeError):
            return "temporary_failure"
        return [(r.get("title"), r.get("url"), r.get("content")) for r in results if isinstance(r, dict)]

    def openrouter(self, query: str, country_code: str) -> list[tuple] | str:
        """Exa's results through OpenRouter's web plugin (the cited links), or the failure's outcome code."""
        if not self._openrouter:
            return "provider_unavailable"
        country = COUNTRIES[country_code]
        self._count()
        try:
            response = self._session.post(
                f"{self._openrouter_url}/chat/completions", timeout=TIMEOUT * 3,
                headers={"Authorization": f"Bearer {self._openrouter}"},
                json={"model": self._model, "max_tokens": 200,
                      "messages": [{"role": "user", "content": f"Online shops in {country.name}: {query}. "
                                                              f"List shop pages."}],
                      "plugins": [{"id": "web", "engine": "exa", "max_results": MAX_RESULTS,
                                   "exclude_domains": list(EXCLUDED)}]})
        except requests.RequestException as error:
            log.warning("openrouter web search failed: %s", type(error).__name__)
            return "temporary_failure"
        failed = _status_outcome(response.status_code, {402: "provider_quota_exhausted", 401: "provider_unavailable",
                                                        403: "provider_unavailable"})
        if failed:
            log.warning("openrouter web search: HTTP %s", response.status_code)
            return failed
        try:
            message = (response.json().get("choices") or [{}])[0].get("message") or {}
        except (ValueError, AttributeError, IndexError):
            return "temporary_failure"
        pages = []
        for note in message.get("annotations") or []:
            cited = note.get("url_citation") if isinstance(note, dict) and note.get("type") == "url_citation" else None
            if isinstance(cited, dict):
                pages.append((cited.get("title"), cited.get("url"), cited.get("content")))
        return pages

    def _count(self) -> None:
        with self._lock:
            self.requests += 1


def query_key(provider: str, query: str, country_code: str) -> str:
    """A search already made in this chat (kept with the chat: a hash, not the words)."""
    return hashlib.sha256(f"{provider}|{country_code}|{_norm(query)}".encode()).hexdigest()[:16]


def _status_outcome(status: int, known: dict[int, str]) -> str | None:
    if status in known:
        return known[status]
    if status == 429 or status >= 500:
        return "temporary_failure"
    if status >= 400:
        return "provider_unavailable"
    return None


# --- Candidate assessment ----------------------------------------------------------------------------------------
def assess(provider: str, pages: list[tuple], facts: ShopFacts, country: Country,
           judge: Judge | None = None) -> Attempt:
    candidates: list[Candidate] = []
    seen: set[str] = set()
    for title, url, snippet in pages:
        candidate = _candidate(title, url, snippet)
        if candidate is None:
            continue
        candidates.append(candidate)
        _check(candidate, facts)
        if candidate.verdict != "rejected":
            if candidate.site in seen:  # one page per shop
                _reject(candidate, "same_site")
            seen.add(candidate.site)
    open_ = [c for c in candidates if c.verdict != "rejected"][:JUDGED]
    judged = "not_needed"
    if open_:
        judged = "unavailable"
        if judge is not None:
            try:
                verdicts = judge(_judge_facts(facts), [{"id": i, "site": c.site, "title": c.title,
                                                        "snippet": c.snippet[:300]} for i, c in enumerate(open_)])
            except Exception as error:  # the deterministic evidence alone decides then
                log.warning("offer check failed: %s", type(error).__name__)
            else:
                judged = "used"
                for i, c in enumerate(open_):
                    _apply_judgement(c, verdicts.get(i))
    for c in candidates:
        if c.verdict == "relevant":
            c.price = price_in(f"{c.title} {c.snippet}", facts.value.split()[0] if facts.value else "",
                               facts.price_code())
    order = {id(c): i for i, c in enumerate(candidates)}
    candidates.sort(key=lambda c: (c.verdict != "relevant", not c.site.endswith(country.domain), c.price is None,
                                   order[id(c)]))
    if any(c.verdict == "relevant" for c in candidates):
        outcome = "relevant_offers_found"
    elif any(c.verdict == "partial" for c in candidates):
        outcome = "partial_matches_only"
    else:
        outcome = "no_relevant_offers"
    return Attempt(provider, outcome, candidates, judged)


def _candidate(title, url, snippet) -> Candidate | None:
    if not isinstance(url, str) or not url.startswith(("https://", "http://")):
        return None
    site = (urlparse(url).hostname or "").removeprefix("www.")
    if not site:
        return None
    title = " ".join(str(title or site).split())[:140]
    return Candidate(title=title, url=url, site=site, snippet=" ".join(str(snippet or "").split())[:600])


def _reject(candidate: Candidate, reason: str) -> None:
    candidate.verdict, candidate.reason = "rejected", reason


def _not_a_shop(site: str) -> bool:
    return (any(site == bad or site.endswith("." + bad) for bad in NOT_SHOPS) or "pinterest." in site
            or bool(_REFERENCE_HOST.search(site)))


def _check(c: Candidate, facts: ShopFacts) -> None:
    """The deterministic layer: obvious conflicts, and the positive evidence a relevant offer needs."""
    if not c.url.startswith("https://"):
        return _reject(c, "not_https")
    if _not_a_shop(c.site):
        return _reject(c, "reference_site")
    parsed = urlparse(c.url)
    if _LIST_PATH.search(parsed.path) or any(p in parse_qs(parsed.query) for p in _LIST_PARAMS):
        return _reject(c, "search_or_category_page")
    if _ARTICLE_PATH.search(parsed.path):
        return _reject(c, "informational_page")
    if REPLICA.search(c.title) or REPLICA.search(c.snippet[:200]):
        return _reject(c, "replica_or_souvenir")
    if COMPLETED.search(f"{c.title} {c.snippet}"):
        return _reject(c, "completed_listing")
    if facts.kind == "banknote" and _COIN_WORDS.search(c.title) and not _NOTE_WORDS.search(c.title):
        return _reject(c, "wrong_item_type")
    if facts.kind == "coin" and _NOTE_WORDS.search(c.title) and not _COIN_WORDS.search(c.title):
        return _reject(c, "wrong_item_type")
    # Face value: numbers next to a currency word in the title ("50 Hrywnja", "UAH 10", "Z$100 Trillion").
    value = facts.value.split()[0] if facts.value else ""
    values = _face_values(c.title, facts.currency_pattern())
    if values and value not in values:
        return _reject(c, "other_denomination")
    if value in values or (value and re.search(rf"(?<![\d.,]){re.escape(value)}(?![\d.,])", c.title)
                           and _issuer_in(facts, c.title)):
        c.matches.append("value")
    if _issuer_in(facts, f"{c.title} {c.snippet}"):
        c.matches.append("issuer")
    # Year: the title's years against ours, then the type's (another date of the same type: a partial match).
    ours_years, type_years = facts.year_range(), facts.year_range(of_type=True)
    years = [int(y) for y in _YEAR.findall(c.title)]
    other_date = False
    if years and ours_years:
        if any(ours_years[0] <= y <= ours_years[1] for y in years):
            c.matches.append("year")
        elif type_years and any(type_years[0] <= y <= type_years[1] for y in years):
            other_date = True
        else:
            return _reject(c, "other_year")
    elif ours_years and any(ours_years[0] <= int(y) <= ours_years[1] for y in _YEAR.findall(c.snippet)):
        c.matches.append("year")
    # Catalogue reference (see ref_match): exact is strong evidence; the bare number of the type ("119" for 119A)
    # is weaker; another number, or another variety without our year, is a conflict when the title says so.
    ours = facts.reference()
    pattern = _REF.get(facts.kind)
    variety_differs = False
    if ours and pattern:
        in_title = [ref_match(ours, (m.group(1), m.group(2).lower())) for m in pattern.finditer(c.title)]
        if in_title and "exact" not in in_title and "number" not in in_title:
            if "other_variety" not in in_title or "year" not in c.matches:
                return _reject(c, "other_catalogue_number")
            variety_differs = True
        found = [ref_match(ours, (m.group(1), m.group(2).lower()))
                 for m in pattern.finditer(f"{c.title} {c.snippet}")]
        if "exact" in found:
            c.matches.append("catalogue_reference")
        elif "number" in found:
            c.matches.append("catalogue_number_only")
    if "value" not in c.matches:
        return _reject(c, "no_matching_face_value")
    if other_date:
        c.verdict, c.reason = "partial", "other_date_of_this_type"
    elif variety_differs:
        c.verdict, c.reason = "partial", "catalogue_variety_differs"
    elif "year" in c.matches or "catalogue_reference" in c.matches:
        c.verdict = "relevant"
    elif "catalogue_number_only" in c.matches:
        c.verdict, c.reason = "partial", "reference_less_specific"
    else:
        c.verdict, c.reason = "partial", "issue_not_stated"
    return None


def ref_match(ours: tuple[str, str], found: tuple[str, str]) -> str:
    """How a seller's Pick / KM number compares with our verified one, as (number, letters) in lower case (sellers
    write "119A", "119a", "P-119.a" alike, and add a signature or date letter: "119Ac").
    exact: the same number and letters, or ours with more letters ("119Ac" for our 119A; "91a" for our 91);
    number: the same number but less specific ("119" for our 119A: maybe another type, so only weak evidence);
    other_variety: the same number with other letters ("119b" for our 119A);
    other_number: another number."""
    if found[0] != ours[0]:
        return "other_number"
    if found[1].startswith(ours[1]):
        return "exact"
    if ours[1].startswith(found[1]):
        return "number"
    return "other_variety"


def _face_values(title: str, currency: str) -> set[str]:
    """Numbers next to a currency word in a title (years are not face values)."""
    if not currency:
        return set()
    found = set()
    for match in re.finditer(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(?:[A-Za-zÀ-ž]+\s+)?" + currency, title, re.I):
        found.add(match.group(1))
    for match in re.finditer(currency + r"\w*\s?(\d+(?:[.,]\d+)?)(?![\d.,])", title, re.I):
        found.add(match.group(1))
    return {v for v in found if not _YEAR.fullmatch(v)}


def _issuer_in(facts: ShopFacts, text: str) -> bool:
    folded = text.casefold()
    return any(w.casefold()[:5] in folded for w in (facts.issuer, facts.currency, facts.unit) if w)


def _judge_facts(facts: ShopFacts) -> dict:
    """What the semantic check is told about the item: our own identification (no catalog data)."""
    return {"kind": facts.kind, "issuer": facts.issuer, "face_value": facts.denomination,
            "currency": facts.currency, "years": facts.years}


def _apply_judgement(c: Candidate, verdict: dict | None) -> None:
    if not isinstance(verdict, dict):  # not judged: deterministic evidence alone is not enough to show it
        if c.verdict == "relevant":
            c.verdict, c.reason = "partial", "not_checked"
        return None
    page, same, status = verdict.get("page"), verdict.get("same_item"), verdict.get("status")
    if page == "category_or_search":
        return _reject(c, "search_or_category_page")
    if page == "article_or_reference":
        return _reject(c, "informational_page")
    if page != "single_offer":
        return _reject(c, "not_an_offer")
    if same == "no":
        return _reject(c, "other_item")
    if status == "sold_or_ended":
        return _reject(c, "completed_listing")
    if same != "yes" and c.verdict == "relevant":
        c.verdict, c.reason = "partial", "unclear_issue"
    return None
