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
   is it a single offer (not a category page or an article), is it the same item, is it still on sale, can a
   customer in the profile country buy it (seller market).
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

import contextlib
import hashlib
import json
import logging
import re
import threading
from datetime import date
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TypeGuard
from urllib.parse import parse_qs, urlparse

import requests
from langchain_core.callbacks import dispatch_custom_event

from app.domain import denomination

log = logging.getLogger(__name__)

PREFERENCE = "country"  # models.Preferences key: the customer's profile country
DEFAULT = "DE"
# Shop searches (provider requests) per customer and UTC day, across both providers: only for an
# allowance that names no limit of its own (tests). The app's limit is limits.shop_searches in config.yaml.
DAILY_LIMIT = 100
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
# Can a customer in the profile country buy it? The semantic check reads it from each page (OFFER_CHECK `market`):
# local (seller in the country), ships_here (a seller elsewhere that states it ships there), unknown (the page does
# not say: shown, labelled). A page stating that the seller does not sell or ship there is left out.
MARKETS = ("local", "ships_here", "unknown")
# How well a shown offer fits the item. exact_issue: we know the face value (0 counts) and the listing states our
# year or our verified catalogue number;
# same_type: the face value, issuer and currency fit and the semantic check found it the same design or type, but
# the year or variant cannot be confirmed (no year of ours, or the listing does not state it): shown, labelled.
FITS = ("exact_issue", "same_type")
_MARKET_OF = {"seller_in_country": "local", "ships_to_country": "ships_here"}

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
# Copies of another item. A souvenir, commemorative, fantasy or token issue is a kind of item of its own (a Zero
# Euro Souvenir note is genuine): the semantic check decides whether it is the customer's item, never this pattern.
REPLICA = re.compile(r"\b(replica|reproduction|copy|copies|prop|kopie|nachbildung|nachdruck|"
                     r"faksimile|facsimile|reprodukce|kopia|fake)\b|копия", re.I)
COMPLETED = re.compile(r"\b(sold out|this item (has been|was) sold|auction (has )?ended|listing (has )?ended|"
                       r"no longer available|ausverkauft|nicht mehr verfügbar|auktion beendet|angebot beendet|"
                       r"zuschlag|prodáno|vendu|venduto|vendido|sprzedane)\b|продано", re.I)
_NOTE_WORDS = re.compile(r"banknot|\bnote\b|\bnotes\b|schein|billet|bankovk|bankjegy|seddel|sedel|seteli|"
                         r"paper money|банкнот|купюр", re.I)
_COIN_WORDS = re.compile(r"\bcoins?\b|münze|munze|moneta|mince|pièce|érme|mønt|mynt|kolikko|монет", re.I)
_YEAR = re.compile(r"(?<!\d)(1[6-9]\d\d|20\d\d)(?!\d)")
_REF = {"banknote": re.compile(r"\b(?:pick|p)\s*[#.\-]?\s*(?:p\s*[\-.]?\s*)?(\d{1,4})\s*\.?\s*([a-z]{0,2})\b", re.I),
        "coin": re.compile(r"\bkm\s*[#.\-]?\s*(\d{1,4})\s*\.?\s*([a-z]{0,2})\b", re.I)}
# A figure with thousands separators, one kind in one figure: "1.250", "1,250", "1'250", "1 250". Whether a plain space
# separates thousands or two numbers ("P-119 250 UAH") is for the caller to decide.
_GROUPED = "(?:" + "|".join(rf"\d{{1,3}}(?:{s}\d{{3}})+" for s in (r"\.", ",", "['’]", "[\u00a0\u202f]", " ")) + ")"
# Never a part of a longer figure: no price is better than "250 Kč" for "1 250 Kč".
_WHOLE = r"(?![.,'’]?\d)"
_AMOUNT = rf"{_GROUPED}(?:[.,]\d{{1,2}})?{_WHOLE}|\d+(?:[.,]\d{{1,2}})?{_WHOLE}"
_FIGURE = rf"(?:{_GROUPED}(?!\d)|\d+(?:[.,]\d+)?)"
_BEFORE_REFERENCE = re.compile(r"(?:\b(?:pick|p|km|ref|lot)\b\.?|[#/-])\s*$", re.I)  # the figure after it is no amount
# A symbol before the amount ("€ 12,50", "US$ 20"; not "Z$100", a face value), or a code after it ("12,50 EUR").
_PRICE = re.compile(
    rf"(?:(?P<sym>US\$|[€£]|(?<![A-Za-z])\$)\s?(?P<a>{_AMOUNT})"
    rf"|(?<![\w.,'’])(?P<b>{_AMOUNT})\s?(?P<sym2>€|EUR|US\$|USD|GBP|CHF|PLN|UAH|CZK|Kč|zł|SEK|DKK|NOK|HUF)(?![A-Za-z]))")
# A shipping cost: "Versand: 4,90 €", "zzgl. Versand 4,90 €", "+ 7,50 EUR" (not a label such as "Worldwide shipping").
_SHIPPING = re.compile(r"((versand|shipping|postage|porto|delivery|lieferung|doprava|wysyłka)\s*(kosten|costs?)?\s*[:]"
                       r"|zzgl\.?\s*\S*|zuzüglich\s*\S*|\+)\s*$", re.I)
# Where a page lists other items: no price after this is the offer's.
_OTHER_ITEMS = re.compile(r"other items|similar items|related (items|products)|you may also like|more from this|"
                          r"weitere artikel|ähnliche artikel|andere artikel|das könnte|customers also", re.I)
_SHIPPING_AFTER = re.compile(r"\s*(shipping|versand|postage|porto|delivery|lieferung)\b", re.I)
_BID = re.compile(r"(starting bid|start(ing)? price|startpreis|mindestgebot|gebot|current bid|\bbid)\W*\S*\W*$", re.I)


def valid(code: object) -> TypeGuard[str]:
    return isinstance(code, str) and code in COUNTRIES


def choices() -> list[dict]:
    return [{"code": code, "name": c.name} for code, c in sorted(COUNTRIES.items(), key=lambda c: c[1].name)]


def price_in(text: str, face_value: str = "", face_code: str = "") -> str | None:
    """The one price a text states ("€ 12,50", "12.50 EUR", "450 Kč"), as written; "(starting bid)" when it says
    so. None without a price, with several different prices (a list, not one offer), or for a shipping cost only.
    The same price in two currencies side by side ("164,52 EUR 179.99 US$") counts once (the first). The item's own
    face value in its own currency ("10 UAH" for a 10 hryvnia note) is not a price. An amount that can be read in two
    ways ("100 250 Kč" for a 100 korun note) is none either."""
    text = text or ""
    if cut := _OTHER_ITEMS.search(text):
        text = text[:cut.start()]
    found: list[tuple[str, bool]] = []
    last_end = -10
    for match in _PRICE.finditer(text):
        start, end = match.span()
        before = text[max(0, start - 30):start]
        amount = match.group("a") or match.group("b")
        if " " in amount:  # a plain space, not a no-break one: one figure, or two?
            amount = _one_figure(amount, before, text[end:], face_value, bool(match.group("sym")))
            if amount is None:
                return None
        amount = " ".join(amount.split())
        code = match.group("sym") or match.group("sym2")
        beside = start - last_end <= 3 and not text[last_end:start].strip()
        last_end = end
        if _SHIPPING.search(before) or _SHIPPING_AFTER.match(text, end) or beside:
            continue
        own = {"$", "US$", "USD"} if face_code == "$" else {face_code.upper()}
        if face_value and denomination.amounts(amount) == denomination.amounts(face_value) and code.upper() in own:
            continue
        value = f"{code}{amount}" if match.group("sym") else f"{amount} {code}"
        if value not in (f for f, _ in found):
            found.append((value, bool(_BID.search(before))))
    if len(found) != 1:
        return None
    value, bid = found[0]
    return f"{value} (starting bid)" if bid else value


def _one_figure(amount: str, before: str, after: str, face_value: str, symbol_first: bool) -> str | None:
    """An amount whose figure may have plain spaces: "1 250" is one, but in "Pick 119 250 UAH" the first number is the
    catalogue number's. None when the text does not tell ("Bankovka 100 250 Kč", "€ 20 100 pcs")."""
    first, rest = amount.split(" ", 1)
    if symbol_first:
        return amount if re.search(r"[.,]\d\d?$", amount) or not re.match(r"\s*\w", after) else None
    if _BEFORE_REFERENCE.search(before):
        return rest
    return None if face_value and denomination.amounts(first) == denomination.amounts(face_value) else amount


def _norm(word: str) -> str:
    return " ".join((word or "").casefold().split())


def _ref_key(number: str) -> tuple[str, str] | None:
    """"P#119A", "P-119a", "Pick 119.A", "KM# 123" -> ("119", "a")."""
    match = re.search(r"(\d{1,4})\s*\.?\s*([A-Za-z]{0,2})\s*$", number or "")
    return (match.group(1), match.group(2).lower()) if match else None


MAX_FEATURE_WORDS = 5
_JOINING = frozenset("of the and de la le du des di da do der die das am von und y e et".split())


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
    type_years: str = ""  # the catalog entry's years (short-term memory; local checks only, never sent anywhere)
    design: tuple[str, ...] = ()  # our identification's front / back ("Portrait of Ivan Mazepa"): our own words

    def name_words(self) -> list[str]:
        """Distinctive names in our own identification's name ("Arktikugol" in "Spitsbergen Arktikugol token 1993"):
        capitalised words that are not its issuer, face value, currency, year or the kind of item. A place or an
        organisation the item names, as our model wrote it; never catalog text."""
        ordinary = self._ordinary_words()
        out: list[str] = []
        for word in re.findall(r"[^\W\d_]{4,}", self.name or ""):
            if word[0].isupper() and word not in out and not ordinary(word):
                out.append(word)
        return out[:3]

    def _ordinary_words(self) -> Callable[[str], bool]:
        """Is a word of our name only its issuer, face value, currency or the kind of item?"""
        known = {w.casefold() for w in re.findall(r"[^\W\d_]+", f"{self.issuer} {self.denomination} "
                                                                    f"{self.currency} {self.unit}")}
        money = self.currency_pattern()
        stems = {k[:5] for k in known if len(k) >= 4}  # "Dollars" for "Dollar", "Hryven" for "hryven"
        return lambda word: bool(word.casefold() in known or word.casefold()[:5] in stems
                                 or (money and re.fullmatch(money + r"\w*", word, re.I))
                                 or _NOTE_WORDS.search(word) or _COIN_WORDS.search(word))

    def name_phrases(self) -> list[str]:
        """The names of several words in our own identification's name, whole ("Brandenburger Tor", "Bank of England"):
        capitalised words that stand together, with the small words between them; none of them its issuer, face value,
        currency, year or the kind of item."""
        ordinary = self._ordinary_words()
        out: list[str] = []
        for part in re.split(r"[^\w\s'’.-]|\d+", self.name or ""):
            run: list[str] = []
            for word in [*part.split(), ""]:  # "": the end of the part closes the run
                name = bool(word) and word[0].isupper() and not ordinary(word)
                if name or (run and word.casefold() in _JOINING):
                    run.append(word)
                    continue
                while run and run[-1].casefold() in _JOINING:
                    run.pop()
                if 2 <= len(run) <= MAX_FEATURE_WORDS and " ".join(run) not in out:
                    out.append(" ".join(run))
                run = []
        return out[:3]

    def query_features(self) -> list[str]:
        """What the agent may choose a query's feature from: features(), a name of several words as one instead of its
        single words."""
        phrases = self.name_phrases()
        parts = {w for p in phrases for w in p.split()}
        return [*phrases, *(f for f in self.features() if f not in parts and f not in phrases)]

    def features(self) -> list[str]:
        """The identifying features the agent may put into a query (a name the item carries, a portrait, a motif, an
        inscription): our own identification's distinctive names and few words per side, never the catalog's text
        or the customer's messages."""
        out: list[str] = []
        for word in self.name_words():
            if not any(word.casefold() in _norm(side) for side in self.design):
                out.append(word)
        for side in self.design:
            for part in re.split(r"[;,/]| and ", side or ""):
                part = " ".join(part.split()).strip(" .")
                if 3 <= len(part) <= 60 and _norm(part) not in {_norm(p) for p in out}:
                    out.append(part)
        return out[:6]

    def feature_words(self, wanted: str) -> str:
        """The agent's feature, if all its words come from one of query_features() (it may shorten one: "Ivan Mazepa"
        from "Portrait of Ivan Mazepa"); "" otherwise."""
        words = " ".join(str(wanted or "").split())
        folded = {w.casefold() for w in words.split()}
        if not words or len(words) > 40 or len(folded) > MAX_FEATURE_WORDS:
            return ""
        for feature in self.query_features():
            if folded <= {w.casefold().strip(".,") for w in feature.split()}:
                return words
        return ""

    @property
    def value(self) -> str:
        """The face value's number and multiplier: "10", "100 Trillion", "1000000" (written "1 000 000")."""
        number, rest = self._stated()
        return " ".join(["".join(number.split()), *denomination.number_words(rest)]) if number else ""

    def _stated(self) -> tuple[str, str]:
        """Our denomination as (figure, the words after it); no figure: ("", all of it)."""
        text = (self.denomination or "").strip()
        match = re.match(rf"{_FIGURE}(?![.,/]|\s*\d)", text)
        return (match.group(), text[match.end():]) if match else ("", text)

    def amounts(self) -> frozenset[float]:
        """The number our face value means, to compare with a seller's spelling of it (both, if two are possible)."""
        number, rest = self._stated()
        return denomination.amounts(number, rest) if number else frozenset()

    @property
    def unit(self) -> str:
        """The denomination's currency word ("hryven"), when it has one."""
        number, rest = self._stated()
        words = rest.split() if number else (self.denomination or "").split()
        return " ".join(words[len(denomination.number_words(rest)) if number else 0:])

    @property
    def usable(self) -> bool:
        """Enough of our own identification for a meaningful shop search: a face value with its issuer or currency,
        or, without a face value (a token, an AI-only suggestion), the issuer with distinctive evidence: its years
        and what is shown, or two features. Nothing is invented for what is missing."""
        if self.value:
            return bool(self.issuer or self.currency or self.unit)
        features = self.features()
        return bool(self.issuer) and ((bool(self.years) and bool(features)) or len(features) >= 2)

    def missing(self) -> str:
        """What a shop search would need, in the customer's words (empty when usable)."""
        if self.usable:
            return ""
        if not self.issuer:
            return "the country or issuer"
        return "its face value, or its year and what is shown on it"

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

    def entry_range(self) -> tuple[int, int] | None:
        """The catalog entry's own years: tells apart two entries that share our identification (local only)."""
        years = [int(y) for y in _YEAR.findall(self.type_years or "")]
        return (min(years), max(years)) if years else None

    @property
    def open_range(self) -> bool:
        """"since 2010": still issued, no last year (not the year 2010 alone)."""
        return (self.years or "").strip().casefold().startswith("since")

    def year_range(self, of_type: bool = False) -> tuple[int, int] | None:
        years = [int(y) for y in _YEAR.findall(self.years or "")]
        if self.open_range and years:
            years.append(max(*years, date.today().year))
        if of_type:
            years += [int(y) for y in _YEAR.findall(self.type_years or "")]
        return (min(years), max(years)) if years else None

    def year_options(self) -> list[str]:
        """How the year may go into a query: "exact" only for one year; a range is written as a range ("range":
        "2004-2016") or left out ("none"), never replaced by one arbitrary year of it. The checks of the pages always
        use the whole range."""
        years = self.year_range()
        if years is None or self.open_range:  # an open range has no last year to write
            return ["none"]
        return ["exact", "none"] if years[0] == years[1] else ["range", "none"]

    def default_year(self) -> str:
        return "exact" if self.year_options()[0] == "exact" else "none"

    def year_words(self, strategy: str) -> str:
        years = self.year_range()
        if years is None or strategy not in self.year_options() or strategy == "none":
            return ""
        return str(years[0]) if strategy == "exact" else f"{years[0]}-{years[1]}"

    def fingerprint(self) -> str:
        """What a shop search can say about the item (the permitted facts a query is built from). Two results with
        the same fingerprint get the same queries: those cannot tell them apart."""
        return "|".join(_norm(v) for v in (self.kind, self.issuer, self.value, self.currency or self.unit,
                                           self.years, self.number))

    def query(self, country: Country, language: str = "local", spelling: str = "", with_year: bool | str = True,
              with_reference: bool = True, feature: str = "") -> str:
        """with_year: a year strategy (year_options), or True for the default one, False for none. feature: words of
        one of query_features() (checked by feature_words). The face value with its currency ("0 Euro") and the
        feature ("Brandenburger Tor") are phrases: they stay whole, whatever else says one of their words."""
        english = language == "english" or country.lang == "en"
        if not spelling or _norm(spelling) not in {_norm(w) for w in self.spellings(country)}:
            known = self.known_currency()
            spelling = next(iter(known.get("en" if english else country.lang, ())), "") or self.currency or self.unit
        noun = ("banknote" if self.kind == "banknote" else "coin") if english else (
            country.banknote if self.kind == "banknote" else country.coin)
        buy = "for sale" if english else country.buy
        strategy = with_year if isinstance(with_year, str) else (self.default_year() if with_year else "none")
        year = self.year_words(strategy)
        reference = ""
        if with_reference and (key := self.reference()):
            if self.kind == "banknote":
                reference = f"P-{key[0]}{key[1].upper()}" if english else f"Pick {key[0]}{key[1].upper()}"
            else:
                reference = f"KM# {key[0]}{key[1]}"
        *currency, unit = spelling.split() or [""]  # "Demo Dollar": "Demo" may be said already, "50 Dollar" is one phrase
        issuer, feature = self._issuer_words(), self.feature_words(feature)
        seen, out = set(), []
        for part, whole in ((issuer, False), (" ".join(currency), False), (f"{self.value} {unit}".strip(), True),
                            (year, False), (reference, False), (feature, True), (noun, False), (buy, False)):
            words = [w for w in part.split() if whole or w.casefold() not in seen]
            seen |= {w.casefold() for w in words}
            out += words
        return " ".join(out)[:200]

    def _issuer_words(self) -> str:
        """The issuer, without the face value and the kind of item when its name repeats them ("Zero euro souvenir
        notes" of a 0 euro note: "souvenir")."""
        value = {*self.value.casefold().split(), *(["zero"] if 0 in self.amounts() else [])}
        words = self.issuer.split()
        if not words or words[0].casefold() not in value:
            return self.issuer
        ordinary = value | {w.casefold() for w in f"{self.unit} {self.currency}".split()}
        return " ".join(w for w in words if w.casefold() not in ordinary
                        and not _NOTE_WORDS.search(w) and not _COIN_WORDS.search(w))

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
    market: str = "unknown"  # local | ships_here | unknown (MARKETS; sellers not serving the country are not shown)
    fit: str = "exact_issue"  # FITS: exact_issue, or same_type (value, issuer and design; the variant not confirmed)
    checked: bool = True  # False: the semantic page check was unavailable (availability, design, seller unread)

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

    market: str = "unknown"  # MARKETS
    page_market: str = "unknown"  # the semantic check's reading (OfferVerdict.market)
    fit: str = ""  # FITS, for a relevant one
    checked: bool = True  # the semantic check read this page (or none was needed)

    def offer(self) -> Offer:
        return Offer(self.title, self.url, self.site, self.price, market=self.market, fit=self.fit or "exact_issue",
                     checked=self.checked)


@dataclass
class Attempt:
    """One provider request (or a refusal before one): what the tool reports to the model and keeps for the page."""

    provider: str
    outcome: str
    candidates: list[Candidate] = field(default_factory=list)
    judged: str = "not_needed"  # used | reused | unavailable | not_needed
    verdicts: dict = field(default_factory=dict)  # url -> the semantic check's verdict (same facts: reusable)

    @property
    def offers(self) -> list[Offer]:
        return [c.offer() for c in self.candidates if c.verdict == "relevant"][:SHOWN]

    def reasons(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.candidates:
            if c.verdict == "rejected":
                counts[c.reason] = counts.get(c.reason, 0) + 1
        return counts

    def markets(self) -> dict[str, int]:
        """The shown offers by seller market (local, ships_here, unknown)."""
        counts: dict[str, int] = {}
        for offer in self.offers:
            counts[offer.market] = counts.get(offer.market, 0) + 1
        return counts

    def quality(self) -> dict:
        """What the agent needs to judge the offers, not only count them: how many are the exact item, how many
        are from sellers that serve the customer's country, what was left out for being elsewhere."""
        shown = [c for c in self.candidates if c.verdict == "relevant"][:SHOWN]
        markets = self.markets()
        return {"shown": len(shown),
                "exact_issue": sum(1 for c in shown if c.fit == "exact_issue"),
                "same_type_variant_unconfirmed": sum(1 for c in shown if c.fit == "same_type"),
                "page_not_checked": sum(1 for c in shown if not c.checked),
                "serving_profile_country": markets.get("local", 0) + markets.get("ships_here", 0),
                "seller_market_unknown": markets.get("unknown", 0),
                "left_out_not_available": self.reasons().get("not_available_to_country", 0),
                "partial": sum(1 for c in self.candidates if c.verdict == "partial")}

    def observation(self) -> dict:
        """For the model: what we computed about the candidates (sites, matched facts, seller market, reason
        codes), never page text (web pages are untrusted content)."""
        relevant = [c for c in self.candidates if c.verdict == "relevant"]
        partial = [c for c in self.candidates if c.verdict == "partial"]
        return {"provider": self.provider, "outcome": self.outcome, "candidates_returned": len(self.candidates),
                "relevant_offers": [{"site": c.site, "matches": c.matches, "fit": c.fit, "seller_market": c.market,
                                     "price_stated": bool(c.price)} for c in relevant[:SHOWN]],
                "partial_matches": [{"site": c.site, "matches": c.matches, "unsure": c.reason,
                                     "seller_market": c.market} for c in partial[:SHOWN]],
                "quality": self.quality(), "rejected": self.reasons(), "semantic_check": self.judged,
                "location_filter": GEO.get(self.provider, "none")}

    def diagnostics(self) -> dict:
        """For the developer log: counts and reason codes only."""
        return {"candidates": len(self.candidates),
                "accepted": sum(1 for c in self.candidates if c.verdict == "relevant"),
                "partial": sum(1 for c in self.candidates if c.verdict == "partial"),
                "rejected": sum(1 for c in self.candidates if c.verdict == "rejected"),
                "reasons": self.reasons(), "semantic_check": self.judged,
                "location_filter": GEO.get(self.provider, "none"), "markets": self.markets(),
                "quality": self.quality()}


# What each provider does with the profile country. Tavily's `country` raises the rank of the country's pages (a
# boost, not a filter; topic "general" only); OpenRouter's web plugin with Exa has no location option: the country
# is only named in the request text. Neither filters: the semantic check assesses each page's seller market.
GEO = {"tavily": "provider_country_boost", "openrouter": "query_text_only"}


# (item facts, candidates [{id, site, title, snippet}]) -> {id: {"page", "same_item", "status", "market"}}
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
        pages = self.fetch(provider, query, country_code)
        if isinstance(pages, str):
            return Attempt(provider, pages)
        return assess(provider, pages, facts, COUNTRIES[country_code], judge)

    def fetch(self, provider: str, query: str, country_code: str, sent: list | None = None) -> list[tuple] | str:
        """ONE provider request: the pages (title, url, snippet), or the failure's outcome code. The pages stay
        in memory for the goals step that asked (another result with the same query is checked on them too).
        sent: this call's own record of the requests it made (this instance is shared by every chat: its total
        counter cannot tell whose request it was)."""
        if provider == "tavily":
            return self.tavily(query, country_code, sent)
        return self.openrouter(query, country_code, sent)

    def tavily(self, query: str, country_code: str, sent: list | None = None) -> list[tuple] | str:
        """The pages Tavily returned (title, url, snippet), or the failure's outcome code."""
        if not self._tavily:
            return "provider_unavailable"
        self._count(sent)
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
        _report_usage("tavily_search", "tavily", None, "Tavily")
        try:
            results = response.json().get("results") or []
        except (ValueError, AttributeError):
            return "temporary_failure"
        return [(r.get("title"), r.get("url"), r.get("content")) for r in results if isinstance(r, dict)]

    def openrouter(self, query: str, country_code: str, sent: list | None = None) -> list[tuple] | str:
        """Exa's results through OpenRouter's web plugin (the cited links), or the failure's outcome code."""
        if not self._openrouter:
            return "provider_unavailable"
        country = COUNTRIES[country_code]
        self._count(sent)
        try:
            response = self._session.post(
                f"{self._openrouter_url}/chat/completions", timeout=TIMEOUT * 3,
                headers={"Authorization": f"Bearer {self._openrouter}"},
                json={"model": self._model, "max_tokens": 200, "usage": {"include": True},
                      "messages": [{"role": "user", "content": f"Online shops selling to customers in "
                                                              f"{country.name}: {query}. List single product pages."}],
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
            body = response.json()
            message = (body.get("choices") or [{}])[0].get("message") or {}
        except (ValueError, AttributeError, IndexError):
            _report_usage("openrouter_web_search", self._model, None)
            return "temporary_failure"
        _report_usage("openrouter_web_search", self._model, body.get("usage"), body.get("provider"))
        pages = []
        for note in message.get("annotations") or []:
            cited = note.get("url_citation") if isinstance(note, dict) and note.get("type") == "url_citation" else None
            if isinstance(cited, dict):
                pages.append((cited.get("title"), cited.get("url"), cited.get("content")))
        return pages

    def _count(self, sent: list | None = None) -> None:
        with self._lock:
            self.requests += 1
        if sent is not None:
            sent.append(1)


def _report_usage(role: str, model: str, usage: dict | None, provider: str | None = None) -> None:
    """A provider request made outside LangChain, for the message's usage (app/services/usage.py): OpenRouter's
    web search (model tokens and the plugin's charge, as OpenRouter reports its cost), a Tavily request (credits,
    no USD). Numbers only; outside a graph run nobody listens."""
    usage = usage if isinstance(usage, dict) else {}
    cost = usage.get("cost")
    cached, reasoning = usage.get("prompt_tokens_details"), usage.get("completion_tokens_details")
    with contextlib.suppress(Exception):  # no run to report to (a script, a test without callbacks)
        dispatch_custom_event("provider_usage", {
            "role": role, "model": model, "tokens_in": int(usage.get("prompt_tokens") or 0),
            "tokens_out": int(usage.get("completion_tokens") or 0),
            "provider": provider if isinstance(provider, str) else None,  # None: unknown, like the two below
            "tokens_cached": cached.get("cached_tokens") if isinstance(cached, dict) else None,
            "tokens_reasoning": reasoning.get("reasoning_tokens") if isinstance(reasoning, dict) else None,
            "cost_usd": float(cost) if isinstance(cost, (int, float)) else None,
            "credits": 1 if role == "tavily_search" else 0})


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
           judge: Judge | None = None, known: dict | None = None) -> Attempt:
    """known: the semantic check's verdicts (by URL) from the same pages checked for another result, given only
    when the check was told the same about the item (judge_key): reused, only pages without one are checked. The
    check unavailable: what our title checks accept is shown as `same_type`, `checked` False (not confirmed as a
    listing for sale, its design or its seller); a page the check ran on but left out is not shown, nor is one beyond
    the first JUDGED, which it never saw."""
    candidates: list[Candidate] = []
    for title, url, snippet in pages:
        candidate = _candidate(title, url, snippet)
        if candidate is None:
            continue
        candidates.append(candidate)
        _check(candidate, facts)
    open_ = [c for c in candidates if c.verdict != "rejected"]
    known = dict(known or {})  # only verdicts given for the same judging inputs (judge_key): see the goals agent
    todo = [c for c in open_[:JUDGED] if c.url not in known]
    judged = "reused" if open_ and not todo else "not_needed"
    if todo:
        judged = "unavailable"
        if judge is not None:
            try:
                answers = judge(_judge_facts(facts, country), [{"id": i, "site": c.site, "title": c.title,
                                                                "snippet": c.snippet[:300]}
                                                               for i, c in enumerate(todo)])
            except Exception as error:  # the deterministic evidence alone decides then
                log.warning("offer check failed: %s", type(error).__name__)
            else:
                judged = "used"
                known |= {c.url: answers[i] for i, c in enumerate(todo) if isinstance(answers.get(i), dict)}
    for c in open_:  # every one: a verdict, the check unavailable, or a page without a verdict (not shown)
        _apply_judgement(c, known.get(c.url), unavailable=judged == "unavailable" and c.url not in known)
    for c in candidates:
        if c.verdict == "relevant":
            c.price = price_in(f"{c.title}\n{c.snippet}", facts.value.split()[0] if facts.value else "",
                               facts.price_code())
        if c.verdict != "rejected":
            seller_market(c)
    _one_per_site(candidates)
    return Attempt(provider, _outcome(candidates), _ordered(candidates), judged,
                   {c.url: known[c.url] for c in open_ if c.url in known})


def judge_key(facts: ShopFacts, country: Country) -> str:
    """What the semantic check is told about the item (_judge_facts): its verdicts on a page are valid for another
    result only when these are the same (two entries of one identification: yes; another design: no)."""
    return hashlib.sha256(json.dumps(_judge_facts(facts, country), sort_keys=True).encode()).hexdigest()[:16]


def reassess(provider: str, kept: list[dict], facts: ShopFacts, country: Country, judged_for: str = "") -> Attempt:
    """The offers an earlier search showed for another result with the same search facts, checked again for THIS
    result (its catalog entry's years, its catalogue number): no provider request and no model call. Only what was
    shown is kept with a chat (title, link, site, price, seller market). Used only when the search's pages are no
    longer in short-term memory (the goals agent keeps them there for the other results with the same facts).
    judged_for: what the semantic check was told then (judge_key): its findings (a listing for sale, same type,
    seller market) count only when it is the same now; else only our own title checks: not checked."""
    trusted = bool(judged_for) and judged_for == judge_key(facts, country)
    candidates = []
    for offer in kept:
        c = _candidate(offer.get("title"), offer.get("url"), "")
        if c is None:
            continue
        _check(c, facts)
        if c.verdict != "rejected":
            c.price = offer.get("price")
            c.market = (offer.get("market") or "unknown") if trusted else "unknown"
            c.checked = trusted and offer.get("checked", True) is not False
            if (trusted and c.verdict == "partial" and c.reason == "issue_not_stated"
                    and offer.get("fit") == "same_type"):
                c.verdict, c.reason = "relevant", ""  # the semantic check found it the same type then
            if c.verdict == "relevant":  # never more certain than when it was shown, nor than our checks now
                exact = c.fit == "exact_issue" and offer.get("fit") != "same_type" and c.checked
                c.fit = "exact_issue" if exact else "same_type"
        candidates.append(c)
    return Attempt(provider, _outcome(candidates), _ordered(candidates), "kept_from_earlier_search")


def offer_rank(market: str, fit: str, price: str | None, checked: bool = True) -> tuple:
    """How good an offer is for the customer, lower first: sellers serving their country, the exact issue, a page
    our check read, a stated price. One key for choosing a shop's page, ordering the offers and combining searches."""
    return (MARKETS.index(market) if market in MARKETS else len(MARKETS), fit != "exact_issue", not checked,
            price is None)


def _candidate_rank(c: Candidate) -> tuple:
    return ({"relevant": 0, "partial": 1}.get(c.verdict, 2), *offer_rank(c.market, c.fit, c.price, c.checked))


def combine(earlier: list[dict], new: list[Offer]) -> list[Offer]:
    """The offers of one result after another search of the same run: both kept, one per listing and one per shop
    (the better by offer_rank; the earlier on a tie), best first, at most SHOWN."""
    best: dict[str, Offer] = {}
    for offer in [*(Offer(**{k: v for k, v in o.items() if k in Offer.__dataclass_fields__}) for o in earlier), *new]:
        kept = best.get(offer.site)
        if kept is None or offer_rank(offer.market, offer.fit, offer.price, offer.checked) < offer_rank(
                kept.market, kept.fit, kept.price, kept.checked):
            best[offer.site] = offer
    order = list(best.values())
    return sorted(order, key=lambda o: offer_rank(o.market, o.fit, o.price, o.checked))[:SHOWN]


def _one_per_site(candidates: list[Candidate]) -> None:
    """One page per shop: the best one by the same key as the final order (after all checks, so a better listing
    of the same marketplace, e.g. a local seller's, is not lost to an earlier, weaker one)."""
    best: dict[str, Candidate] = {}
    for c in candidates:
        if c.verdict == "rejected":
            continue
        key = _candidate_rank(c)
        kept = best.get(c.site)
        if kept is None or key < _candidate_rank(kept):
            if kept is not None:
                _reject(kept, "same_site")
            best[c.site] = c
        else:
            _reject(c, "same_site")


def _ordered(candidates: list[Candidate]) -> list[Candidate]:
    """Relevant offers first, sellers serving the customer's country before the others, with a price first."""
    order = {id(c): i for i, c in enumerate(candidates)}
    return sorted(candidates, key=lambda c: (c.verdict != "relevant", *offer_rank(c.market, c.fit, c.price, c.checked),
                                             order[id(c)]))


def _outcome(candidates: list[Candidate]) -> str:
    if any(c.verdict == "relevant" for c in candidates):
        return "relevant_offers_found"
    if any(c.verdict == "partial" for c in candidates):
        return "partial_matches_only"
    return "no_relevant_offers"


def seller_market(c: Candidate) -> None:
    """Whether a customer in the profile country can buy it, as the semantic check read the page (seller location,
    shipping destinations, marketplace and listing information). Not judged: unknown. A page stating the seller does
    not sell or ship there is left out."""
    if c.page_market == "not_available_to_country":
        _reject(c, "not_available_to_country")
    c.market = _MARKET_OF.get(c.page_market, "unknown")


def _candidate(title, url, snippet) -> Candidate | None:
    if not isinstance(url, str) or not url.startswith(("https://", "http://")):
        return None
    try:
        site = (urlparse(url).hostname or "").removeprefix("www.")
    except ValueError:  # "https://[bad/": no address, and no reason to lose the other pages
        return None
    if not site:
        return None
    return Candidate(title=_spaced(title or site)[:140], url=url, site=site, snippet=_spaced(snippet)[:600])


def _spaced(text: object) -> str:
    """One space between words; a no-break space inside a figure stays: it says that the figure is one ("1 250 Kč")."""
    return " ".join(re.split(r"(?:(?!(?<=\d)[\u00a0\u202f](?=\d{3}))\s)+", str(text or ""))).strip()


def _reject(candidate: Candidate, reason: str) -> None:
    candidate.verdict, candidate.reason = "rejected", reason


def _not_a_shop(site: str) -> bool:
    return (any(site == bad or site.endswith("." + bad) for bad in NOT_SHOPS) or "pinterest." in site
            or bool(_REFERENCE_HOST.search(site)))


def _check(c: Candidate, facts: ShopFacts) -> None:
    """The deterministic layer: obvious conflicts, and the positive evidence a relevant offer needs. Each function
    below judges one thing, notes what fits in `c.matches`, and names a conflict or a doubt by its reason code."""
    if reason := _unusable_page(c) or _other_kind(c, facts):
        return _reject(c, reason)
    value = facts.value.split()[0] if facts.value else ""
    if _value_conflicts(c, facts):
        return _reject(c, "other_denomination")
    if _issuer_in(facts, f"{c.title} {c.snippet}"):
        c.matches.append("issuer")
    year_doubt, one_year = _year_evidence(c, facts)
    if year_doubt == "other_year":
        return _reject(c, year_doubt)
    number_doubt = _reference_evidence(c, facts)
    if number_doubt == "other_catalogue_number":
        return _reject(c, number_doubt)
    if value and "value" not in c.matches:
        return _reject(c, "no_matching_face_value")
    if not value and "issuer" not in c.matches:  # no face value of ours: the issuer must be on the page
        return _reject(c, "no_matching_issuer")
    return _grade(c, year_doubt or number_doubt, exact=bool(value) and one_year, known_value=bool(value))


def _unusable_page(c: Candidate) -> str:
    """Why this page cannot be a genuine listing for sale, whatever the item ("" when it can)."""
    parsed = urlparse(c.url)
    if not c.url.startswith("https://"):
        return "not_https"
    if _not_a_shop(c.site):
        return "reference_site"
    if _LIST_PATH.search(parsed.path) or any(p in parse_qs(parsed.query) for p in _LIST_PARAMS):
        return "search_or_category_page"
    if _ARTICLE_PATH.search(parsed.path):
        return "informational_page"
    if REPLICA.search(c.title) or REPLICA.search(c.snippet[:200]):
        return "replica_or_souvenir"
    if COMPLETED.search(f"{c.title} {c.snippet}"):
        return "completed_listing"
    return ""


def _other_kind(c: Candidate, facts: ShopFacts) -> str:
    """A title that names only the other kind of item: a coin for our banknote, a banknote for our coin."""
    ours, other = (_NOTE_WORDS, _COIN_WORDS) if facts.kind == "banknote" else (_COIN_WORDS, _NOTE_WORDS)
    named = facts.kind in ("banknote", "coin") and other.search(c.title) and not ours.search(c.title)
    return "wrong_item_type" if named else ""


def _value_conflicts(c: Candidate, facts: ShopFacts) -> bool:
    """Face value: numbers next to a currency word in the title ("50 Hrywnja", "UAH 10", "Z$100 Trillion"), compared as
    numbers: "100.000 Mark" is our 100000 Mark, "100 Dollars" is not our 100 Trillion. Without a face value of ours, a
    stated one is no conflict."""
    ours = facts.amounts()
    if not ours:
        return False
    values = _face_values(c.title, facts.currency_pattern())
    if values and not values & ours:
        return True
    if values or (any(ours & _readings(m, c.title) for m in _LONE_FIGURE.finditer(c.title))
                  and _issuer_in(facts, c.title, currency=True)):  # the number beside our money words
        c.matches.append("value")
    return False


def _year_evidence(c: Candidate, facts: ShopFacts) -> tuple[str, bool]:
    """(the conflict or doubt, whether the matched year is the one year of ours or of the entry, else it is only
    compatible). The title's years against ours, then the type's (another date of the same type: a partial match);
    without ours, against the catalog entry's (local only). Years elsewhere on the page (a shipping date, a copyright
    line) are never issue years, except where the title has none and they fall in our own range."""
    ours, of_type = facts.year_range(), facts.year_range(of_type=True)
    entry = facts.entry_range()  # this catalog entry's own years: another entry of our identification differs

    def within(years: list[int], span: tuple[int, int] | None) -> list[int]:
        return [y for y in years if span and span[0] <= y <= span[1]]

    in_title = [int(y) for y in _YEAR.findall(c.title)]
    if in_title and not ours:
        if not entry:
            return "", False
        if not within(in_title, entry):  # never this entry's offer (another entry may be)
            return "year_of_another_catalog_entry", False
        c.matches.append("year")
        return "", entry[0] == entry[1]
    fitting = within(in_title or [int(y) for y in _YEAR.findall(c.snippet)], ours)
    if ours is None or not fitting:
        if not in_title:
            return "", False
        return ("other_date_of_this_type" if within(in_title, of_type) else "other_year"), False
    c.matches.append("year")
    one_year = ours[0] == ours[1] or bool(in_title and entry and entry[0] == entry[1])
    return ("year_of_another_catalog_entry" if entry and not within(fitting, entry) else ""), one_year


def _reference_evidence(c: Candidate, facts: ShopFacts) -> str:
    """The conflict or doubt in the catalogue number (see ref_match): exact is strong evidence; the bare number of the
    type ("119" for 119A) is weaker; another number, or another variety without our year, is a conflict when the title
    says so."""
    ours, pattern = facts.reference(), _REF.get(facts.kind)
    if not ours or not pattern:
        return ""

    def compared(text: str) -> list[str]:
        return [ref_match(ours, (m.group(1), m.group(2).lower())) for m in pattern.finditer(text)]

    in_title, doubt = compared(c.title), ""
    if in_title and "exact" not in in_title and "number" not in in_title:
        if "other_variety" not in in_title or "year" not in c.matches:
            return "other_catalogue_number"
        doubt = "catalogue_variety_differs"
    found = compared(f"{c.title} {c.snippet}")
    if "exact" in found:
        c.matches.append("catalogue_reference")
    elif "number" in found:
        c.matches.append("catalogue_number_only")
    return doubt


def _grade(c: Candidate, doubt: str, exact: bool, known_value: bool) -> None:
    """The verdict on a page without a conflict. exact: its year is the one year of our item. A year inside a range
    of several years is compatible, not the exact variant (2013 in 2006-2015). Without a face value of ours (""
    unknown; "0" is a known one) never exact, not even with our catalogue number."""
    if doubt:
        c.verdict, c.reason = "partial", doubt
    elif "year" in c.matches or "catalogue_reference" in c.matches:
        exact = exact or (known_value and "catalogue_reference" in c.matches)
        c.verdict, c.fit = "relevant", "exact_issue" if exact else "same_type"
    elif "catalogue_number_only" in c.matches:
        c.verdict, c.reason = "partial", "reference_less_specific"
    else:  # a missing fact is not a conflict: the semantic check may find it the same type (_apply_judgement)
        c.verdict, c.reason = "partial", "issue_not_stated"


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


_LONE_FIGURE = re.compile(rf"(?<![\d.,/'’])(?P<number>{_FIGURE})(?![.,/]?\d)")


def _readings(match: re.Match, title: str, beside_end: bool | None = None) -> set[float]:
    """The values a figure in a title can mean, with the number words after it. With plain spaces it may be two numbers
    ("Pick 45 100 Mark"): then also the part beside the currency word, which is at the figure's end (True), at its start
    (False) or not known (None). A "000" never begins a number, so "100 000 Mark" is no "100" and no "0"."""
    groups, rest = match.group("number").split(" "), title[match.end("number"):]
    texts = [" ".join(groups)]
    for i in range(1, len(groups)):
        if groups[i] != "000":
            texts += [" ".join(groups[i:])] if beside_end is not False else []
            texts += [" ".join(groups[:i])] if not beside_end else []
    return {value for text in texts for value in denomination.amounts(text, rest)}


def _face_values(title: str, currency: str) -> set[float]:
    """The values next to a currency word in a title (years are not face values)."""
    if not currency:
        return set()
    found: set[float] = set()
    before = rf"(?<![\d.,/'’])(?P<number>{_FIGURE})\s*(?P<words>(?:[^\W\d_]+\s+){{0,2}}?){currency}"
    after = rf"{currency}[^\W\d]*\s?(?P<number>{_FIGURE})(?![.,/]?\d)"
    for pattern, beside_end in ((before, True), (after, False)):
        for match in re.finditer(pattern, title, re.I):
            words = (match.groupdict().get("words") or "").split()
            if len(words) == 2 and not denomination.number_words(words[0]):  # "45 Weimar Republic Mark": not its value
                continue
            if _YEAR.fullmatch(match.group("number")) and not denomination.number_words(title[match.end("number"):]):
                continue
            found |= _readings(match, title, beside_end)
    return found


def _issuer_in(facts: ShopFacts, text: str, currency: bool = False) -> bool:
    """Evidence of our issuer on a page: its name, or the distinctive names of our identification (two of them,
    or the only one). A currency alone never identifies the issuer (25 Rubles of Russia are not Svalbard's);
    currency=True: our money words count too (only beside our face value). Alternative place names are left to
    the semantic check."""
    folded = text.casefold()
    words = (facts.issuer, facts.currency, facts.unit) if currency else (facts.issuer,)
    if any(w.casefold()[:5] in folded for w in words if w):
        return True
    names = facts.name_words()
    named = sum(bool(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text, re.I)) for n in names)
    return bool(names) and named >= min(2, len(names))


def _judge_facts(facts: ShopFacts, country: Country) -> dict:
    """What the semantic check is told: our own identification (no catalog data) and the shopping country."""
    return {"kind": facts.kind, "issuer": facts.issuer, "face_value": facts.denomination,
            "currency": facts.currency, "years": facts.years, "design": "; ".join(facts.features()),
            "shopping_country": country.name}


def _apply_judgement(c: Candidate, verdict: dict | None, unavailable: bool = False) -> None:
    if not isinstance(verdict, dict):
        if c.verdict == "relevant" and unavailable:  # the check could not run: our title evidence stays useful,
            c.fit, c.checked = "same_type", False  # but nothing confirms a listing for sale, its design or seller
        elif c.verdict == "relevant":  # the check ran and left this page out: not shown
            c.verdict, c.reason = "partial", "not_checked"
        return None
    page, same, status = verdict.get("page"), verdict.get("same_item"), verdict.get("status")
    if verdict.get("market") in ("seller_in_country", "ships_to_country", "not_available_to_country"):
        c.page_market = verdict["market"]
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
    if same in ("exact", "yes", "same_type"):
        # Our checks found the face value and issuer and no conflict, the check found it the same item or type: shown.
        # Exact only where our own checks confirmed the year or catalogue number; else the variant is unconfirmed.
        if c.verdict == "partial" and c.reason == "issue_not_stated":
            c.verdict, c.reason, c.fit = "relevant", "", "same_type"
        elif same == "same_type" and c.verdict == "relevant" and "catalogue_reference" not in c.matches:
            c.fit = "same_type"  # the page does not confirm the variant: never promoted by a compatible year
    elif c.verdict == "relevant":  # another issue, or unclear: not shown as an offer of this item
        c.verdict, c.reason = "partial", "other_issue" if same in ("other_issue", "partial") else "unclear_issue"
    return None
