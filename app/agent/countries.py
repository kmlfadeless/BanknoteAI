"""Countries and regions, found in the customer's words by local logic (no LLM, no catalog request).

Covers existing countries, countries that no longer exist (Soviet Union, Yugoslavia, ...), states that are not or only
partly recognised but issue money that is really used (Transnistria, Somaliland, ...) and fantasy / souvenir issuers
(not legal tender), and places with issues of their own that are no country (Spitsbergen, status "territory": what is
used there may as well be called an issue of a country it lists as related). Every entry has keyword variants: names, short names, adjectives, abbreviations and the names
written on the money ("USSR", "soviet", "CCCP", "СССР" all mean the Soviet Union).

Related countries: people often name a predecessor or successor ("a Russian note" may be Soviet or from the Russian
Empire). An existing country lists its predecessors, an old one its successors; they are searched too, but only
when their years fit the customer's years.

The data (285 entries) lives in app/knowledge/data/countries.json, validated by app/knowledge/validate.py.
`find_places(text)` resolves the place words the analyzer read (or, as a safeguard, the message itself) to our codes;
a place it does not know is kept in the customer's words (`SearchCriteria.place_text`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from functools import lru_cache
from typing import Literal

Status = Literal["current", "historical", "unrecognized", "fantasy", "territory"]
ZERO_EURO = "zero_euro"  # our code of the zero euro souvenir notes: one catalog issuer for the notes of all countries


@dataclass(frozen=True)
class Country:
    code: str
    name: str
    status: Status
    regions: tuple[str, ...]
    year_from: int | None
    year_to: int | None  # None: still exists
    aliases: tuple[str, ...]
    related: tuple[str, ...]  # predecessors (existing country) or successors (old country, only with years)
    # When it existed, if not in one piece: the Baltic states 1918-1940 and again from 1990/91.
    periods: tuple[tuple[int | None, int | None], ...] = ()

    def active_in(self, year_from: int | None, year_to: int | None) -> bool:
        """Did the country exist in (part of) the customer's period? No period: yes."""
        if year_from is None and year_to is None:
            return True
        low, high = year_from or year_to, year_to or year_from
        return any((start is None or high >= start) and (end is None or low <= end)
                   for start, end in self.periods or ((self.year_from, self.year_to),))


@dataclass
class PlaceMatch:
    """What the customer's words say about where the item comes from."""

    countries: list[str] = field(default_factory=list)  # named by the customer (codes), in the order mentioned
    regions: list[str] = field(default_factory=list)  # "from Europe", "Balkan": region keys
    related: list[str] = field(default_factory=list)  # predecessors / successors of the named countries

    def __bool__(self) -> bool:
        return bool(self.countries or self.regions)


# --- Data: app/knowledge/data/countries.json (validated by app/knowledge/validate.py) -------------------------
_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "data" / "countries.json"


@lru_cache(maxsize=1)
def _data() -> dict:
    return json.loads(_PATH.read_text(encoding="utf-8"))


# key: (name, keyword variants)
REGIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    key: (region["name"], tuple(region["aliases"])) for key, region in _data()["regions"].items()}


@lru_cache(maxsize=1)
def countries() -> dict[str, Country]:
    result = {}
    for entry in _data()["countries"]:
        periods = tuple((low, high) for low, high in entry["periods"])
        result[entry["code"]] = Country(
            code=entry["code"], name=entry["name"], status=entry["status"],
            regions=tuple(entry["regions"]), periods=periods if len(periods) > 1 else (),
            year_from=periods[0][0] if periods else None, year_to=periods[-1][1] if periods else None,
            aliases=tuple(entry["aliases"]), related=tuple(entry["related"]),
        )
    return result


def country(code: str) -> Country | None:
    return countries().get(code)


# Issuers whose money names its value in German, where a Billion is a million millions (app/domain/denomination.py).
_GERMAN = {"de", "at", "li", "weimar_republic", "german_empire", "third_reich", "allied_occupation_germany",
           "east_germany", "west_germany", "free_city_of_danzig", "austrian_empire"}


def long_scale(issuer: str) -> bool | None:
    """True: a record of this issuer is titled in German; None: not known."""
    return True if identify_issuer(issuer) in _GERMAN else None


def name_of(code: str) -> str:
    entry = country(code)
    return entry.name if entry else REGIONS.get(code, (code,))[0]


@lru_cache(maxsize=1)
def _keywords() -> list[tuple[str, str, str]]:
    """(keyword, kind, code), longest first, so "russian empire" wins over "russian"."""
    pairs = [(_normalize(a).strip(), "country", c.code) for c in countries().values() for a in c.aliases]
    pairs += [(_normalize(a).strip(), "region", key) for key, (_, aliases) in REGIONS.items() for a in aliases]
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


def _normalize(text: str) -> str:
    """Lower case, one space between words, dots kept only inside words ("u.s.s.r", not "ussr.")."""
    text = text.lower().replace("’", "'").replace("ё", "е")
    text = re.sub(r"[^\w'.\-]+", " ", text)
    text = re.sub(r"\.(?=\s|$)|(?<=\s)[-']|[-'](?=\s)", " ", " " + text + " ")
    return " " + " ".join(text.split()) + " "


# Keywords that are also common words or short abbreviations: they count only when written as a name ("Chad",
# "Turkey", "US"), not in "a turkey on it" or "us".
_AMBIGUOUS = {"us", "chad", "jordan", "georgia", "turkey", "china", "guinea", "jersey", "niger", "png", "csa", "ecc",
              "eu", "uk", "pmr", "dnr", "lnr", "dpr", "lpr", "rf", "ksa", "rsa", "unr", "sadr", "aof", "aef", "brd",
              "frg", "gdr", "ddr", "drc", "uae", "ecb", "bih", "dprk", "trnc", "kktc", "pdry", "ndh", "zsfsr"}


def find_places(text: str, year_from: int | None = None, year_to: int | None = None) -> PlaceMatch:
    """Countries and regions in the customer's words. "Soviet or Russian" gives both; related countries (predecessors
    and successors) are added when they existed in the customer's period."""
    normalized = _normalize(text)
    match = PlaceMatch()
    for keyword, kind, code in _keywords():
        needle = f" {keyword} "
        if needle not in normalized:
            continue
        if keyword in _AMBIGUOUS and not re.search(
                rf"(?<!\w)(?:{re.escape(keyword.capitalize())}|{re.escape(keyword.upper())})(?!\w)", text):
            continue
        normalized = normalized.replace(needle, " " * len(needle))  # consumed: "russian empire" is not also "russian"
        target = match.countries if kind == "country" else match.regions
        if code not in target:
            target.append(code)
    # Order by position in the text: the first mentioned country first.
    plain = _normalize(text)
    match.countries.sort(key=lambda c: min((plain.find(f" {k} ") for k, kind, code in _keywords()
                                            if code == c and kind == "country" and f" {k} " in plain), default=0))
    match.related = related_for(match.countries, year_from, year_to)
    # The named countries themselves are kept even if the years do not fit: the customer may be wrong about either.
    return match


def related_for(codes: list[str], year_from: int | None = None, year_to: int | None = None) -> list[str]:
    """Predecessors / successors of the named countries that existed in the period. An old country's successors
    only with a period: "a Soviet note" does not search its 15 successors."""
    related: list[str] = []
    for code in codes:
        entry = country(code)
        if entry is None or (entry.status == "historical" and year_from is None and year_to is None):
            continue
        for other in entry.related:
            candidate = country(other)
            if candidate and other not in codes and other not in related and candidate.active_in(year_from, year_to):
                related.append(other)
    return related


def may_be_one_place(ours: Iterable[str], theirs: Iterable[str]) -> bool:
    """Can two readings of where an item is from both be right? The same country, or a territory and a country whose money
    was used there: a coal company's token of Spitsbergen may as well be called Russian. Two countries disagree."""
    ours, theirs = set(ours), set(theirs)

    def used_in(places: set[str], others: set[str]) -> bool:
        entries = [entry for code in places if (entry := country(code)) and entry.status == "territory"]
        return any(others & set(entry.related) for entry in entries)
    return bool(ours & theirs) or used_in(ours, theirs) or used_in(theirs, ours)


def one_place_by_two_names(ours: Iterable[str], theirs: Iterable[str]) -> bool:
    """A country and its predecessor or successor: "a Russian note" may be Soviet."""
    def names(places: set[str], others: set[str]) -> bool:
        return any(others & set(entry.related) for code in places if (entry := country(code)))
    ours, theirs = set(ours), set(theirs)
    return names(ours, theirs) or names(theirs, ours)


def more_exact(theirs: Iterable[str], ours: Iterable[str]) -> bool:
    """Do `theirs` name a former state or a territory where `ours` name only a country of today?"""
    entries = [e for code in theirs if (e := country(code))]
    return bool(entries) and all(e.status in ("historical", "territory") for e in entries) \
        and all((e := country(code)) is not None and e.status == "current" for code in ours)


def in_regions(code: str, regions: list[str]) -> bool:
    entry = country(code)
    return bool(entry and set(entry.regions) & set(regions))


def _without_years(name: str) -> str:
    """"Russian Empire (1547-1917)" -> "Russian Empire"; "Ukraine (civil war)" stays as it is."""
    return re.sub(r"\([^)]*\d[^)]*\)", " ", name)


def years_in_name(name: str) -> tuple[int, int | None] | None:
    """"Germany (1871-1948)" -> (1871, 1948); "(1991-date)" -> (1991, None); no years -> None."""
    match = re.search(r"\((\d{3,4})\s*-\s*(\d{3,4}|date|today)?\)", name)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2)) if (match.group(2) or "").isdigit() else None


@lru_cache(maxsize=1)
def _exact_names() -> dict[str, str]:
    """Normalized name or keyword -> country code, for exact matches of catalog issuer names."""
    names: dict[str, str] = {}
    for entry in countries().values():
        for name in (entry.name, *entry.aliases):
            names.setdefault(_normalize(_without_years(name)).strip(), entry.code)
    return names


def match_issuer(name: str) -> tuple[str | None, bool]:
    """A catalog's issuer name -> (country code, exact). Exact: the whole name (without years in brackets) is one
    of our names or keywords, e.g. "Soviet Union", "Russian Empire (1547-1917)". Otherwise the most specific country
    mentioned in it, e.g. "Georgia within the Russian Empire" -> not exact; "Chinese Soviet Republic" is no exact
    match for the Soviet Union, so it is only used when nothing matches exactly."""
    plain = _without_years(name)
    exact = _exact_names().get(_normalize(plain).strip())
    if exact:
        return exact, True
    found = find_places(plain.replace(">", " ").replace(",", " "))
    return (found.countries[-1] if found.countries else None), False


def is_main_name(code: str, name: str) -> bool:
    """Is the catalog's name our main name of the country (not one of its keywords)?"""
    entry = country(code)
    return bool(entry) and _normalize(_without_years(name)).strip() == _normalize(entry.name).strip()


def identify_issuer(name: str) -> str | None:
    """The country code for a catalog's issuer name, e.g. "Soviet Union" or "Russia > Russian Empire"."""
    return match_issuer(name)[0]


FUZZY_MIN = 0.85


def fuzzy_country(text: str) -> str | None:
    """A misspelt country name ("Ukrane", "Zimbabwee"): the single-word keyword closest to a word of the text, if
    it is close (ratio >= FUZZY_MIN) and points to one country only. Exact keywords are `find_places`' job."""
    from difflib import SequenceMatcher

    words = set(re.findall(r"[^\W\d_]{5,}", (text or "").lower()))
    best: dict[str, float] = {}
    for keyword, kind, code in _keywords():
        if kind != "country" or " " in keyword or len(keyword) < 5:
            continue
        for word in words:
            if word[0] == keyword[0] and word != keyword:
                ratio = SequenceMatcher(None, word, keyword).ratio()
                if ratio >= FUZZY_MIN and ratio > best.get(code, 0):
                    best[code] = ratio
    if not best:
        return None
    ranked = sorted(best.items(), key=lambda kv: -kv[1])
    if len(ranked) > 1 and ranked[1][1] == ranked[0][1]:
        return None  # two countries equally close: not clear
    return ranked[0][0]
