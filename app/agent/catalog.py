"""Where items are looked up: the `Catalog` interface, the local matching of a description against an item, and a
demo catalog for running without a Numista key (and for tests). The real catalog: app/agent/numista.py.

Which lookup runs is planned in app/agent/lookup.py (one request per turn): by catalogue number (`find_by_number`),
by country and years (`browse`), or by the customer's description (`search`, the last resort); the others are
kept for "one more search" (the customer's button, or the review step's one extra search).
Full details (`get`) are fetched only for a card the customer opens: every request counts against Numista's quota.

Catalog items are Numista data: they go to the chat's short-term memory (app/agent/memory.py), never into the
graph state. Matching and comparing them is local code only.
"""

from __future__ import annotations

import re
from typing import Protocol

from app.agent import countries
from app.integrations.numista_transport import CatalogUnavailable
from app.agent.periods import search_years
from app.agent.schemas import CatalogIds, ItemDetails, ItemKind, MatchInfo, SearchCriteria
from app.domain.denomination import item_value, stated_value


# The catalog cannot be reached or refused the request (quota, budget, key, network): one error type for the
# metered transport and the catalogs (`reason` says why; its message is ours, safe to show).
CatalogError = CatalogUnavailable


class Catalog(Protocol):
    """`trace` gets our query parameters and hit counts (no catalog data), for the developer log. Items from the
    lookups are summaries (title, country, years, the number searched); `get` gives the full details."""

    def find_by_number(self, kind: ItemKind, codes: list[str], country_name: str, number: str,
                       trace: list[dict]) -> list[ItemDetails]:
        """The item with this Pick (banknote) or KM (coin) number in this country: one request."""

    def browse(self, kind: ItemKind, codes: list[str], country_name: str, year_from: int | None,
               year_to: int | None, trace: list[dict], value: str | None = None,
               words: str = "") -> list[ItemDetails]:
        """The items of one country in a period: one request. Nothing without a known country (too broad).
        value ("10"): only the items of that face value. words: only those with these words in the title (zero euro
        notes: "Eiffel Tower"; the planner gives them for no other issuer)."""

    def search(self, kind: ItemKind, criteria: SearchCriteria, limit: int,
               trace: list[dict], words: str = "") -> list[ItemDetails]:
        """By the customer's description (the last resort): best matches first, with their local `match` score.
        words: title words an agent chose from our evidence (lookup.title_words), instead of value and currency."""

    def get(self, item_id: str) -> ItemDetails | None:
        """Full details, for a card."""

    def figures(self, item_id: str) -> str | None:
        """How many were printed (banknotes) or minted (coins) per year: one request, only when the customer asks
        for them on a card ("Printing figures")."""


def catalog_number(value: str | None) -> str | None:
    """"P-222a", "P#222", "Pick 222" -> "222a"; "KM# 129.1" -> "129.1"."""
    if not value:
        return None
    match = re.search(r"(\d+(?:\.\d+)?[a-z]?)", value.lower())
    return match.group(1) if match else None


def base_number(number: str) -> str:
    """"222a" -> "222": the variant letter dropped."""
    return re.sub(r"[a-z]$", "", number)


def numista_url(numista_id: str, kind: ItemKind) -> str | None:
    """The item's page on Numista, built from its N# (the only Numista data we may keep)."""
    number = numista_id.removeprefix("N#")
    if not number.isdigit() or set(number) == {"0"}:
        return None
    page = "note" if kind == "banknote" else "pieces"
    return f"https://en.numista.com/catalogue/{page}{int(number)}.html"


def record_url(item: ItemDetails) -> str | None:
    """The page of a catalog record. A zero euro note is exonumia there, not a "note": the short address, which every
    kind of record has, leads to it."""
    numista_id = item.catalog_ids.numista or item.id
    url = numista_url(numista_id, item.kind)
    return f"https://en.numista.com/{int(numista_id.removeprefix('N#'))}" if url and is_zero_euro(item) else url


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[^\W_]+", text.lower()) if len(w) > 2 or w.isdigit()}


def years_overlap(text: str, year_from: int | None, year_to: int | None) -> bool | None:
    """Does a catalog's "1999-2004" / "2001, 2005" overlap the period? None: no period or no years to compare."""
    if not (year_from or year_to):
        return None
    years = [int(y) for y in re.findall(r"\d{4}", text)]
    if not years:
        return None
    if len(years) >= 2 and "-" in text:  # a range: every year in it counts
        years = list(range(years[0], years[-1] + 1))
    low, high = year_from or year_to, year_to or year_from  # one year given: exactly that year
    return any(low <= y <= high for y in years)


def is_zero_euro(item: ItemDetails) -> bool:
    """A zero euro souvenir note: its face value says so. The catalog files it under the country it is about, as a
    souvenir (not among the banknotes in circulation), never under an issuer of its own."""
    return item.kind == "banknote" and item_value(item.denomination, item.title) == 0 \
        and "euro" in words(f"{item.denomination} {item.currency} {item.title}")


def issuer_codes(item: ItemDetails) -> set[str]:
    """Our codes a record counts under: its issuer, and "zero euro souvenir notes" for one of those."""
    code = countries.identify_issuer(item.country)
    return ({code} if code else set()) | ({countries.ZERO_EURO} if is_zero_euro(item) else set())


def place_score(item: ItemDetails, criteria: SearchCriteria) -> float:
    """Named country: 2; related country (predecessor / successor) or region: 1; words of an unresolved place: 1."""
    codes = issuer_codes(item)
    if codes & set(criteria.countries):
        return 2.0
    if codes & set(criteria.related_countries) or any(countries.in_regions(c, criteria.regions) for c in codes):
        return 1.0
    if criteria.place_text and words(criteria.place_text) & words(item.country):
        return 1.0
    return 0.0


def match_item(item: ItemDetails, criteria: SearchCriteria) -> MatchInfo:
    """Score how well an item fits the description. Every side description is checked against BOTH sides: a feature
    on the side the customer did not name still counts, and is flagged as a side mismatch."""
    score = place_score(item, criteria)
    general = words(f"{item.denomination} {item.currency} {item.title} {item.material or ''}")
    for value in (criteria.denomination, criteria.currency, criteria.material, *criteria.other):
        if value and words(str(value)) & general:
            score += 1
    if years_overlap(item.years, *search_years(criteria.year_from, criteria.year_to, None)):
        score += 1
    matched: set[str] = set()
    mismatch = False
    sides = {"obverse": words(item.obverse), "reverse": words(item.reverse)}
    for described in criteria.sides:
        # Features and inscriptions decide which side matches; colors only when nothing else was described
        # (colors are usually on both sides, so they would hide a wrongly named side).
        wanted = words(" ".join(described.features + described.inscriptions)) or words(" ".join(described.colors))
        hits = [name for name, side_words in sides.items() if wanted & side_words]
        if not hits:
            continue
        score += 1
        matched.update(hits)
        if described.claimed_side in sides and described.claimed_side not in hits:
            mismatch = True
    return MatchInfo(score=score, matched_sides=sorted(matched), side_mismatch=mismatch)


def best_matches(results: list[ItemDetails], limit: int) -> list[ItemDetails]:
    """Highest scores first, and only those within one point of the best."""
    results = sorted(results, key=lambda s: s.match.score, reverse=True)
    best = results[0].match.score if results else 0
    return [r for r in results if r.match.score >= best - 1][:limit]


def _summary(item: ItemDetails) -> ItemDetails:
    """What a lookup gives, like Numista's: no sides, no verified catalogue numbers, no figures."""
    return item.model_copy(update={"short_description": "", "obverse": "", "reverse": "", "mintage": None,
                                   "catalog_ids": CatalogIds(numista=item.catalog_ids.numista), "record": "summary"},
                           deep=True)


def _title_tokens(text: str) -> set[str]:
    return {w.casefold() for w in re.findall(r"[^\W_]+", text)}


class DemoCatalog:
    """Stand-in with made-up items ("Demo Republic"), to run the dialogue without a Numista key. Not real data, but
    handled exactly like Numista data (short-term memory, attribution)."""

    def __init__(self) -> None:
        self._items = {item.id: item for item in _DEMO_ITEMS}

    def find_by_number(self, kind: ItemKind, codes: list[str], country_name: str, number: str,
                       trace: list[dict]) -> list[ItemDetails]:
        wanted = catalog_number(number)  # exact, suffix kept: "222" is not "222a"
        found = [i for i in self._of(kind, codes, country_name, summary=False) if wanted and wanted == catalog_number(
            i.catalog_ids.pick if kind == "banknote" else i.catalog_ids.krause)]
        trace.append({"catalog": "demo", "number": number, "hits": len(found)})
        return [_summary(i).model_copy(update={"requested_number": wanted}) for i in found]

    def browse(self, kind: ItemKind, codes: list[str], country_name: str, year_from: int | None,
               year_to: int | None, trace: list[dict], value: str | None = None,
               words: str = "") -> list[ItemDetails]:
        if not (codes or country_name):
            return []
        wanted = _title_tokens(words)
        found = [i for i in self._of(kind, codes, country_name)
                 if years_overlap(i.years, year_from, year_to) in (True, None)
                 and (value is None or stated_value(i.denomination) == float(value))
                 and wanted <= _title_tokens(i.title)]
        trace.append({"catalog": "demo", "country": country_name, "years": [year_from, year_to], "hits": len(found),
                      **({"value": value} if value else {}), **({"words": words} if words else {})})
        return found

    def search(self, kind: ItemKind, criteria: SearchCriteria, limit: int = 10,
               trace: list[dict] | None = None, words: str = "") -> list[ItemDetails]:
        results = []
        wanted = _title_tokens(words)
        for item in self._items.values():
            if not wanted <= _title_tokens(item.title):
                continue  # like a title search: every word in the title
            if item.kind == kind and ((match := match_item(item, criteria)).score > 0 or wanted):
                results.append(item.model_copy(update={"match": match, "mintage": None}, deep=True))  # like Numista
        if trace is not None:
            trace.append({"catalog": "demo", "description search": True, "hits": len(results),
                          **({"words": words} if words else {})})
        return best_matches(results, limit)

    def _of(self, kind: ItemKind, codes: list[str], country_name: str, summary: bool = True) -> list[ItemDetails]:
        def in_country(item: ItemDetails) -> bool:
            if codes:
                ours = issuer_codes(item)
                return bool(ours & set(codes)) and (countries.ZERO_EURO not in codes or countries.ZERO_EURO in ours)
            return not country_name or bool(words(country_name) & words(item.country))

        # Summaries, like Numista's lookups: the details come from `get`, for a card.
        return [_summary(i) if summary else i for i in self._items.values() if i.kind == kind and in_country(i)]

    def get(self, item_id: str) -> ItemDetails | None:
        item = self._items.get(item_id)  # like Numista: the printing figures are asked separately
        return item.model_copy(update={"mintage": None}, deep=True) if item else None

    def figures(self, item_id: str) -> str | None:
        item = self._items.get(item_id)
        return item.mintage if item else None


_DEMO_ITEMS = [
    ItemDetails(
        id="demo-bn-10", kind="banknote", title="10 Demo Dollars (Demo Republic)", country="Demo Republic",
        years="2001, 2005", denomination="10", currency="Demo Dollar",
        catalog_ids=CatalogIds(numista="N#D1", pick="P-D1"),
        mintage="2001: 1 000 000 (demo value)", short_description="Demo banknote for testing the dialogue.",
        obverse="Portrait of the demo founder, green and blue", reverse="Demo river bridge, green",
        material="paper", dimensions="140 x 70 mm",
    ),
    ItemDetails(
        id="demo-bn-20", kind="banknote", title="20 Demo Dollars (Demo Republic)", country="Demo Republic",
        years="2003", denomination="20", currency="Demo Dollar",
        catalog_ids=CatalogIds(numista="N#D2", pick="P-D2"),
        mintage="2003: 500 000 (demo value)", short_description="Demo banknote for testing the dialogue.",
        obverse="Demo eagle, red", reverse="Portrait of the demo poet, red and orange",
        material="paper", dimensions="145 x 72 mm",
    ),
    ItemDetails(
        id="demo-bn-50", kind="banknote", title="50 Demo Dollars (Demo Republic)", country="Demo Republic",
        years="2010", denomination="50", currency="Demo Dollar",
        catalog_ids=CatalogIds(numista="N#D3", pick="P-D3"),
        mintage="2010: 250 000 (demo value)", short_description="Demo polymer banknote for testing the dialogue.",
        obverse="Demo castle, purple", reverse="Demo mountains and eagle, purple",
        material="polymer", dimensions="150 x 75 mm",
    ),
    ItemDetails(
        id="demo-coin-1", kind="coin", title="1 Demo Dollar coin (Demo Republic)", country="Demo Republic",
        years="1999-2004", denomination="1", currency="Demo Dollar",
        catalog_ids=CatalogIds(numista="N#D4", krause="KM-D1"),
        mintage="1999: 3 000 000 (demo value)", short_description="Demo coin for testing the dialogue.",
        obverse="Demo coat of arms", reverse="Value 1 and a demo eagle", material="bimetallic",
        dimensions="25 mm",
    ),
]
