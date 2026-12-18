"""From our LLM's candidates to catalog items, with as few Numista requests as possible (local code, no LLM).

0. Candidates whose years are far from the customer's period are left out (no request).
1. ONE request per country for all its candidates together: the country's items of the candidates' years (a page of
   50), matched to the candidates locally (face value, years, country). Usually this is the only request.
2. A Pick (banknote) or KM (coin) number lookup, one request each, only for a candidate the page did not confirm
   with its years, and only if the page was full (the country has more items in those years) or the candidate is
   more likely than everything found so far. The same number is asked once.
3. Only if neither finds anything (or the LLM named nothing): a search by the customer's description.

Every item found for a candidate is confirmed by the local comparison (app/agent/compare.py): same face value,
country, years. A number that points to something else (the LLM was wrong) is dropped, not shown.
Numista has no way to fetch several items or several countries in one request, so this is the minimum.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from app.agent.catalog import Catalog, catalog_number
from app.agent.compare import Comparator
from app.agent.periods import CURRENT_SPAN, OLD_AGE, search_years
from app.agent.schemas import Identification, ItemDetails, ItemKind, SearchCriteria

MAX_CANDIDATES = 5
PERIOD_TOLERANCE = 5  # years: a candidate from 1967 still fits "the early 1960s"
BY_NUMBER, BY_COUNTRY, BY_DESCRIPTION = "catalogue number", "country and years", "description"
BROWSE_PAGE = 50  # Numista's page: a full page means the country has more items in those years

# (text, year_from, year_to) -> our country codes: the local country finder.
Resolve = Callable[[str, int | None, int | None], list[str]]


@dataclass
class Hit:
    item: ItemDetails  # Numista data: short-term memory only
    found_by: str
    identification: int | None  # index of the candidate it belongs to


def find_items(catalog: Catalog, comparator: Comparator, kind: ItemKind, candidates: list[Identification],
               criteria: SearchCriteria, resolve: Resolve, trace: list[dict], limit: int = 24) -> list[Hit]:
    hits: dict[str, Hit] = {}
    open_candidates: list[tuple[int, list[str]]] = []
    for index, candidate in enumerate(candidates[:MAX_CANDIDATES]):
        if not _fits_period(candidate, criteria):
            trace.append({"skipped": candidate.title, "reason": "outside the customer's period"})
            continue
        open_candidates.append((index, resolve(candidate.country, candidate.year_from, candidate.year_to)
                                or criteria.countries))

    # 1. One request per country, for all its candidates together; matched locally.
    groups: dict[tuple, list[tuple[int, list[str]]]] = {}
    for index, codes in open_candidates:
        groups.setdefault(_group(candidates[index], codes), []).append((index, codes))
    full_pages: set[tuple] = set()  # the country has more items in those years than one page shows
    sure: set[int] = set()  # candidates confirmed with their years (or Pick number), not only the face value
    for key, members in groups.items():
        indexes = [index for index, _ in members]
        year_from, year_to = _years(criteria, [candidates[i] for i in indexes])
        page = catalog.browse(kind, members[0][1], candidates[indexes[0]].country, year_from, year_to, trace)
        if len(page) >= BROWSE_PAGE:
            full_pages.add(key)
        for item in page:
            [comparison] = comparator.compare([candidates[i] for i in indexes], [item])
            if comparison.identification is None:
                continue
            index = indexes[comparison.identification]
            hits.setdefault(item.id, Hit(item, BY_COUNTRY, index))
            if {"years overlap", "same Pick number", "same KM number"} & set(comparison.reasons):
                sure.add(index)

    # 2. Pick / KM numbers: only for candidates the page did not confirm, if the page was cut off (full) or the
    #    candidate is more likely than everything found so far. The same number is asked once.
    first_found = min((h.identification for h in hits.values()), default=MAX_CANDIDATES)
    asked: dict[tuple, list[ItemDetails]] = {}
    for index, codes in open_candidates:
        candidate = candidates[index]
        number = candidate.pick if kind == "banknote" else candidate.km
        if index in sure or not catalog_number(number):
            continue
        if _group(candidate, codes) not in full_pages and index > first_found:
            continue
        key = (tuple(codes), candidate.country.lower() if not codes else "", catalog_number(number))
        if key not in asked:
            asked[key] = catalog.find_by_number(kind, codes, candidate.country, number, trace)
        for item in asked[key]:
            if _confirms(comparator, candidate, item):
                hits.setdefault(item.id, Hit(item, BY_NUMBER, index))

    # 3. Only if nothing was found (or the LLM named nothing): a search by the customer's description.
    if not hits:
        for item in catalog.search(kind, criteria, limit, trace):
            hits.setdefault(item.id, Hit(item, BY_DESCRIPTION, None))
    return list(hits.values())


def _group(candidate: Identification, codes: list[str]) -> tuple:
    return tuple(codes[:1]) or (candidate.country.lower(),)


def _fits_period(candidate: Identification, criteria: SearchCriteria, this_year: int | None = None) -> bool:
    """The customer's years (with some tolerance), or else the era: "Modern" leaves out series that stopped being
    issued long ago (a 1935 dollar, though still legal tender), "Old" those first issued in recent decades."""
    if not (candidate.year_from or candidate.year_to):
        return True
    this_year = this_year or date.today().year
    if not (criteria.year_from or criteria.year_to):
        if criteria.era == "current":  # no end year: still issued
            return candidate.year_to is None or candidate.year_to >= this_year - CURRENT_SPAN
        if criteria.era == "old":
            return (candidate.year_from or candidate.year_to) <= this_year - OLD_AGE + PERIOD_TOLERANCE
        return True
    low, high = search_years(criteria.year_from, criteria.year_to, None, this_year)  # one end only: open
    c_low, c_high = candidate.year_from or candidate.year_to, candidate.last_year(this_year)  # no end: still issued
    return c_low <= high + PERIOD_TOLERANCE and c_high >= low - PERIOD_TOLERANCE


def _confirms(comparator: Comparator, candidate: Identification, item: ItemDetails) -> bool:
    return _best(comparator, [candidate], item) is not None


def _best(comparator: Comparator, candidates: list[Identification], item: ItemDetails) -> int | None:
    """The candidate the item agrees with (above the threshold), if any."""
    [comparison] = comparator.compare(candidates, [item])
    return comparison.identification


def _years(criteria: SearchCriteria, candidates: list[Identification],
           this_year: int | None = None) -> tuple[int | None, int | None]:
    """The years to browse: the candidates' own span (with some tolerance) within the customer's period; the
    customer's period alone when the candidates have no years or fall outside it ("until 1996" and candidates of
    1994-1995: 1989-1996, not 1946-1996); the candidates' span when the customer gave no period."""
    this_year = this_year or date.today().year
    customer = search_years(criteria.year_from, criteria.year_to, criteria.era, this_year)
    starts = [c.year_from or c.year_to for c in candidates if c.year_from or c.year_to]
    ends = [c.last_year(this_year) or c.year_from for c in candidates if c.year_from or c.year_to]
    if not starts:
        return customer
    low, high = min(starts) - PERIOD_TOLERANCE, min(max(ends) + PERIOD_TOLERANCE, this_year)
    if customer[0] is None:
        return low, high
    low, high = max(low, customer[0]), min(high, customer[1])
    return (low, high) if low <= high else customer
