"""From our LLM's candidates to catalog items, with as few Numista requests as possible (local code, no LLM).

0. Candidates whose years are far from the customer's period are left out (no request).
1. Every candidate with a Pick (banknote) or KM (coin) number: one exact lookup by country and number (the same
   country and number only once).
2. Candidates without a number, and candidates whose number found nothing that fits if they rank above everything
   found so far (the LLM's most likely one was not confirmed): one lookup per country and period for all of them
   together (1, 3 and 5 rubles 1961: one request), matched to the candidates locally.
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
    without_number: list[tuple[int, list[str]]] = []
    unconfirmed: list[tuple[int, list[str]]] = []
    asked: dict[tuple, list[ItemDetails]] = {}
    for index, candidate in enumerate(candidates[:MAX_CANDIDATES]):
        if not _fits_period(candidate, criteria):
            trace.append({"skipped": candidate.title, "reason": "outside the customer's period"})
            continue
        codes = resolve(candidate.country, candidate.year_from, candidate.year_to) or criteria.countries
        number = candidate.pick if kind == "banknote" else candidate.km
        if not catalog_number(number):
            without_number.append((index, codes))
            continue
        key = (tuple(codes), candidate.country.lower() if not codes else "", catalog_number(number))
        if key not in asked:
            asked[key] = catalog.find_by_number(kind, codes, candidate.country, number, trace)
        confirmed = [item for item in asked[key] if _confirms(comparator, candidate, item)]
        for item in confirmed:
            hits.setdefault(item.id, Hit(item, BY_NUMBER, index))
        if not confirmed:
            unconfirmed.append((index, codes))
    first_confirmed = min((h.identification for h in hits.values()), default=MAX_CANDIDATES)
    open_candidates = sorted(without_number + [(i, c) for i, c in unconfirmed if not hits or i < first_confirmed])

    # The rest: one request per country, for all its candidates together.
    groups: dict[tuple, list[tuple[int, list[str]]]] = {}
    for index, codes in open_candidates:
        key = tuple(codes[:1]) or (candidates[index].country.lower(),)
        groups.setdefault(key, []).append((index, codes))
    for members in groups.values():
        indexes = [index for index, _ in members]
        year_from, year_to = _years(criteria, [candidates[i] for i in indexes])
        first = candidates[indexes[0]]
        for item in catalog.browse(kind, members[0][1], first.country, year_from, year_to, trace):
            best = _best(comparator, [candidates[i] for i in indexes], item)
            if best is not None and item.id not in hits:
                hits[item.id] = Hit(item, BY_COUNTRY, indexes[best])

    if not hits:
        for item in catalog.search(kind, criteria, limit, trace):
            hits.setdefault(item.id, Hit(item, BY_DESCRIPTION, None))
    return list(hits.values())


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
