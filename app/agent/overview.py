"""A currency in general ("what banknotes did the karbovanets have?"): all its banknotes or coins in one list.

One Numista request: the country's items of the currency's years (`Catalog.browse`, one page of up to 50). Program
logic then keeps the items of that currency (its name in the item's title, in any of the forms our LLM gave) and sorts
them by face value. Our LLM only names the currency, its country and years (`Brain.overview`); it never sees the
catalog data.
"""

from __future__ import annotations

import math
import re

from app.agent import countries
from app.domain.denomination import fold, item_value, names_meet, same_unit, stated_value, unit_of, unit_of_record
from app.domain.ranking import shows
from app.agent.catalog import years_overlap
from app.agent.schemas import ItemDetails
from app.knowledge.themes import stems

THIS_AND_LATER = 9999  # the last year of a currency still in use
PAGE_SIZE = 50  # Numista's largest page: one request


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[^\W\d_]+", fold(text)) if len(w) >= 3}


def of_currency(items: list[ItemDetails], names: list[str]) -> list[ItemDetails]:
    """The items whose title names the currency, in any spelling or grammatical form (denomination.same_name: our
    LLM's catalog words and the customer's name, compared without diacritics). None if no name fits (the caller
    keeps the country's page only when the customer named no currency: graph.browse_currency)."""
    wanted = {w for name in names for w in _words(name)}
    if not wanted:
        return []
    return [item for item in items if names_meet(wanted, _words(f"{item.title} {item.currency}"))]


def of_value(items: list[ItemDetails], denomination: str) -> list[ItemDetails]:
    """The items of the face value the customer named: the same amount, and not a unit that differs (50 kopeks are
    not 50 rubles; an unknown unit is no contradiction)."""
    value, unit = stated_value(denomination), unit_of(denomination)
    return [item for item in items if item_value(item.denomination, item.title) == value
            and same_unit(unit, unit_of_record(item.denomination, item.title), record=True) is not False]


def _shown(item: ItemDetails) -> str:
    return f"{item.title} {item.obverse or ''} {item.reverse or ''}"


def naming_places(items: list[ItemDetails], codes: list[str]) -> list[ItemDetails]:
    """The items of these countries, where the country is not what was searched for (zero euro souvenir notes of
    Germany): by their issuer, or by a title or design that names it (any of its names in our country list)."""
    def letters(text: str) -> set[str]:
        return set(re.findall(r"[^\W\d_]+", fold(text)))

    names = [letters(alias) for code in codes if (entry := countries.country(code))
             for alias in [entry.name, *entry.aliases]]
    return [item for item in items if countries.identify_issuer(item.country) in codes or any(name and name <= letters(_shown(item)) for name in names)]


def preferred_first(items: list[ItemDetails], preferred: list[list[frozenset[str]]]) -> tuple[list, list]:
    """(items showing a preferred theme, most preferences first; the others), each in their earlier order. A
    preference only orders the list: nothing is left out for it."""
    if not preferred:
        return [], list(items)
    count = {item.id: sum(shows(t, stems(_shown(item))) for t in preferred) for item in items}
    liked = sorted((i for i in items if count[i.id]), key=lambda i: -count[i.id])
    return liked, [i for i in items if not count[i.id]]


def by_face_value(items: list[ItemDetails]) -> list[ItemDetails]:
    """Lowest value first; items without a readable value last; then by years."""
    def key(item: ItemDetails) -> tuple[float, str]:
        value = item_value(item.denomination, item.title)
        return (value if value is not None else math.inf, item.years)
    return sorted(items, key=key)


def by_currency(items: list[ItemDetails], currencies: list) -> list[list[ItemDetails]]:
    """The items of each of several currencies of one place (CurrencyOverview.currencies), by face value. An item goes to
    the currency its title names; of two with a similar name ("Mark", "Deutsche Mark") to the one of its years."""
    groups: list[list[ItemDetails]] = [[] for _ in currencies]
    named = [{i.id for i in of_currency(items, c.names())} for c in currencies]
    for item in items:
        fitting = [n for n, ids in enumerate(named) if item.id in ids]
        if fitting:
            in_time = [n for n in fitting if years_overlap(
                item.years, currencies[n].year_from, currencies[n].year_to or THIS_AND_LATER)]
            groups[(in_time or fitting)[0]].append(item)
    return [by_face_value(group) for group in groups]


def representatives_of_each(groups: list[list[ItemDetails]], count: int) -> list[ItemDetails]:
    """count examples shared out over the currencies, in their order: one of each that has any, then one more of each in
    turn while there is room."""
    share = [0] * len(groups)
    while sum(share) < count and any(share[n] < len(group) for n, group in enumerate(groups)):
        for n, group in enumerate(groups):
            if share[n] < len(group) and sum(share) < count:
                share[n] += 1
    return [item for group, n in zip(groups, share, strict=True) for item in representatives(group, n)]


def representatives(items: list[ItemDetails], count: int) -> list[ItemDetails]:
    """count examples spread over a list ordered by face value (lowest, highest and between), in that order."""
    if count <= 0:
        return []
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[0]]
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


def years_text(year_from: int | None, year_to: int | None) -> str:
    if year_from and year_to and year_from != year_to:
        return f"{year_from}–{year_to}"
    if year_from and not year_to:
        return f"since {year_from}"
    return str(year_from or year_to or "all years")
