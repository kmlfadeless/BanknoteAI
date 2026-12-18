"""A currency in general ("what banknotes did the karbovanets have?"): all its banknotes or coins in one list.

One Numista request: the country's items of the currency's years (`Catalog.browse`, one page of up to 50). Program
logic then keeps the items of that currency (its name in the item's title, in any of the forms our LLM gave) and sorts
them by face value. Our LLM only names the currency, its country and years (`Brain.overview`); it never sees the
catalog data.
"""

from __future__ import annotations

import math
import re

from app.domain.denomination import face_value
from app.agent.schemas import ItemDetails

PAGE_SIZE = 50  # Numista's largest page: one request
STEM_LENGTH = 6  # "Karbovanets", "Karbovantsi", "Karbovantsiv" share "karbov"


def _stems(names: list[str]) -> set[str]:
    return {w[:STEM_LENGTH] for name in names for w in re.findall(r"[^\W\d_]+", name.lower()) if len(w) >= 3}


def of_currency(items: list[ItemDetails], names: list[str]) -> list[ItemDetails]:
    """The items whose title names the currency. None if no name fits: never the whole page instead (that would
    show an unrelated collection); the caller reports "unresolved" and asks."""
    stems = _stems(names)
    if not stems:
        return []
    return [item for item in items
            if stems & {w[:STEM_LENGTH] for w in re.findall(r"[^\W\d_]+", f"{item.title} {item.currency}".lower())}]


def by_face_value(items: list[ItemDetails]) -> list[ItemDetails]:
    """Lowest value first; items without a readable value last; then by years."""
    def key(item: ItemDetails) -> tuple[float, str]:
        value = face_value(item.denomination) or face_value(item.title)
        return (value if value is not None else math.inf, item.years)
    return sorted(items, key=key)


def representatives(items: list[ItemDetails], count: int) -> list[ItemDetails]:
    """count examples spread over a list ordered by face value (lowest, highest and between), in that order."""
    if len(items) <= count:
        return list(items)
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


def years_text(year_from: int | None, year_to: int | None) -> str:
    if year_from and year_to and year_from != year_to:
        return f"{year_from}–{year_to}"
    if year_from and not year_to:
        return f"since {year_from}"
    return str(year_from or year_to or "all years")
