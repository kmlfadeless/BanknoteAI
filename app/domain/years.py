"""A period given as one or two years."""

from __future__ import annotations


def span(year_from: int | None, year_to: int | None) -> tuple[int, int] | None:
    """(first, last) of the years given; one alone is exactly that year. None: no year."""
    first, last = year_from or year_to, year_to or year_from
    return (first, last) if first and last else None
