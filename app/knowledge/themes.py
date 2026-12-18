"""Themes and motifs from our own reference data (app/knowledge/data/themes.json, motifs.json).

`expand` normalizes a theme word ("cows", "aeroplane", "squarrel") to our vocabulary and keeps the difference between
the SAME theme (equivalent terms: they count as a match) and RELATED themes (broader, narrower, associated: offered
as ideas, never counted as a match). "steam locomotive" is not every train; "cow" is not every farm scene.
`motifs` returns sourced reference notes of specific items showing a theme (incomplete by design).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache

from app.knowledge.validate import KnowledgeRecord, ThemeEntry, load_motifs, load_themes

FUZZY_MIN = 0.8


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def stems(text: str) -> set[str]:
    """The words of a text with their singular forms ("cows" -> cow, cows): for theme matching on both sides."""
    words = {w for w in re.findall(r"[^\W\d_]+", (text or "").lower()) if len(w) > 1}
    return words | {_singular(w) for w in words}


@dataclass
class Expansion:
    query: str
    theme_id: str | None  # None: not in our vocabulary (the word itself is used)
    name: str
    kind: str = ""
    same: list[str] = field(default_factory=list)  # count as the theme
    related: list[dict] = field(default_factory=list)  # {"term", "relation"}: never counted as a match
    distinct_from: list[str] = field(default_factory=list)
    matched_by: str = "none"  # exact | fuzzy | none

    def alternatives(self) -> list[frozenset[str]]:
        terms = self.same or [self.query]
        return [frozenset(_singular(w) for w in re.findall(r"[^\W\d_]+", t.lower())) for t in terms]

    def to_dict(self) -> dict:
        return {"query": self.query, "theme": self.theme_id, "name": self.name, "kind": self.kind,
                "same_theme": self.same, "related_not_same": self.related, "not_to_confuse_with": self.distinct_from,
                "matched_by": self.matched_by}


@lru_cache(maxsize=1)
def _themes() -> tuple[ThemeEntry, ...]:
    return tuple(load_themes().themes)


@lru_cache(maxsize=1)
def _motifs() -> tuple[KnowledgeRecord, ...]:
    return tuple(load_motifs().records)


def expand(term: str) -> Expansion:
    query = " ".join((term or "").lower().split())
    key = " ".join(_singular(w) for w in query.split())
    best: tuple[float, ThemeEntry | None] = (0.0, None)
    for theme in _themes():
        for candidate in theme.terms:
            norm = " ".join(_singular(w) for w in candidate.lower().split())
            if norm == key:
                return _expansion(query, theme, "exact")
            if len(key) >= 5 and key[0] == norm[0]:
                ratio = SequenceMatcher(None, key, norm).ratio()
                if ratio > best[0]:
                    best = (ratio, theme)
    if best[1] is not None and best[0] >= FUZZY_MIN:
        return _expansion(query, best[1], "fuzzy")  # "squarrel" -> squirrel
    return Expansion(query=query, theme_id=None, name=query)


def _expansion(query: str, theme: ThemeEntry, how: str) -> Expansion:
    return Expansion(query=query, theme_id=theme.id, name=theme.name, kind=theme.kind, same=list(theme.terms),
                     related=[r.model_dump() for r in theme.related], distinct_from=list(theme.distinct_from),
                     matched_by=how)


def motifs(theme_ids: list[str], places: list[str] | None = None, year_from: int | None = None,
           year_to: int | None = None, limit: int = 6) -> list[dict]:
    """Sourced reference notes of items showing ALL the themes; the customer's places and years first."""
    wanted = set(theme_ids)
    found = []
    for record in _motifs():
        if not wanted or not wanted <= set(record.themes):
            continue
        place_fit = not places or bool(set(places) & set(record.places))
        low, high = record.year_from, record.year_to
        years_fit = not (year_from or year_to) or not (low or high) or (
            (low or -10**4) <= (year_to or 10**4) and (high or 10**4) >= (year_from or -10**4))
        found.append((not place_fit, not years_fit, record))
    found.sort(key=lambda f: (f[0], f[1]))
    return [{"id": r.id, "title": r.title, "places": r.places, "years": [r.year_from, r.year_to],
             "denomination": r.denomination, "currency": r.currency, "themes": r.themes, "text": r.text,
             "sources": [s.model_dump() for s in r.sources], "fits_place": not p, "fits_years": not y}
            for p, y, r in found[:limit]]
