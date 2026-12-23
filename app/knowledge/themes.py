"""Themes and motifs from our own reference data (app/knowledge/data/themes.json, motifs.json).

`expand` normalizes a theme word ("cows", "aeroplane", "squarrel") to our vocabulary and keeps the difference between
the SAME theme (equivalent terms: they count as a match) and RELATED themes (broader, narrower, associated: offered
as ideas, never counted as a match). "steam locomotive" is not every train; "cow" is not every farm scene.
The one direction that does hold is from the special to the general: an eagle shows a bird and an animal
(`Expansion.kinds`, read from the vocabulary's own relations), a bird does not show an eagle.
`motifs` returns sourced reference notes of specific items showing a theme (incomplete by design).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from app.knowledge.validate import KnowledgeRecord, ThemeEntry, load_motifs, load_themes

TYPO_LETTERS = 6  # a shorter word is one letter away from too many others ("house" / "horse", "plant" / "plane")


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and (word[-3] in "sxz" or word[-4:-2] in ("ch", "sh")):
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
    kinds: list[str] = field(default_factory=list)  # terms of the themes that are a kind of this one ("animal": lion)

    def alternatives(self) -> list[frozenset[str]]:
        """The words that show the theme: its own terms, or those of any theme that is a kind of it."""
        return [_term_words(t) for t in [*(self.same or [self.query]), *self.kinds]]

    def to_dict(self) -> dict:
        return {"query": self.query, "theme": self.theme_id, "name": self.name, "kind": self.kind,
                "same_theme": self.same, "related_not_same": self.related, "not_to_confuse_with": self.distinct_from,
                "matched_by": self.matched_by}


def _term_words(term: str) -> frozenset[str]:
    return frozenset(_singular(w) for w in re.findall(r"[^\W\d_]+", term.lower()))


@lru_cache(maxsize=1)
def _wider() -> dict[str, set[frozenset[str]]]:
    """For every theme, what it is a kind of: the kind of the entry (lion: animal) and the declared relations, from
    either side (eagle: broader "bird"; bird: narrower "eagle")."""
    wider = {t.id: {_term_words(t.kind), *(_term_words(r.term) for r in t.related if r.relation == "broader")}
             for t in _themes()}
    for general in _themes():
        narrower = {_term_words(r.term) for r in general.related if r.relation == "narrower"}
        for theme in _themes():
            if narrower & set(map(_term_words, theme.terms)):
                wider[theme.id] |= set(map(_term_words, general.terms))
    return wider


@lru_cache(maxsize=256)
def _kinds_of(names: tuple[str, ...]) -> tuple[str, ...]:
    """The terms of every theme of our vocabulary that is a kind of one of these, directly or through another."""
    wanted, found = set(map(_term_words, names)), []
    while more := [t for t in _themes() if t not in found and _wider()[t.id] & wanted]:
        found += more
        wanted |= {_term_words(term) for theme in more for term in theme.terms}
    own = set(map(_term_words, names))
    return tuple(term for theme in found for term in theme.terms if _term_words(term) not in own)


@lru_cache(maxsize=1)
def _themes() -> tuple[ThemeEntry, ...]:
    return tuple(load_themes().themes)


@lru_cache(maxsize=1)
def _motifs() -> tuple[KnowledgeRecord, ...]:
    return tuple(load_motifs().records)


def _one_slip(a: str, b: str) -> bool:
    """One letter wrong, missing, doubled or added, or two neighbours swapped."""
    if len(a) == len(b):
        wrong = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        return len(wrong) == 1 or (len(wrong) == 2 and wrong[1] == wrong[0] + 1
                                   and a[wrong[0]] == b[wrong[1]] and a[wrong[1]] == b[wrong[0]])
    short, long = sorted((a, b), key=len)
    return len(long) == len(short) + 1 and any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _misspelt(word: str, term: str) -> bool:
    """Is the word a slip of the pen for this term, and not another word? "squarrel" -> squirrel, "elefant" -> elephant,
    "tigre" -> tiger. Never "house" -> horse or "bride" -> bridge: in a short word only two swapped letters count."""
    if word[0] != term[0]:
        return False
    if word.replace("ph", "f") == term.replace("ph", "f"):
        return True
    swapped = len(word) == len(term) and sorted(word) == sorted(term)
    if min(len(word), len(term)) <= TYPO_LETTERS:
        return swapped and len(word) >= 5 and _one_slip(word, term)
    return _one_slip(word, term) and (swapped or word[-1] == term[-1])  # "airline" is not a misspelt "airliner"


def expand(term: str) -> Expansion:
    query = " ".join((term or "").lower().split())
    key = " ".join(_singular(w) for w in query.split())
    words, close = key.split(), []
    for theme in _themes():
        for candidate in theme.terms:
            norm = " ".join(_singular(w) for w in candidate.lower().split())
            if norm == key:
                return _expansion(query, theme, "exact")
            ours = norm.split()
            if len(ours) == len(words) and all(w == t or _misspelt(w, t) for w, t in zip(words, ours, strict=True)):
                close.append(theme)
    if close and all(theme is close[0] for theme in close):  # close to two themes: not clear
        found = _expansion(query, close[0], "fuzzy")
        found.same.append(query)  # the customer's own word still counts
        return found
    return Expansion(query=query, theme_id=None, name=query, kinds=list(_kinds_of((query,))))


def _expansion(query: str, theme: ThemeEntry, how: str) -> Expansion:
    return Expansion(query=query, theme_id=theme.id, name=theme.name, kind=theme.kind, same=list(theme.terms),
                     related=[r.model_dump() for r in theme.related], distinct_from=list(theme.distinct_from),
                     matched_by=how, kinds=list(_kinds_of(tuple(theme.terms))))


def excludes(term: str, words: set[str]) -> bool:
    """Do the words show something our vocabulary says is NOT this theme (an electric train for "steam locomotive"),
    and not the theme itself?"""
    found = expand(term)
    return not any(a <= words for a in found.alternatives()) and any(
        _term_words(other) <= words for other in found.distinct_from)


def fits_years(low: int | None, high: int | None, year_from: int | None, year_to: int | None) -> bool:
    """Does a note's period (low-high, open ends allowed) overlap the customer's? No period on either side: yes."""
    if not (year_from or year_to) or not (low or high):
        return True
    return (low or -10**4) <= (year_to or 10**4) and (high or 10**4) >= (year_from or -10**4)


def motifs(theme_ids: list[str], places: list[str] | None = None, year_from: int | None = None,
           year_to: int | None = None, limit: int = 6, excluded_places: list[str] | None = None,
           excluded_themes: list[str] | None = None, alternatives: bool = False) -> list[dict]:
    """Sourced reference notes of items showing ALL the themes, never one of an excluded place or theme.
    By default only notes that fit the customer's places AND years (what a customer may be shown as an answer);
    alternatives=True adds the others after them, each labelled by fits_place / fits_years."""
    wanted = set(theme_ids)
    found = []
    for record in _motifs():
        if not wanted or not wanted <= set(record.themes):
            continue
        if set(record.places) & set(excluded_places or ()) or set(record.themes) & set(excluded_themes or ()):
            continue
        place_fit = not places or bool(set(places) & set(record.places))
        years_fit = fits_years(record.year_from, record.year_to, year_from, year_to)
        if alternatives or (place_fit and years_fit):
            found.append((not place_fit, not years_fit, record))
    found.sort(key=lambda f: (f[0], f[1]))
    return [{"id": r.id, "title": r.title, "places": r.places, "years": [r.year_from, r.year_to],
             "denomination": r.denomination, "currency": r.currency, "themes": r.themes, "text": r.text,
             "sources": [s.model_dump() for s in r.sources], "fits_place": not p, "fits_years": not y}
            for p, y, r in found[:limit]]
