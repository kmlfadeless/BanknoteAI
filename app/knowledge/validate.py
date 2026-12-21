"""Validation of the reference data in app/knowledge/data (run: `python -m app.knowledge.validate`).

countries.json: unique codes, known statuses and regions, sane periods, related codes that exist, and no keyword
claimed by two countries (a keyword must point to one place, e.g. "manchukuo" only to Manchukuo, not also to the
Republic of China). issuers.json: knowledge records with a source for every record, places that exist, sane years.
Fails loudly (ValueError with every problem) so a bad edit never reaches the app.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

DATA = Path(__file__).parent / "data"
STATUSES = ("current", "historical", "unrecognized", "fantasy")


class Region(BaseModel):
    name: str
    aliases: list[str]


class CountryEntry(BaseModel):
    code: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    status: Literal["current", "historical", "unrecognized", "fantasy"]
    regions: list[str]
    periods: list[tuple[int | None, int | None]]
    aliases: list[str] = Field(min_length=1)
    related: list[str] = Field(default_factory=list)

    @field_validator("aliases")
    @classmethod
    def _lower(cls, aliases: list[str]) -> list[str]:
        if any(a != a.strip().lower() or not a for a in aliases):
            raise ValueError("aliases must be lower case and trimmed")
        return aliases


class CountryData(BaseModel):
    version: int
    about: str = ""
    regions: dict[str, Region]
    countries: list[CountryEntry]


class Source(BaseModel):
    title: str
    url: str = Field(pattern=r"^https://")


class KnowledgeRecord(BaseModel):
    """One piece of our own reference knowledge (written for this app, with its sources)."""

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    kind: Literal["issuer", "currency", "series", "note", "disambiguation", "motif"]
    title: str
    places: list[str] = Field(default_factory=list)  # our country codes
    year_from: int | None = None
    year_to: int | None = None
    currency: str | None = None
    text: str = Field(min_length=40)
    aliases: list[str] = Field(default_factory=list)  # names in any language / script, as people write them
    languages: list[str] = Field(default_factory=list)  # languages of the aliases, e.g. ["uk", "ru", "de"]
    sources: list[Source] = Field(min_length=1)
    denomination: str | None = None  # motif records: the note or coin it is about
    themes: list[str] = Field(default_factory=list)  # motif records: theme ids (themes.json)


class ThemeRelation(BaseModel):
    term: str
    relation: Literal["broader", "narrower", "associated"]


class ThemeEntry(BaseModel):
    """A motif in our own vocabulary: equivalent terms count as the theme, related ones never do."""

    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    kind: Literal["animal", "vehicle", "person", "building", "monument", "landscape", "plant", "object",
                  "inscription", "material", "shape"]
    terms: list[str] = Field(min_length=1)
    related: list[ThemeRelation] = Field(default_factory=list)
    distinct_from: list[str] = Field(default_factory=list)


class ThemeData(BaseModel):
    version: int
    about: str = ""
    themes: list[ThemeEntry]


class KnowledgeData(BaseModel):
    version: int
    about: str = ""
    records: list[KnowledgeRecord]


def load_countries(path: Path = DATA / "countries.json") -> CountryData:
    return CountryData.model_validate(json.loads(path.read_text(encoding="utf-8")))


def load_knowledge(path: Path = DATA / "issuers.json") -> KnowledgeData:
    return KnowledgeData.model_validate(json.loads(path.read_text(encoding="utf-8")))


def load_themes(path: Path = DATA / "themes.json") -> ThemeData:
    return ThemeData.model_validate(json.loads(path.read_text(encoding="utf-8")))


def load_motifs(path: Path = DATA / "motifs.json") -> KnowledgeData:
    return KnowledgeData.model_validate(json.loads(path.read_text(encoding="utf-8")))


def problems_in_themes(themes: ThemeData, motifs: KnowledgeData, countries: CountryData) -> list[str]:
    problems, ids, owner = [], set(), {}
    for theme in themes.themes:
        if theme.id in ids:
            problems.append(f"duplicate theme {theme.id}")
        ids.add(theme.id)
        for term in theme.terms:
            key = term.lower()
            if key in owner and owner[key] != theme.id:
                problems.append(f"theme term {term!r} is claimed by {owner[key]} and {theme.id}")
            owner.setdefault(key, theme.id)
            if key in (t.lower() for t in theme.distinct_from):
                problems.append(f"{theme.id}: {term!r} is both a term and distinct")
    problems += problems_in_knowledge(motifs, countries)
    for record in motifs.records:
        if record.kind != "motif" or not record.themes:
            problems.append(f"{record.id}: a motif record needs kind 'motif' and themes")
        for theme in record.themes:
            if theme not in ids:
                problems.append(f"{record.id}: unknown theme {theme}")
    return problems


def problems_in_countries(data: CountryData) -> list[str]:
    problems = []
    codes = [c.code for c in data.countries]
    seen: set[str] = set()
    for code in codes:
        if code in seen:
            problems.append(f"duplicate code {code}")
        seen.add(code)
    owner: dict[str, str] = {}
    for entry in data.countries:
        for region in entry.regions:
            if region not in data.regions:
                problems.append(f"{entry.code}: unknown region {region}")
        for other in entry.related:
            if other not in seen:
                problems.append(f"{entry.code}: unknown related code {other}")
        for low, high in entry.periods:
            if low is not None and high is not None and low > high:
                problems.append(f"{entry.code}: period {low}-{high} ends before it starts")
        for alias in entry.aliases:
            if alias in owner and owner[alias] != entry.code:
                problems.append(f"keyword {alias!r} is claimed by {owner[alias]} and {entry.code}")
            owner.setdefault(alias, entry.code)
    return problems


def problems_in_knowledge(data: KnowledgeData, countries: CountryData) -> list[str]:
    codes = {c.code for c in countries.countries}
    problems, ids = [], set()
    for record in data.records:
        if record.id in ids:
            problems.append(f"duplicate record {record.id}")
        ids.add(record.id)
        for place in record.places:
            if place not in codes:
                problems.append(f"{record.id}: unknown place {place}")
        if record.year_from and record.year_to and record.year_from > record.year_to:
            problems.append(f"{record.id}: years end before they start")
    return problems


def validate() -> tuple[CountryData, KnowledgeData]:
    try:
        countries, knowledge = load_countries(), load_knowledge()
    except (ValidationError, json.JSONDecodeError) as error:
        raise ValueError(f"reference data does not load: {error}") from error
    problems = problems_in_countries(countries) + problems_in_knowledge(knowledge, countries)
    try:
        problems += problems_in_themes(load_themes(), load_motifs(), countries)
    except (ValidationError, json.JSONDecodeError) as error:
        raise ValueError(f"theme data does not load: {error}") from error
    if problems:
        raise ValueError("reference data problems:\n" + "\n".join(problems))
    return countries, knowledge


def main() -> int:
    try:
        countries, knowledge = validate()
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    aliases = sum(len(c.aliases) for c in countries.countries)
    print(f"ok: {len(countries.countries)} countries, {aliases} keywords, {len(countries.regions)} regions, "
          f"{len(knowledge.records)} knowledge records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
