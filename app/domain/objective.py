"""What the customer is trying to achieve, kept across the whole chat (plain code: no Flask, LangChain or HTTP).

Two things are kept apart:
* the persistent SEARCH MODE (identify one item, find items with a theme, see a currency, look up a catalogue number);
* the meaning of the LATEST message (describe, refine, relax a constraint, ...), which only changes the objective.

The values the customer gave (country codes, face value, years, ...) stay in `SearchCriteria`. This module keeps what a
bare value cannot say: that a field is unknown to the customer, irrelevant to them (unrestricted), excluded,
uncertain, or simply not supplied yet, plus the required and excluded themes and which fields we asked about.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class SearchMode(StrEnum):
    IDENTIFICATION = "identification"  # one item the customer has or has seen
    THEMATIC_SEARCH = "thematic_search"  # items with a theme, motif, person, object, material, ...
    CURRENCY_OVERVIEW = "currency_overview"  # a currency / a country's issues in general
    CATALOG_LOOKUP = "catalog_lookup"  # a catalogue number the customer gave


class ConstraintStatus(StrEnum):
    UNSPECIFIED = "unspecified"  # not supplied (yet)
    UNKNOWN = "unknown"  # the customer does not know it
    UNRESTRICTED = "unrestricted"  # the customer does not care: any value
    REQUIRED = "required"  # a value the result must have
    PREFERRED = "preferred"  # nice to have
    EXCLUDED = "excluded"  # a value the result must NOT have
    UNCERTAIN = "uncertain"  # a tentative observation ("probably Russian")


# The fields the dialogue talks about. "theme" is what is shown on the item (an animal, a building, a person, ...).
FIELDS = ("country", "denomination", "period", "theme", "colors", "currency", "catalog_number", "material")
OPEN = (ConstraintStatus.UNSPECIFIED,)  # a field that may still be asked about
SETTLED = (ConstraintStatus.UNKNOWN, ConstraintStatus.UNRESTRICTED)  # answered: never asked again
SOFT = (ConstraintStatus.UNCERTAIN, ConstraintStatus.PREFERRED)  # a value kept as a hint, never a requirement


class ThemeTerm(BaseModel):
    term: str
    status: ConstraintStatus = ConstraintStatus.REQUIRED  # required | excluded | preferred
    source: str = "customer"


class Asked(BaseModel):
    fields: list[str]
    mode: SearchMode
    code: str = ""  # the policy's decision code


class SearchObjective(BaseModel):
    """Saved in the graph state (our own data only)."""

    mode: SearchMode = SearchMode.IDENTIFICATION
    mode_source: str = "default"  # default | customer (changed by a message) | legacy (a chat saved before objectives)
    statuses: dict[str, ConstraintStatus] = Field(default_factory=dict)  # only explicit ones
    themes: list[ThemeTerm] = Field(default_factory=list)
    asked: list[str] = Field(default_factory=list)  # fields of the LAST question, still open
    history: list[Asked] = Field(default_factory=list)  # every question asked, in order

    def explicit(self, field: str) -> ConstraintStatus | None:
        return self.statuses.get(field)

    def required_themes(self) -> list[str]:
        return [t.term for t in self.themes if t.status == ConstraintStatus.REQUIRED]

    def excluded_themes(self) -> list[str]:
        return [t.term for t in self.themes if t.status == ConstraintStatus.EXCLUDED]

    def preferred_themes(self) -> list[str]:
        return [t.term for t in self.themes if t.status == ConstraintStatus.PREFERRED]

    def soft_fields(self) -> list[str]:
        """Fields whose value is a hint, not a requirement: uncertain observations and preferences. A result that
        differs there is not contradicted."""
        return [f for f, s in self.statuses.items() if s in SOFT]

    def was_asked(self, field: str, mode: SearchMode | None = None) -> bool:
        return any(field in a.fields and (mode is None or a.mode == mode) for a in self.history)

    def summary(self) -> dict:
        """Compact form for developer logs and model briefs (our own data)."""
        return {"mode": str(self.mode), "statuses": {k: str(v) for k, v in self.statuses.items()},
                "themes": self.required_themes(), "excluded_themes": self.excluded_themes(),
                "preferred_themes": self.preferred_themes(), "asked": self.asked,
                "asked_before": sorted({f for a in self.history if a.mode == self.mode for f in a.fields})}


def status_of(objective: SearchObjective, field: str, has_value: bool, uncertain: bool = False) -> ConstraintStatus:
    """The effective status: an explicit one (unknown, unrestricted, excluded) wins while no value is given; a value
    makes the field required (uncertain when the customer hedged it)."""
    explicit = objective.explicit(field)
    if has_value:
        if explicit in (ConstraintStatus.UNCERTAIN, ConstraintStatus.PREFERRED):
            return explicit
        return ConstraintStatus.UNCERTAIN if uncertain else ConstraintStatus.REQUIRED
    if explicit in (ConstraintStatus.UNKNOWN, ConstraintStatus.UNRESTRICTED, ConstraintStatus.EXCLUDED):
        return explicit
    return ConstraintStatus.UNSPECIFIED
