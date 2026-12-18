"""Local comparison of the LLM's own identification with the catalog (Numista) results.

Numista's terms forbid sending its data to an external LLM, so this runs as plain code in our process: no request
leaves the server.

For every catalog item: which of the LLM identifications it agrees with, and how strongly:

| Evidence                                   | Points |
|--------------------------------------------|--------|
| same Pick number (banknote) / KM (coin)    | 3      |
| same country (or a predecessor/successor)  | 2 (1)  |
| same face value                            | 1.5    |
| same currency                              | 0.5    |
| years overlap                              | 1      |
| words of the side descriptions in common   | up to 2|

A different face value rules a link out (a 5 rubles note is never "the 1 ruble note" the LLM meant).
An agreement of AGREEMENT_THRESHOLD or more links the item to the identification; it adds to the item's own match
with the customer's description, so items that both fit the description and what the LLM expects come first.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from app.agent import countries
from app.agent.catalog import words, years_overlap
from app.agent.schemas import Identification, ItemDetails
from app.domain.denomination import face_value  # noqa: F401  (re-exported: older imports)
from app.domain.ranking import normalize_number

AGREEMENT_THRESHOLD = 3.0
AGREEMENT_WEIGHT = 0.5  # how much the agreement adds to the description match when ranking


@dataclass
class Comparison:
    item_id: str
    identification: int | None  # index into the identifications, None: agrees with none of them
    agreement: float
    reasons: list[str] = field(default_factory=list)  # our own words, no catalog text

    def rank_score(self, description_score: float) -> float:
        return description_score + AGREEMENT_WEIGHT * self.agreement


class Comparator(Protocol):
    def compare(self, identifications: list[Identification], items: list[ItemDetails]) -> list[Comparison]: ...


class LocalComparator:
    def compare(self, identifications: list[Identification], items: list[ItemDetails]) -> list[Comparison]:
        results = []
        for item in items:
            best = Comparison(item_id=item.id, identification=None, agreement=0.0)
            for index, identification in enumerate(identifications):
                agreement, reasons = self.agreement(identification, item)
                if agreement > best.agreement:
                    best = Comparison(item.id, index, agreement, reasons)
            if best.agreement < AGREEMENT_THRESHOLD:
                best.identification = None
            results.append(best)
        return results

    @staticmethod
    def agreement(identification: Identification, item: ItemDetails) -> tuple[float, list[str]]:
        score, reasons = 0.0, []
        # A catalogue number counts only when verified on the item's own record, and only if exactly equal
        # (suffix kept): the number a lookup asked for is never evidence, and P-222 is not P-222a.
        for ours, theirs, name in ((identification.pick, item.catalog_ids.pick, "Pick number"),
                                   (identification.km, item.catalog_ids.krause, "KM number")):
            a, b = normalize_number(ours), normalize_number(theirs)
            if a and b and item.record == "full" and a == b:
                score += 3
                reasons.append(f"same {name}")
        ours = countries.find_places(identification.country)
        code = countries.identify_issuer(item.country)
        if code and code in ours.countries:
            score += 2
            reasons.append("same country")
        elif code and (code in ours.related or any(code in (countries.country(c).related if countries.country(c)
                                                            else ()) for c in ours.countries)):
            score += 1
            reasons.append("related country")
        elif not ours.countries and not code and words(identification.country) & words(item.country):
            score += 2  # neither is in our country list (a fantasy or little-known issuer): compared by name
            reasons.append("same country")
        value_a, value_b = face_value(identification.denomination), face_value(item.denomination)
        if value_a is not None and value_b is not None and value_a != value_b:
            return 0.0, ["different face value"]
        if value_a is not None and value_a == value_b:
            score += 1.5
            reasons.append("same face value")
        if identification.currency and words(identification.currency) & words(f"{item.currency} {item.title}"):
            score += 0.5
            reasons.append("same currency")
        if years_overlap(item.years, identification.year_from, identification.last_year(date.today().year)):
            score += 1
            reasons.append("years overlap")
        described = words(f"{identification.obverse or ''} {identification.reverse or ''}")
        catalog_sides = words(f"{item.obverse} {item.reverse}") if item.record == "full" else set()
        if described and catalog_sides:  # a summary has no sides: no design evidence either way
            common = len(described & catalog_sides) / min(len(described), len(catalog_sides))
            if common:
                score += round(2 * common, 2)
                reasons.append("similar designs")
        return score, reasons
