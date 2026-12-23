"""Local comparison of the LLM's own identification with the catalog (Numista) results.

Numista's terms forbid sending its data to an external LLM, so this runs as plain code in our process: no request
leaves the server.

For every catalog item: which of the LLM identifications it agrees with, and how strongly:

| Evidence                                   | Points |
|--------------------------------------------|--------|
| same Pick number (banknote) / KM (coin)    | 3      |
| same country (or a predecessor/successor)  | 2 (1)  |
| same face value (amount and unit)          | 1.5    |
| same amount, a unit unknown                | 1      |
| same currency                              | 0.5    |
| years overlap                              | 1      |
| words of the side descriptions in common   | up to 2|

A different face value rules a link out (a 5 rubles note is never "the 1 ruble note" the LLM meant), and so does an
incompatible unit (50 kopeks are not 50 rubles): app/domain/denomination.compare_denominations, the same rule the
ranking applies.
An agreement of AGREEMENT_THRESHOLD or more links the item to the identification. Ranking itself is done by
app/domain/ranking.py (which applies the same face value rule).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from app.agent import countries
from app.agent.catalog import issuer_codes, words, years_overlap
from app.agent.schemas import Identification, ItemDetails
from app.domain.denomination import compare_denominations, unit_of_record
from app.domain.ranking import normalize_number

AGREEMENT_THRESHOLD = 3.0


@dataclass
class Comparison:
    item_id: str
    identification: int | None  # index into the identifications, None: agrees with none of them
    agreement: float
    reasons: list[str] = field(default_factory=list)  # our own words, no catalog text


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
        if issuer_codes(item) & set(ours.countries):
            score += 2
            reasons.append("same country")
        elif code and (code in ours.related or any(code in (countries.country(c).related if countries.country(c)
                                                            else ()) for c in ours.countries)):
            score += 1
            reasons.append("related country")
        elif not ours.countries and not code and words(identification.country) & words(item.country):
            score += 2  # neither is in our country list (a fantasy or little-known issuer): compared by name
            reasons.append("same country")
        value = compare_denominations(identification.denomination, item.denomination, identification.unit_aliases,
                                      our_unit=identification.unit,
                                      their_unit=unit_of_record(item.denomination, item.title))
        if value == "conflict":
            return 0.0, ["different face value"]
        if value:
            score += 1.5 if value == "match" else 1
            reasons.append("same face value" if value == "match" else "same amount")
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
