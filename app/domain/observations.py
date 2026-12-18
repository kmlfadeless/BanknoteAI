"""Observations from every source merged into one set of search facts, conflicts kept (plain code).

Sources: the customer's words, a photo analyzer, OCR, local rules (country finder, period reader), our reference
knowledge, our model. Each observation has a field, a value, a polarity (it IS / it is NOT), a confidence and its
source. Merging never silently overwrites: the customer's own words win over machine readings, a later customer
statement corrects an earlier one, and two confident readings that disagree (photo year 1998, customer 1993) are a
conflict to ask about.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

Source = Literal["customer", "image", "ocr", "local_rule", "knowledge", "model"]
PRIORITY = {"customer": 5, "ocr": 4, "image": 3, "local_rule": 3, "knowledge": 2, "model": 1}
CONFLICT_CONFIDENCE = 0.6  # below this a reading is a hint, not something to ask about


@dataclass
class Observation:
    field: str  # country | denomination | currency | year | side_feature | color | issuer | catalog_number
    value: str
    source: Source
    confidence: float = 1.0
    negative: bool = False  # "not Russian"
    turn: int = 0  # when it was said / read: later customer statements correct earlier ones

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Merged:
    facts: dict[str, Observation] = field(default_factory=dict)  # field -> the observation used
    excluded: dict[str, list[str]] = field(default_factory=dict)  # field -> values ruled out
    conflicts: list[dict] = field(default_factory=list)  # to ask the customer about

    def needs_clarification(self) -> bool:
        return bool(self.conflicts)


def _same(a: str, b: str) -> bool:
    return a.strip().lower() == b.strip().lower()


def merge(observations: list[Observation]) -> Merged:
    merged = Merged()
    by_field: dict[str, list[Observation]] = {}
    for o in observations:
        if o.negative:
            merged.excluded.setdefault(o.field, []).append(o.value)
        else:
            by_field.setdefault(o.field, []).append(o)
    for name, found in by_field.items():
        found = [o for o in found if not any(_same(o.value, x) for x in merged.excluded.get(name, []))]
        if not found:
            continue
        customer = [o for o in found if o.source == "customer"]
        if customer:  # the customer's latest statement wins; machine readings that disagree are flagged
            chosen = max(customer, key=lambda o: o.turn)
        else:
            chosen = max(found, key=lambda o: (PRIORITY[o.source], o.confidence))
        merged.facts[name] = chosen
        for other in found:
            if other is chosen or _same(other.value, chosen.value):
                continue
            if other.source == "customer" and other.turn < chosen.turn:
                continue  # corrected by the customer
            if other.confidence >= CONFLICT_CONFIDENCE and chosen.confidence >= CONFLICT_CONFIDENCE:
                merged.conflicts.append({"field": name, "kept": chosen.to_dict(), "other": other.to_dict()})
    return merged


def from_image(result, turn: int) -> list[Observation]:
    """Readings of an ImageAnalysisResult (app/domain/images.py) as observations."""
    observations = [Observation(field=r.field, value=r.value, source="image", confidence=r.confidence, turn=turn)
                    for r in result.readings]
    observations += [Observation(field="text", value=t, source="ocr", confidence=0.7, turn=turn)
                     for t in result.ocr_text]
    return observations
