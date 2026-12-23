"""Ranking catalog items by independent evidence (plain code; no Flask, LangChain or HTTP).

Primary: the customer's own criteria (place, face value, years, currency, described features, exclusions).
Secondary: agreement with our model's hypotheses, but only on what the customer did NOT state (no double counting of
correlated signals: "100" from the customer and "100" from the model is one signal, not two).
Tie-breaker: the model's order (a small prior), never ahead of evidence.

Missing evidence is not a contradiction: a summary without side descriptions gives SIDES_UNKNOWN, never a visual
match. A catalogue number counts only when VERIFIED on the record (full details) and equal including its suffix:
a lookup for P-222 never verifies P-222a, and the number we asked for is never evidence.

Identity confidence and theme verification are separate. A required theme ("a cow", "a squirrel") is verified only by
the record's own side descriptions; a summary leaves it unverified, and a hypothesis that claims it is still only a
hypothesis. Country and period alone are generic: they never make a result "strong" while the defining theme is
unchecked. A verified catalogue number or the customer's face value is discriminating evidence and may.

The result (codes, scores, confidence) is transient: it lives with the catalog record in short-term memory. Only the
coarse confidence label reaches the saved state. No calibrated probabilities are claimed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum

from app.domain.denomination import names_meet, same_unit
from app.domain.years import span


class Code(StrEnum):
    COUNTRY_MATCH = "country_match"
    COUNTRY_RELATED = "country_related"
    REGION_MATCH = "region_match"
    COUNTRY_CONFLICT = "country_conflict"
    COUNTRY_EXCLUDED = "country_excluded"
    VALUE_MATCH = "value_match"
    VALUE_CONFLICT = "value_conflict"
    UNIT_CONFLICT = "unit_conflict"  # the same amount in another currency: "100 Mark" against "100 Kronen"
    VALUE_UNKNOWN = "value_unknown"
    YEARS_MATCH = "years_match"
    YEARS_CONFLICT = "years_conflict"
    YEARS_UNKNOWN = "years_unknown"
    CURRENCY_MATCH = "currency_match"
    SIDE_FEATURE_MATCH = "side_feature_match"
    SIDE_MISMATCH = "side_mismatch"
    SIDES_UNKNOWN = "sides_unknown"
    NUMBER_VERIFIED = "catalog_number_verified"
    NUMBER_CONFLICT = "catalog_number_conflict"
    HYPOTHESIS_COUNTRY = "hypothesis_country"
    HYPOTHESIS_VALUE = "hypothesis_value"
    HYPOTHESIS_YEARS = "hypothesis_years"
    HYPOTHESIS_VALUE_CONFLICT = "hypothesis_value_conflict"
    THEME_VERIFIED = "theme_verified"  # the record's side descriptions show the theme
    THEME_HYPOTHESIS = "theme_hypothesis"  # only our model's hypothesis claims the theme
    THEME_UNVERIFIED = "theme_unverified"  # no side descriptions (a summary): not checked
    THEME_NOT_FOUND = "theme_not_found"  # the full record's descriptions do not mention it
    THEME_EXCLUDED = "theme_excluded"  # the record shows a theme the customer ruled out
    DETAIL_MATCH = "detail_match"  # a category, material or other detail the customer gave is in the record's title
    PREFERENCE_MATCH = "preference_match"  # the record shows a theme the customer would like (not required)


GENERIC = (Code.COUNTRY_MATCH, Code.YEARS_MATCH)  # fit many records at once
DISCRIMINATING = (Code.NUMBER_VERIFIED, Code.VALUE_MATCH, Code.SIDE_FEATURE_MATCH, Code.THEME_VERIFIED)


@dataclass(frozen=True)
class Weights:
    """Explainable, configurable points (not probabilities)."""

    country: float = 2.0
    related_country: float = 1.0
    region: float = 1.0
    value: float = 2.0
    years: float = 1.0
    currency: float = 0.5
    side_feature: float = 1.0
    verified_number: float = 3.0
    hypothesis_field: float = 0.5  # per hypothesis field the customer did not state
    prior_step: float = 0.05  # the model's order: tie-breaker only
    conflict: float = 3.0  # subtracted per contradiction
    strong_margin: float = 1.0  # best minus second below this: ambiguous


WEIGHTS = Weights()


@dataclass
class Customer:
    """What the customer said, reduced to what ranking needs (built from SearchCriteria by the caller)."""

    countries: list[str] = field(default_factory=list)
    collection: str | None = None  # a kind of item asked for like an issuer (zero euro notes), whatever its country
    related: list[str] = field(default_factory=list)
    regions: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    value: float | None = None
    unit: str | None = None  # the printed unit, if the customer named one ("50 kopeks")
    currency_words: set[str] = field(default_factory=set)
    year_from: int | None = None
    year_to: int | None = None
    side_words: list[tuple[str, set[str]]] = field(default_factory=list)  # (claimed side, words)
    # Required / excluded themes: each theme is a list of alternatives, each alternative the set of words that must
    # ALL appear ("steam locomotive" needs both words; "cow" or "cattle" or "bovine" are alternatives).
    themes: list[list[frozenset[str]]] = field(default_factory=list)
    excluded_themes: list[list[frozenset[str]]] = field(default_factory=list)
    # Fields the customer is not sure of or only prefers ("country", "denomination", "currency", "period"): a match counts, a
    # difference is no contradiction.
    soft: frozenset[str] = frozenset()
    detail_words: set[str] = field(default_factory=set)  # category, material, other details: a small positive signal
    preferred_themes: list[list[frozenset[str]]] = field(default_factory=list)  # wanted, never required


@dataclass
class Hypothesis:
    """One of our model's candidates, reduced to comparable fields."""

    countries: list[str]
    value: float | None
    year_from: int | None
    year_to: int | None
    number: str | None  # normalized, suffix kept: "222a"
    depicts: set[str] = field(default_factory=set)  # words of its own design description (our model's)
    unit: str | None = None
    unit_aliases: tuple[str, ...] = ()  # suggestions only: never override a known incompatible unit


@dataclass
class Record:
    """A catalog record, reduced to comparable fields (transient)."""

    item_id: str
    country: str | None  # our country code of its issuer
    country_in_regions: set[str]
    related_to: set[str]  # our codes related to its issuer (predecessors / successors)
    value: float | None
    years: list[int]
    currency_words: set[str]
    sides: dict[str, set[str]] | None  # None: summary, sides unknown
    verified_number: str | None  # from the full record only
    unit: str | None = None  # its printed unit; None: unknown (missing evidence, not a contradiction)
    # Words of its catalog title and material: evidence that it shows a theme ("1000 Yen - Mount Fuji", a polymer
    # note), also in a summary. Positive only: a title that does not name a theme never contradicts it.
    title_words: frozenset[str] = frozenset()
    collection: str | None = None  # what it belongs to beside its issuer (see Customer.collection)

    def shown_words(self) -> set[str]:
        """Every word that may show a theme: the side descriptions (full record), the title and the material."""
        return set(self.title_words).union(*(self.sides or {}).values())


@dataclass
class Ranked:
    item_id: str
    customer_score: float
    hypothesis_score: float
    prior: float
    evidence: list[Code]
    conflicts: int
    hypothesis: int | None  # index of the hypothesis it agrees with best
    confidence: str = "weak"  # strong | tentative | weak (coarse; set by `rank`)
    theme_status: str = "not_required"  # verified | hypothesis | unverified | not_found | not_required
    verification: str = "unverified"  # verified | partially_verified | unverified | contradicted (set by `rank`)

    @property
    def total(self) -> float:
        return self.customer_score + self.hypothesis_score + self.prior


def normalize_number(value: str | None) -> str | None:
    """"P-222a" / "P#222a" / "Pick 222a" -> "222a"; "KM# 129.1" -> "129.1". Suffix and decimals kept."""
    if not value:
        return None
    match = re.search(r"(\d+(?:\.\d+)?[a-z]{0,2})\b", value.lower())
    return match.group(1) if match else None


def years_of(text: str) -> list[int]:
    years = [int(y) for y in re.findall(r"(?<!\d)(1[5-9]\d\d|20\d\d)(?!\d)", text or "")]
    if len(years) >= 2 and "-" in (text or ""):
        return list(range(min(years), max(years) + 1))
    return years


def shows(theme: list[frozenset[str]], words: set[str]) -> bool:
    """Does a text (its words) show a theme: all words of one of its alternatives?"""
    return any(alternative and alternative <= words for alternative in theme)


def _overlaps(years: list[int], low: int | None, high: int | None) -> bool | None:
    period = span(low, high)
    if not years or period is None:
        return None
    return any(period[0] <= y <= period[1] for y in years)


def score(record: Record, customer: Customer, hypotheses: list[Hypothesis], linked: int | None,
          prior_index: int, weights: Weights = WEIGHTS) -> Ranked:
    """One record against everything we know. linked: the only hypothesis to compare it with (None: the best one)."""
    tally = Tally()
    place_evidence(tally, record, customer, weights)
    value_evidence(tally, record, customer, weights)
    years_evidence(tally, record, customer, weights)
    word_evidence(tally, record, customer, weights)
    side_evidence(tally, record, customer, weights)
    theme_status = theme_evidence(tally, record, customer, weights)

    index, agreement = best_hypothesis(record, customer, hypotheses, linked, weights)
    tally.codes += agreement.codes
    if agreement.points <= 0 and linked is None:
        index = None  # nothing agrees: the record belongs to no hypothesis
    if theme_status == "unverified" and index is not None and all(
            shows(t, hypotheses[index].depicts) for t in customer.themes):
        theme_status = "hypothesis"
    if theme_status in OPEN_THEMES:
        tally.note(OPEN_THEMES[theme_status])
    return Ranked(item_id=record.item_id, customer_score=tally.points - weights.conflict * tally.conflicts,
                  hypothesis_score=agreement.points, prior=-weights.prior_step * prior_index, evidence=tally.codes,
                  conflicts=tally.conflicts, hypothesis=index, theme_status=theme_status)


# --- The kinds of evidence, in the order `score` adds them up ---------------------------------------------------------
OPEN_THEMES = {"unverified": Code.THEME_UNVERIFIED, "hypothesis": Code.THEME_HYPOTHESIS,
               "not_found": Code.THEME_NOT_FOUND}


@dataclass
class Tally:
    """The evidence found so far for one record."""

    codes: list[Code] = field(default_factory=list)
    points: float = 0.0
    conflicts: int = 0

    def match(self, code: Code, points: float) -> None:
        self.codes.append(code)
        self.points += points

    def conflict(self, code: Code, count: int = 1) -> None:
        self.codes.append(code)
        self.conflicts += count

    def note(self, code: Code) -> None:
        """Worth knowing, but neither for nor against the record."""
        self.codes.append(code)


def place_evidence(tally: Tally, record: Record, customer: Customer, weights: Weights) -> None:
    """The closest of: ruled out, the country named, one related to it, its region, another country. A collection asked
    for (zero euro notes) is matched first; a country named with it still counts."""
    excluded = {record.country, record.collection} & set(customer.excluded)
    if customer.collection and not excluded:
        if record.collection != customer.collection:
            tally.conflict(Code.COUNTRY_CONFLICT)
            return
        if not customer.countries or record.country in (None, customer.collection):
            tally.match(Code.COUNTRY_MATCH, weights.country)
            return
    if not record.country and not excluded:
        return
    if excluded:
        tally.conflict(Code.COUNTRY_EXCLUDED, 2)
    elif record.country in customer.countries:
        tally.match(Code.COUNTRY_MATCH, weights.country)
    elif record.country in customer.related or set(customer.countries) & record.related_to:
        tally.match(Code.COUNTRY_RELATED, weights.related_country)
    elif record.country_in_regions & set(customer.regions):
        tally.match(Code.REGION_MATCH, weights.region)
    elif customer.countries and "country" not in customer.soft:
        tally.conflict(Code.COUNTRY_CONFLICT)


def value_evidence(tally: Tally, record: Record, customer: Customer, weights: Weights) -> None:
    if customer.value is None:
        return
    if record.value is None:
        tally.note(Code.VALUE_UNKNOWN)
        return
    same_amount = record.value == customer.value
    if same_amount and ("currency" in customer.soft or same_unit(customer.unit, record.unit, record=True) is not False):
        tally.match(Code.VALUE_MATCH, weights.value)
    elif "denomination" not in customer.soft:
        tally.conflict(Code.UNIT_CONFLICT if same_amount else Code.VALUE_CONFLICT)


def years_evidence(tally: Tally, record: Record, customer: Customer, weights: Weights) -> None:
    overlap = _overlaps(record.years, customer.year_from, customer.year_to)
    if overlap is True:
        tally.match(Code.YEARS_MATCH, weights.years)
    elif overlap is False and "period" not in customer.soft:
        tally.conflict(Code.YEARS_CONFLICT)
    elif customer.year_from or customer.year_to:
        tally.note(Code.YEARS_UNKNOWN)


def word_evidence(tally: Tally, record: Record, customer: Customer, weights: Weights) -> None:
    """Small signals from words, where only a match counts: the currency; a category, material or other detail
    (titles rarely say them, so absence is no conflict); a theme the customer would like."""
    if customer.currency_words and names_meet(customer.currency_words, record.currency_words):
        tally.match(Code.CURRENCY_MATCH, weights.currency)
    if customer.detail_words and names_meet(customer.detail_words, record.currency_words):
        tally.match(Code.DETAIL_MATCH, weights.currency)
    if any(shows(t, record.shown_words()) for t in customer.preferred_themes):
        tally.match(Code.PREFERENCE_MATCH, weights.currency)


def side_evidence(tally: Tally, record: Record, customer: Customer, weights: Weights) -> None:
    """What the customer described on a side, compared with real side descriptions only. Found on the other side: it
    still counts, with a note (customers mix up front and back)."""
    if record.sides is None:
        if customer.side_words:
            tally.note(Code.SIDES_UNKNOWN)
        return
    for claimed, wanted in customer.side_words:
        hits = [name for name, words in record.sides.items() if wanted & words]
        if hits:
            tally.match(Code.SIDE_FEATURE_MATCH, weights.side_feature)
            if claimed in record.sides and claimed not in hits:
                tally.note(Code.SIDE_MISMATCH)


def theme_evidence(tally: Tally, record: Record, customer: Customer, weights: Weights) -> str:
    """The status of the required themes: only the record's own side descriptions, title or material verify them. A
    ruled-out theme counts only where a side description shows it."""
    if record.sides is not None and any(
            shows(t, set().union(*record.sides.values())) for t in customer.excluded_themes):
        tally.conflict(Code.THEME_EXCLUDED)
    if not customer.themes:
        return "not_required"
    if all(shows(t, record.shown_words()) for t in customer.themes):
        tally.match(Code.THEME_VERIFIED, weights.side_feature)
        return "verified"
    return "unverified" if record.sides is None else "not_found"


def hypothesis_evidence(record: Record, customer: Customer, hypothesis: Hypothesis, weights: Weights) -> Tally:
    """Agreement with one of our model's candidates: only on fields the customer did not state (no signal counts
    twice), and on the catalogue number, which only the record itself verifies."""
    tally = Tally()
    if record.verified_number and hypothesis.number:
        if record.verified_number == hypothesis.number:
            tally.match(Code.NUMBER_VERIFIED, weights.verified_number)
        else:
            tally.note(Code.NUMBER_CONFLICT)
    if not (customer.countries or customer.collection) and {record.country, record.collection} & set(
            hypothesis.countries):
        tally.match(Code.HYPOTHESIS_COUNTRY, weights.hypothesis_field)
    if hypothesis.value is not None and record.value is not None:
        # Equal amounts are not the same face value: 50 kopeks are not 50 rubles. An unknown unit is no
        # contradiction. The customer's own amount is counted once (`value_evidence`), the hypothesis adds its unit.
        unit = same_unit(hypothesis.unit, record.unit, hypothesis.unit_aliases, record=True)
        if hypothesis.value != record.value or unit is False:
            tally.match(Code.HYPOTHESIS_VALUE_CONFLICT, -weights.hypothesis_field)
        elif customer.value is None or (customer.unit is None and unit):
            tally.match(Code.HYPOTHESIS_VALUE, weights.hypothesis_field)
    if not (customer.year_from or customer.year_to) and _overlaps(record.years, hypothesis.year_from,
                                                                  hypothesis.year_to):
        tally.match(Code.HYPOTHESIS_YEARS, weights.hypothesis_field)
    return tally


def best_hypothesis(record: Record, customer: Customer, hypotheses: list[Hypothesis], linked: int | None,
                    weights: Weights) -> tuple[int | None, Tally]:
    """The hypothesis the record agrees with best (the model's first among equals), or how it agrees with the linked
    one."""
    best, agreement = None, Tally()
    for index, hypothesis in enumerate(hypotheses):
        if linked is not None and index != linked:
            continue
        found = hypothesis_evidence(record, customer, hypothesis, weights)
        if best is None or found.points > agreement.points:
            best, agreement = index, found
    return best, agreement


def rank(scored: list[Ranked], weights: Weights = WEIGHTS) -> tuple[list[Ranked], str]:
    """Best first. Outcome: strong (one clear winner without contradictions), ambiguous (several close ones),
    tentative (a best one, but weak or with missing evidence), weak (only items with contradictions), empty."""
    if not scored:
        return [], "empty"
    ordered = sorted(scored, key=lambda r: (r.conflicts > 0, -r.total))
    for r in ordered:
        clean = r.conflicts == 0
        solid = sum(1 for c in r.evidence if c in (*GENERIC, *DISCRIMINATING)) >= 2
        discriminating = any(c in r.evidence for c in DISCRIMINATING)
        theme_open = r.theme_status in ("unverified", "hypothesis", "not_found")
        # What the customer described on a side (an inscription, a motif) that no record text could check is open
        # too: country and period alike never confirm it (e.g. "with USSR text" on 1992 Russian notes).
        sides_open = Code.SIDES_UNKNOWN in r.evidence and Code.SIDE_FEATURE_MATCH not in r.evidence
        theme_open = theme_open or (sides_open and not discriminating)
        # Two generic matches (country, period) are not enough while the defining theme is unchecked.
        strong = clean and solid and (discriminating or not theme_open)
        r.confidence = "strong" if strong else "tentative" if clean else "weak"
        customer_fact = any(c in r.evidence for c in (*GENERIC, *DISCRIMINATING, Code.COUNTRY_RELATED,
                                                      Code.REGION_MATCH))
        r.verification = ("contradicted" if not clean else "verified" if strong and not theme_open
                          else "partially_verified" if customer_fact else "unverified")
    best = ordered[0]
    if best.conflicts:
        return ordered, "weak"
    close = [r for r in ordered[1:] if r.conflicts == 0 and best.total - r.total < weights.strong_margin
             and r.confidence == best.confidence]
    if best.confidence == "strong":
        return ordered, "ambiguous" if close else "strong"
    return ordered, "tentative"
