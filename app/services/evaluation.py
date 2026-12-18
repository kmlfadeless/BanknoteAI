"""From our schemas to the domain ranking (app/domain/ranking.py), and back.

Catalog records are only read here, in this process; the result (evidence codes, scores) is transient and is kept
with the record in short-term memory (`ItemDetails.match`). The saved reference gets only the coarse confidence.
"""

from __future__ import annotations

from app.agent import countries
from app.agent.catalog import words
from app.domain import ranking
from app.domain.denomination import face_value
from app.domain.ranking import Code, Customer, Hypothesis, Ranked, Record
from app.agent.periods import search_years
from app.agent.schemas import Identification, ItemDetails, ItemKind, MatchInfo, SearchCriteria


def customer_from(criteria: SearchCriteria) -> Customer:
    year_from, year_to = search_years(criteria.year_from, criteria.year_to, None)
    return Customer(
        countries=list(criteria.countries), related=list(criteria.related_countries), regions=list(criteria.regions),
        excluded=list(criteria.excluded_countries), value=face_value(criteria.denomination),
        currency_words=words(criteria.currency or ""), year_from=year_from, year_to=year_to,
        side_words=[(s.claimed_side, words(" ".join(s.features + s.inscriptions)) or words(" ".join(s.colors)))
                    for s in criteria.sides if not s.is_empty()],
    )


def hypothesis_from(identification: Identification, kind: ItemKind) -> Hypothesis:
    found = countries.find_places(identification.country, identification.year_from, identification.year_to)
    number = identification.pick if kind == "banknote" else identification.km
    return Hypothesis(countries=[*found.countries, *found.related], value=face_value(identification.denomination),
                      year_from=identification.year_from, year_to=identification.year_to or identification.year_from,
                      number=ranking.normalize_number(number))


def record_from(item: ItemDetails) -> Record:
    code = countries.identify_issuer(item.country)
    entry = countries.country(code) if code else None
    full = item.record == "full"
    sides = None
    if full and any(side and side != "no description" for side in (item.obverse, item.reverse)):
        sides = {"obverse": words(item.obverse), "reverse": words(item.reverse)}
    number = item.catalog_ids.pick if item.kind == "banknote" else item.catalog_ids.krause
    return Record(
        item_id=item.id, country=code, country_in_regions=set(entry.regions) if entry else set(),
        related_to=set(entry.related) if entry else set(),
        value=face_value(item.denomination) if item.denomination else None,
        years=ranking.years_of(item.years), currency_words=words(f"{item.currency} {item.title}"), sides=sides,
        verified_number=ranking.normalize_number(number) if full else None,
    )


def evaluate(items: list[tuple[ItemDetails, int | None, int]], criteria: SearchCriteria,
             identifications: list[Identification], kind: ItemKind) -> tuple[list[Ranked], str]:
    """items: (record, linked hypothesis index or None, prior index). Returns the ranking and its outcome."""
    customer = customer_from(criteria)
    hypotheses = [hypothesis_from(i, kind) for i in identifications]
    scored = [ranking.score(record_from(item), customer, hypotheses, linked, prior)
              for item, linked, prior in items]
    return ranking.rank(scored)


def match_info(ranked: Ranked) -> MatchInfo:
    """The transient evaluation, kept with the record in short-term memory."""
    return MatchInfo(score=round(ranked.total, 2), matched_sides=[], side_mismatch=Code.SIDE_MISMATCH in ranked.evidence,
                     evidence=[str(c) for c in ranked.evidence], confidence=ranked.confidence)
