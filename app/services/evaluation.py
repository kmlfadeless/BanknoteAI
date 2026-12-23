"""From our schemas to the domain ranking (app/domain/ranking.py), and back.

Catalog records are only read here, in this process; the result (evidence codes, scores) is transient and is kept
with the record in short-term memory (`ItemDetails.match`). The saved reference gets only the coarse confidence.
"""

from __future__ import annotations

from app.agent import countries
from app.agent.catalog import catalog_number, is_zero_euro, words
from app.domain import ranking
from app.domain.denomination import item_value, stated_value, unit_of, unit_of_record
from app.domain.ranking import Code, Customer, Hypothesis, Ranked, Record
from app.agent.periods import search_years
from app.agent.schemas import Identification, ItemDetails, ItemKind, MatchInfo, ResultRef, SearchCriteria
from app.knowledge.themes import excludes, expand, stems


def theme_alternatives(terms: list[str]) -> list[list[frozenset[str]]]:
    return [expand(t).alternatives() for t in terms]


def customer_from(criteria: SearchCriteria, themes: list[str] | None = None,
                  excluded_themes: list[str] | None = None, soft: list[str] | None = None,
                  preferred_themes: list[str] | None = None) -> Customer:
    """themes: the objective's required themes. Theme words are compared as themes (with their equivalent terms),
    not again as side words (one signal, not two). soft: fields the customer is not sure of or only prefers
    (SearchObjective.soft_fields): their values count when they match, never as a contradiction."""
    year_from, year_to = search_years(criteria.year_from, criteria.year_to, None)
    # A feature the customer put on a named side is checked as a side feature (which also notices the other side);
    # the other theme words are checked as themes.
    on_named_side = {expand(f).name for s in criteria.sides if s.claimed_side in ("obverse", "reverse")
                     for f in s.features}
    themes = [t for t in (themes or []) if expand(t).name not in on_named_side]
    theme_keys = {expand(t).name for t in themes}
    side_words = []
    for s in criteria.sides:
        features = [f for f in s.features if expand(f).name not in theme_keys]
        text = " ".join(features + s.inscriptions)
        if text.strip() or s.colors:
            side_words.append((s.claimed_side, words(text) or words(" ".join(s.colors))))
    return Customer(
        countries=[c for c in criteria.countries if c != countries.ZERO_EURO],
        collection=countries.ZERO_EURO if countries.ZERO_EURO in criteria.countries else None, related=list(criteria.related_countries), regions=list(criteria.regions),
        excluded=list(criteria.excluded_countries), value=stated_value(criteria.denomination),
        unit=unit_of(criteria.denomination),
        currency_words=words(criteria.currency or ""), year_from=year_from, year_to=year_to,
        side_words=[w for w in side_words if w[1]], themes=theme_alternatives(themes or []),
        excluded_themes=theme_alternatives(excluded_themes or []), soft=frozenset(soft or ()),
        detail_words=words(" ".join(v for v in (criteria.category, criteria.material, *criteria.other) if v)),
        preferred_themes=theme_alternatives(preferred_themes or []),
    )


# What "verification" of a listed catalog record means (for the question-answering agent): a coarse check of the
# customer's facts, never an identification of the exact issue.
VERIFICATION_MEANS = ("verified: nothing the customer described conflicts with the catalog record and its country, "
                      "face value or other facts the record shows agree; it does not confirm the exact issue, design, "
                      "years or catalogue number")


def certainty(ref: ResultRef) -> str:
    """How sure what we say about a listed result is, in words the question-answering agent must keep in its answer."""
    if ref.verification == "contradicted":
        return "contradicted: the catalog record differs from what the customer described; say so, never call it a match"
    if ref.ai_only:
        return ("unverified AI suggestion: no catalog record confirms that this item exists as described; say so in the "
                "answer, never state it as what the item is")
    if ref.verification == "verified":
        return "the catalog record fits what the customer described; the exact issue and design are not confirmed"
    if ref.verification == "partially_verified":
        return "partly checked: the catalog record confirms only some of what the customer described; say so"
    return "not checked against the customer's description; say so"


def stated_identification(ref: ResultRef, item: ItemDetails | None) -> dict | None:
    """Our identification of a listed result as the question-answering agent may state it. A Pick or KM number from
    our model is its recollection: on a catalog record it stays only when the record itself carries the same number
    (a full record); otherwise it is left out, so a guess is never stated as the record's number. An AI suggestion
    without a record keeps its numbers (it is presented as an unverified suggestion)."""
    if ref.identification is None:
        return None
    out = ref.identification.model_dump(exclude_none=True, exclude={"claimed_themes"})
    if ref.ai_only:
        return out
    ids = item.catalog_ids if item is not None else None
    for name, theirs in (("pick", ids.pick if ids else None), ("km", ids.krause if ids else None)):
        if out.get(name) and catalog_number(out[name]) != catalog_number(theirs):
            out.pop(name)
            out["catalogue_number"] = ("our model's guess left out: the catalog record does not confirm it; see "
                                       "**More details**")
    return out


def depicted_words(identification: Identification) -> set[str]:
    """The words of what a hypothesis says is on the item, and of the requested themes our model says that shows (a lion
    shows "animals"). A claim our vocabulary contradicts does not count: an electric train is no "steam locomotive"."""
    words = stems(" ".join(v or "" for v in (identification.title, identification.obverse, identification.reverse,
                                             identification.description)))
    claimed = [t for t in identification.claimed_themes if not excludes(t, words)]
    return words.union(*(stems(t) for t in claimed))


def hypothesis_from(identification: Identification, kind: ItemKind) -> Hypothesis:
    found = countries.find_places(identification.country, identification.year_from, identification.year_to)
    number = identification.pick if kind == "banknote" else identification.km
    return Hypothesis(countries=[*found.countries, *found.related], value=stated_value(identification.denomination),
                      year_from=identification.year_from, year_to=identification.year_to or identification.year_from,
                      number=ranking.normalize_number(number),
                      unit=identification.unit or unit_of(identification.denomination),
                      unit_aliases=tuple(identification.unit_aliases),
                      depicts=depicted_words(identification))


def record_from(item: ItemDetails) -> Record:
    code = countries.identify_issuer(item.country)
    entry = countries.country(code) if code else None
    full = item.record == "full"
    sides = None
    if full and any(side and side != "no description" for side in (item.obverse, item.reverse)):
        sides = {"obverse": words(item.obverse) | stems(item.obverse),
                 "reverse": words(item.reverse) | stems(item.reverse)}
    number = item.catalog_ids.pick if item.kind == "banknote" else item.catalog_ids.krause
    return Record(
        item_id=item.id, country=code, collection=countries.ZERO_EURO if is_zero_euro(item) else None, country_in_regions=set(entry.regions) if entry else set(),
        related_to=set(entry.related) if entry else set(),
        value=item_value(item.denomination, item.title, countries.long_scale(item.country)),
        years=ranking.years_of(item.years), currency_words=words(f"{item.currency} {item.title}"), sides=sides,
        verified_number=ranking.normalize_number(number) if full else None,
        unit=unit_of_record(item.denomination, item.title),
        title_words=frozenset(stems(f"{item.title} {item.material or ''}")),
    )


def evaluate(items: list[tuple[ItemDetails, int | None, int]], criteria: SearchCriteria,
             identifications: list[Identification], kind: ItemKind, themes: list[str] | None = None,
             excluded_themes: list[str] | None = None, soft: list[str] | None = None,
             preferred_themes: list[str] | None = None) -> tuple[list[Ranked], str]:
    """items: (record, linked hypothesis index or None, prior index). Returns the ranking and its outcome."""
    customer = customer_from(criteria, themes, excluded_themes, soft, preferred_themes)
    hypotheses = [hypothesis_from(i, kind) for i in identifications]
    scored = [ranking.score(record_from(item), customer, hypotheses, linked, prior)
              for item, linked, prior in items]
    return ranking.rank(scored)


# What a catalog record confirms or contradicts, in our own coarse words (a catalog match never verifies a claim the
# record does not show: a summary has no design, so a theme stays unchecked).
CONFIRMS = {Code.COUNTRY_MATCH: "country", Code.COUNTRY_RELATED: "country (related issuer)", Code.VALUE_MATCH:
            "face value", Code.YEARS_MATCH: "years", Code.NUMBER_VERIFIED: "catalogue number", Code.THEME_VERIFIED:
            "what is shown", Code.HYPOTHESIS_VALUE: "face value", Code.HYPOTHESIS_YEARS: "years",
            Code.HYPOTHESIS_COUNTRY: "country", Code.SIDE_FEATURE_MATCH: "a described feature"}
CONTRADICTS = {Code.COUNTRY_CONFLICT: "country", Code.COUNTRY_EXCLUDED: "a country you ruled out",
               Code.VALUE_CONFLICT: "face value", Code.UNIT_CONFLICT: "currency", Code.YEARS_CONFLICT: "years", Code.NUMBER_CONFLICT:
               "catalogue number", Code.HYPOTHESIS_VALUE_CONFLICT: "face value", Code.THEME_EXCLUDED:
               "a design you ruled out", Code.THEME_NOT_FOUND: "what is shown"}


def claim_check(ranked: Ranked) -> tuple[list[str], list[str]]:
    """(confirmed, contradicted) attributes of a ranked record, as coarse names for the card."""
    conflicts = list(dict.fromkeys(CONTRADICTS[c] for c in ranked.evidence if c in CONTRADICTS))
    checked = [n for n in dict.fromkeys(CONFIRMS[c] for c in ranked.evidence if c in CONFIRMS) if n not in conflicts]
    return checked, conflicts


def match_info(ranked: Ranked) -> MatchInfo:
    """The transient evaluation, kept with the record in short-term memory."""
    return MatchInfo(score=round(ranked.total, 2), matched_sides=[], side_mismatch=Code.SIDE_MISMATCH in ranked.evidence,
                     evidence=[str(c) for c in ranked.evidence], confidence=ranked.confidence)
