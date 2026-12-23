"""New evidence about the item the kept results were found for: one merge for every answer to the review step's
question, a photo of the other side or the customer's typed answer, so that a fact only the answer shows (e.g. the
year on the back) reaches ranking, history and the shop search.

The answer's facts become a claim about the item (the photo reading as it is, or `text_claim` for a typed answer)
and are merged into the held
hypotheses (`merge`), with one precedence rule:
- compatible evidence (a fact the hypothesis lacks, or years inside its range) is added;
- a reading of our model (a photo) never replaces a fact already established;
- a field the customer is unsure of (or approximate years) is not applied;
- the customer's certain statement, an explicit correction included, replaces our model's inference, as it does in
  the search criteria (the customer's newest words win there too);
- another face value or country is another item (`continues`): it is searched anew, never merged.
Plain code, no model call; only our own hypotheses and the customer's validated facts are used.
"""

from __future__ import annotations

import re

from app.agent import countries
from app.agent.schemas import CriteriaUpdate, Identification, SearchCriteria
from app.domain.denomination import same_unit, stated_value, unit_of

PHOTO_DESCRIPTION, PHOTOS_DESCRIPTION = "Read from the customer's photo.", "Read from the customer's photos."
FACTS = ("country", "denomination", "currency", "unit", "pick", "km", "obverse", "reverse", "country_read")


def _places(country: str | None) -> set[str]:
    return set(countries.find_places(country).countries) if country else set()


def compatible(value_a: str | None, country_a: str | None, value_b: str | None, country_b: str | None) -> bool:
    """One item unless the two clearly disagree: another face value (50 kopeks are not 50 rubles) or another country. A place that is no country
    we know (an organization, a local use area) does not disagree with a country: it may be where an item of that country
    was used (unknown, not a conflict). Nor does a territory with a country whose money was used there."""
    amount_a, amount_b = stated_value(value_a), stated_value(value_b)
    if amount_a is not None and amount_b is not None and amount_a != amount_b:
        return False
    if same_unit(unit_of(value_a), unit_of(value_b)) is False:
        return False
    places_a, places_b = _places(country_a), _places(country_b)
    if places_a and places_b:
        return countries.may_be_one_place(places_a, places_b)
    if (country_a and not places_a) or (country_b and not places_b):
        return True
    return not (country_a and country_b and country_a.lower() != country_b.lower())


def keep_specific(earlier: list[Identification], found: list[Identification]) -> list[Identification]:
    """New hypotheses from a photo, with the earlier ones of the same item kept: an earlier hypothesis that agrees
    with the new reading (another side, a typed detail) is kept first, completed with the new facts, so a broader
    reading ("25 Rubles 1993, Russia") does not replace a more specific one ("25 Rubles 1993, Spitsbergen
    (Arktikugol)"). Our sourced reference notes are not hypotheses of this kind. No model call."""
    kept = [combine(old, found[0]) for old in still_held(earlier, found)]
    return [*kept, *(n for n in found if all(n.title != k.title for k in kept))]


def still_held(earlier: list[Identification], found: list[Identification]) -> list[Identification]:
    """The earlier hypotheses (ours, not reference notes) a new photo reading continues: same face value and country
    (an unresolved place does not disagree) and, when both state years, overlapping years. Another face value,
    country or issue period is another item: its hypothesis is dropped."""
    if not found:
        return []
    new = found[0]

    def years_agree(old: Identification) -> bool:
        ours, theirs = _years(old), _years(new)
        return not (ours and theirs and (theirs[1] < ours[0] or theirs[0] > ours[1]))
    return [old for old in earlier if old.source != "reference" and same_claim(old, new) and years_agree(old)]


def same_claim(a: Identification, b: Identification) -> bool:
    def value(one: Identification) -> str | None:  # "5" and its unit apart: "5 ruble"
        known = one.denomination and one.unit and unit_of(one.denomination) is None
        return f"{one.denomination} {one.unit}" if known else one.denomination
    return compatible(value(a), a.country, value(b), b.country)


def continues(held: list[dict] | None, seen: list[dict] | None, by_years: bool = False) -> bool:
    """Whether the kept results still answer: every claim of the answer agrees with one held hypothesis (same face
    value and country). by_years (the customer's typed years): also within that hypothesis's years, since the kept
    results were looked up for them; a correction to other years needs a new lookup. Nothing to compare: yes."""
    if not held or not seen:
        return True
    kept = [Identification.model_validate(h) for h in held]

    def agrees(k: Identification, s: Identification) -> bool:
        if not same_claim(k, s):
            return False
        ours, theirs = _years(k), _years(s)
        return not (by_years and ours and theirs and (theirs[1] < ours[0] or theirs[0] > ours[1]))
    return all(any(agrees(k, Identification.model_validate(s)) for k in kept) for s in seen)


def _years(one: Identification) -> tuple[int, int] | None:
    if one.year_from is None and one.year_to is None:
        return None
    low = one.year_from or one.year_to
    return low, one.year_to or low


def combine(held: Identification, seen: Identification, replace: frozenset[str] = frozenset()) -> Identification:
    """`held` with the facts of `seen` (`same_claim` checked first): a missing fact is added, years inside the held
    range narrow it, and a conflicting fact replaces the held one only when named in `replace` (the customer's
    certain statement; "years" for the period). The name follows the years."""
    update = {}
    for name in FACTS:
        new, old = getattr(seen, name), getattr(held, name)
        if new in (None, "") or new == old:
            continue
        if old in (None, "") or name in replace:
            update[name] = new
    ours, theirs = _years(held), _years(seen)
    if theirs and theirs != ours and (ours is None or "years" in replace
                                      or (ours[0] <= theirs[0] and theirs[1] <= ours[1])):
        update |= {"year_from": theirs[0], "year_to": theirs[1], "title": seen.title or held.title}
    aliases = list(dict.fromkeys([*held.unit_aliases, *seen.unit_aliases]))[:4]
    if aliases != held.unit_aliases:
        update["unit_aliases"] = aliases
    if update and held.description == seen.description == PHOTO_DESCRIPTION:
        update["description"] = PHOTOS_DESCRIPTION
    return held.model_copy(update=update)


def _changes(before: Identification, after: Identification) -> tuple[list[str], list[str]]:
    added, replaced = [], []
    for name in (*FACTS, "year_from"):
        old, new = getattr(before, name), getattr(after, name)
        label = "years" if name == "year_from" else name
        if name == "year_from":
            old, new = _years(before), _years(after)
        if new == old or new in (None, ""):
            continue
        (added if old in (None, "") else replaced).append(label)
    return added, replaced


def merge(held: list[dict], seen: list[Identification], replace: frozenset[str] = frozenset()) -> tuple[list[dict], dict]:
    """The held hypotheses with the answer's claims (each held one with the first claim of the same item). Also a
    record for the developer log: field names only, never values."""
    out, added, replaced = [], set(), set()
    for one in (Identification.model_validate(h) for h in held):
        same = next((s for s in seen if same_claim(one, s)), None)
        new = combine(one, same, replace) if same is not None else one
        more, other = _changes(one, new)
        added |= set(more)
        replaced |= set(other)
        out.append(new.model_dump())
    return out, {"added": sorted(added), "replaced": sorted(replaced)}


# --- Photos and words of one message ------------------------------------------------------------------------------
def contradicts(said: CriteriaUpdate, seen: Identification) -> bool:
    """Do the customer's words sent with a photo name another item than the photo shows: another face value or country,
    or a country they rule out? Not where they are unsure: then the photo settles it."""
    unsure = {*said.uncertain_fields, *said.unknown_fields}
    theirs = _places(seen.country)
    if said.not_place and _places(said.not_place) & theirs:
        return True
    if "denomination" not in unsure and not compatible(said.denomination, None, seen.denomination, None):
        return True
    return "country" not in unsure and not compatible(None, said.place, None, seen.country) \
        and not countries.one_place_by_two_names(_places(said.place), theirs)


def overruled(said: CriteriaUpdate, seen: Identification) -> bool:
    """The item may be the one described, but the words correct its country or years ("Soviet", where the photo was read
    as Russian): what the photo shows stays, our hypothesis of what it is does not."""
    ours, theirs = _places(said.place), _places(seen.country)
    other_country = "country" not in said.uncertain_fields and bool(ours and theirs) and not ours & theirs \
        and not countries.more_exact(theirs, ours)
    return other_country or years_differ(said, seen)


def years_differ(said: CriteriaUpdate, seen: Identification) -> bool:
    """The customer's years, stated as certain, and the photo's have none in common."""
    ours, theirs = _said_years(said), _years(seen)
    return bool(ours and theirs and "period" not in said.uncertain_fields
                and (theirs[1] < ours[0] or theirs[0] > ours[1]))


def _said_years(said: CriteriaUpdate) -> tuple[int, int] | None:
    low, high = said.year_from or said.year_to, said.year_to or said.year_from
    return (low, high) if low and high else None


def with_photo(said: CriteriaUpdate, seen: CriteriaUpdate) -> CriteriaUpdate:
    """One set of facts from the customer's words and the photos sent with them (`contradicts` checked first). The words
    count where both state a fact; the photo adds what the words leave out, settles what the customer is unsure of, and
    may be more exact: the unit of a bare number, the year within their period, the former state for today's country."""
    unsure = {*said.uncertain_fields, *said.unknown_fields}
    ours, theirs = _places(said.place), _places(seen.place)
    facts: dict = {"sides": [*said.sides, *seen.sides]}
    settled = set()
    if seen.place and (not said.place or "country" in unsure or (
            ours and not ours & theirs and countries.more_exact(theirs, ours))):
        facts["place"] = seen.place
        settled.add("country")
    bare = stated_value(said.denomination) is not None and unit_of(said.denomination) is None
    if seen.denomination and (not said.denomination or "denomination" in unsure or (
            bare and not said.currency and stated_value(said.denomination) == stated_value(seen.denomination))):
        facts["denomination"] = seen.denomination
        settled.add("denomination")
    if seen.currency and (not said.currency or "currency" in unsure):
        facts["currency"] = seen.currency
        settled.add("currency")
    ours, theirs = _said_years(said), _said_years(seen)
    if theirs and (not ours or "period" in unsure or (ours[0] <= theirs[0] and theirs[1] <= ours[1])):
        facts |= {"year_from": seen.year_from, "year_to": seen.year_to, "era": None}
        settled.add("period")
    return said.model_copy(update=facts | {
        name: [f for f in getattr(said, name) if f not in settled] for name in ("uncertain_fields", "unknown_fields")})


# --- The answer as a claim ---------------------------------------------------------------------------------------
def _with_year(title: str, year_from: int, year_to: int) -> str:
    """"10 Hryven, Ukraine" -> "10 Hryven 2013, Ukraine" (a name that already has a year is kept)."""
    if re.search(r"\b1[5-9]\d\d\b|\b20\d\d\b", title):
        return title
    years = str(year_from) if year_from == year_to else f"{year_from}-{year_to}"
    name, _, rest = title.partition(", ")
    return f"{name} {years}, {rest}" if rest else f"{title} {years}"


def text_claim(held: Identification, update: CriteriaUpdate, criteria: SearchCriteria,
               kind: str) -> tuple[Identification, frozenset[str], list[str]]:
    """The customer's typed answer as a claim about the held item: the facts it states, as validated in the search
    criteria (the country by our country finder, the years checked), and which of them replace our model's
    inference. Fields the customer is unsure of, and approximate years, are left out (returned by name)."""
    unsure = set(update.uncertain_fields)
    stated, ignored, facts = set(), [], {}

    def state(field: str, guard: str, value) -> None:
        if value in (None, ""):
            return
        if guard in unsure:
            ignored.append(field)
            return
        facts[field] = value
        stated.add(field)

    if update.place and len(criteria.countries) == 1:
        state("country", "country", countries.name_of(criteria.countries[0]))
    if update.denomination:
        state("denomination", "denomination", criteria.denomination)
    state("currency", "currency", update.currency)
    if update.catalog_number:
        state("pick" if kind == "banknote" else "km", "catalog_number", update.catalog_number)
    if (update.year_from or update.year_to) and criteria.year_from:
        if criteria.approximate_years or "period" in unsure:
            ignored.append("years")
        else:
            facts |= {"year_from": criteria.year_from, "year_to": criteria.year_to or criteria.year_from}
            stated.add("years")
    if "theme" not in unsure:  # what each side shows: added where the hypothesis says nothing
        for side in update.sides:
            if side.features and side.claimed_side in ("obverse", "reverse"):
                facts.setdefault(side.claimed_side, ", ".join(side.features[:3]))
    claim = held.model_copy(update=facts)
    if "year_from" in facts:
        claim = claim.model_copy(update={"title": _with_year(held.title, facts["year_from"], facts["year_to"])})
    return claim, frozenset(stated), ignored


def text_claims(held: list[dict], update: CriteriaUpdate, criteria: SearchCriteria, kind: str) -> list[dict]:
    """The typed answer's claim about each held hypothesis (for `continues`: another value or country is another
    item)."""
    return [text_claim(Identification.model_validate(h), update, criteria, kind)[0].model_dump() for h in held]


def merge_text(held: list[dict], update: CriteriaUpdate, criteria: SearchCriteria,
               kind: str) -> tuple[list[dict], dict]:
    """The held hypotheses with the customer's typed answer (`text_claim`, then `combine`)."""
    out, added, replaced, unsure = [], set(), set(), set()
    for one in held:
        claim, replace, ignored = text_claim(Identification.model_validate(one), update, criteria, kind)
        [new], record = merge([one], [claim], replace)
        out.append(new)
        added |= set(record["added"])
        replaced |= set(record["replaced"])
        unsure |= set(ignored)
    return out, {"source": "text", "added": sorted(added), "replaced": sorted(replaced), "uncertain": sorted(unsure)}


def merge_photos(held: list[dict], seen: list[dict]) -> tuple[list[dict], dict]:
    """The held hypotheses with a photo of the other side: our model's reading adds, never replaces."""
    out, record = merge(held, [Identification.model_validate(s) for s in seen])
    return out, {"source": "photo", **record}
