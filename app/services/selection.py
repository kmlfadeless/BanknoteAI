"""Which listed items the customer means when they pick one by its details instead of its number ("the 1000 yen one").

Local comparison of facts a list really shows: the country, the face value, the currency and the years, from the catalog
record while it is in short-term memory, else from our own identification. What is shown on an item is not compared: most
summaries have no design, so an item without that evidence could be the one meant just as well.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.agent import countries
from app.agent.catalog import issuer_codes, words, years_overlap
from app.agent.schemas import CriteriaUpdate, ItemDetails, ResultRef, SearchCriteria
from app.agent.state import ReadState
from app.agent.state_view import analysis_of, criteria_of, shown
from app.domain.denomination import amount_only, item_value, names_meet, same_unit, stated_value, unit_of, unit_of_record
from app.domain.objective import SearchObjective
from app.services import dialogue
from app.services.search_results import allowed_issuers

COMPARED = ("country", "denomination", "currency", "period")


@dataclass
class Listed:
    """The compared facts of one listed item; empty: not known, which never rules it out."""

    codes: set[str]
    value: float | None
    unit: str | None
    aliases: tuple[str, ...]
    names: set[str]  # words of its title and currency
    years: str


def listed(ref: ResultRef, item: ItemDetails | None) -> Listed:
    ours = ref.identification
    aliases = tuple(ours.unit_aliases) if ours else ()
    if item is not None:
        return Listed(issuer_codes(item), item_value(item.denomination, item.title, countries.long_scale(item.country)),
                      unit_of_record(item.denomination, item.title), aliases,
                      words(f"{item.currency} {item.title}"), item.years)
    if ours is None:
        return Listed(set(), None, None, (), set(), "")
    years = "-".join(str(y) for y in (ours.year_from, ours.year_to) if y)
    return Listed(set(countries.find_places(ours.country).countries), item_value(ours.denomination, ours.title),
                  ours.unit or unit_of(ours.denomination), aliases,
                  words(f"{ours.currency or ''} {ours.title}"), years)


def _verdict(field: str, one: Listed, wanted: SearchCriteria, before: bool) -> bool | None:
    """Does the item have the wanted value of this field? None: not known of it.
    before: a fact of the search the list came from, read as widely as the search read it (a "Russian" note may be
    Soviet); a detail that picks one item of the list is read as it was said."""
    if field == "country":
        if not (one.codes and wanted.countries):
            return None
        places = allowed_issuers(wanted) | set(wanted.related_countries) if before else set(wanted.countries)
        return bool(one.codes & places) or countries.may_be_one_place(one.codes, wanted.countries)
    if field == "period":
        return years_overlap(one.years, wanted.year_from, wanted.year_to)
    if field == "denomination":
        return None if one.value is None else one.value == stated_value(wanted.denomination) \
            and same_unit(unit_of(wanted.denomination), one.unit, one.aliases, record=True) is not False
    return names_meet(words(wanted.currency or ""), one.names) \
        or same_unit(wanted.currency, one.unit, one.aliases, record=True)


def one_currency(criteria: SearchCriteria, update: CriteriaUpdate | None) -> SearchCriteria:
    """"The 100 Mark one", then "the Kronen one" (or the other way round): the currency is corrected, the amount is not.
    The replaced name goes from the field it is still in; else a later detail could choose an item of either."""
    stated, unit = dialogue.stated_fields(update or CriteriaUpdate()), unit_of(criteria.denomination)
    if not (unit and criteria.currency) or {"denomination", "currency"} <= stated \
            or names_meet(words(unit), words(criteria.currency)) or same_unit(unit, criteria.currency):
        return criteria
    if "currency" in stated:
        return criteria.model_copy(update={"denomination": amount_only(criteria.denomination)})
    return criteria.model_copy(update={"currency": None}) if "denomination" in stated else criteria


def _known(criteria: SearchCriteria, objective: SearchObjective) -> set[str]:
    """The compared fields the search requires a value for."""
    known = {f for f in COMPARED if dialogue.has_value(criteria, objective, f)} - set(objective.soft_fields())
    if stated_value(criteria.denomination) is None:
        known.discard("denomination")
    if not (criteria.year_from or criteria.year_to):
        known.discard("period")
    if not criteria.countries:
        known.discard("country")
    return known


@dataclass
class Choice:
    """What a message that picks by details leaves of the list.
    numbers: the items that fit it and everything required before. certain: a single one is known to fit, not only the
    one we know too little of to rule out. When none fits both, `latest` fit this message alone, but contradict the
    earlier facts `disputed`, which the items `earlier` fit: nothing is chosen then."""

    numbers: list[int]
    certain: bool = True
    stated: list[str] = field(default_factory=list)
    disputed: list[str] = field(default_factory=list)
    latest: list[int] = field(default_factory=list)
    earlier: list[int] = field(default_factory=list)

    @property
    def none_fits(self) -> bool:
        return not self.numbers and not self.latest


def described(items: dict[int, tuple[ResultRef, ItemDetails | None]], update: CriteriaUpdate | None,
              criteria: SearchCriteria, objective: SearchObjective) -> Choice | None:
    """The listed items this message may mean. None: it states nothing that can be compared.
    criteria, objective: with this message already applied, so a detail it corrects has only its new value."""
    criteria = one_currency(criteria, update)
    known = _known(criteria, objective)
    stated = known & dialogue.stated_fields(update or CriteriaUpdate())
    if not stated:
        return None
    kept = known - stated - ({"period"} if criteria.approximate_years else set())
    facts = {number: listed(ref, item) for number, (ref, item) in items.items()}
    now = {n: {f: _verdict(f, one, criteria, before=False) for f in stated} for n, one in facts.items()}
    before = {n: {f: _verdict(f, one, criteria, before=True) for f in kept} for n, one in facts.items()}
    latest = [n for n in facts if False not in now[n].values()]
    against = {f for n in latest for f, fits in before[n].items() if fits is False}
    fitting = [n for n in latest if False not in before[n].values()]
    names = [f for f in COMPARED if f in stated]
    if fitting or not latest:
        certain = len(fitting) != 1 or None not in [*now[fitting[0]].values(),
                                                    *(before[fitting[0]][f] for f in against)]
        return Choice(fitting, certain, names)
    disputed = [f for f in COMPARED if f in against]
    earlier = [n for n in facts if all(before[n][f] is not False for f in disputed)]
    return Choice([], True, names, disputed, latest, earlier)


def on_the_list(deps, state: ReadState, chat_id: str) -> Choice | None:
    """`described` for the list on screen and the message just read (state: with its details already applied)."""
    items = {n: (ref, deps.memory.get(chat_id, ref.catalog_key) if ref.catalog_key else None)
             for n, ref in shown(state).items()}
    return described(items, analysis_of(state).criteria_update, criteria_of(state), dialogue.objective_of(state))


def overruled(conflict: list[str], update: CriteriaUpdate | None, changed: list[str]) -> list[str]:
    """After "number 3 is from 2010, but not 1000 yen": the customer repeats one of the two ("the 2010 one"), so the other
    was wrong. conflict: the fields asked about; changed: the fields this message gave a new value, which answers the
    question by itself."""
    repeated = set(conflict) & dialogue.stated_fields(update or CriteriaUpdate())
    if not repeated or set(conflict) & set(changed):
        return []
    return [f for f in conflict if f not in repeated]
