"""Which listed items the customer means when they pick one by its details instead of its number ("the 1000 yen one").

Local comparison of facts a list really shows: the country, the face value, the currency and the years, from the catalog
record while it is in short-term memory, else from our own identification. What is shown on an item is not compared: most
summaries have no design, so an item without that evidence could be the one meant just as well.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.agent import countries
from app.agent.catalog import issuer_codes, words, years_overlap
from app.agent.schemas import CriteriaUpdate, ItemDetails, ResultRef, SearchCriteria
from app.agent.state_view import analysis_of, criteria_of, shown
from app.domain.denomination import item_value, names_meet, same_unit, stated_value, unit_of, unit_of_record
from app.domain.objective import SearchObjective
from app.services import dialogue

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


def _fits(one: Listed, wanted: SearchCriteria, fields: set[str]) -> bool:
    if "country" in fields and one.codes and wanted.countries \
            and not countries.may_be_one_place(one.codes, wanted.countries):
        return False
    if "denomination" in fields and one.value is not None:
        if one.value != stated_value(wanted.denomination) \
                or same_unit(unit_of(wanted.denomination), one.unit, one.aliases, record=True) is False:
            return False
    if "currency" in fields and one.names and not names_meet(words(wanted.currency or ""), one.names) \
            and same_unit(wanted.currency, one.unit, one.aliases, record=True) is False:
        return False
    return "period" not in fields or years_overlap(one.years, wanted.year_from, wanted.year_to) is not False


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


def described(items: dict[int, tuple[ResultRef, ItemDetails | None]], update: CriteriaUpdate | None,
              criteria: SearchCriteria, objective: SearchObjective) -> list[int] | None:
    """The numbers of the listed items that fit what this message says of the one meant; of several, those that fit
    everything known so far, if any does. []: none fits. None: the message states nothing that can be compared.
    criteria, objective: with this message already applied."""
    known = _known(criteria, objective)
    fields = known & dialogue.stated_fields(update or CriteriaUpdate())
    if not fields:
        return None
    facts = {number: listed(ref, item) for number, (ref, item) in items.items()}
    fitting = [n for n, one in facts.items() if _fits(one, criteria, fields)]
    if len(fitting) > 1:
        fitting = [n for n in fitting if _fits(facts[n], criteria, known)] or fitting
    return fitting


def on_the_list(deps, state: dict, chat_id: str) -> list[int] | None:
    """`described` for the list on screen and the message just read (state: with its details already applied)."""
    items = {n: (ref, deps.memory.get(chat_id, ref.catalog_key) if ref.catalog_key else None)
             for n, ref in shown(state).items()}
    return described(items, analysis_of(state).criteria_update, criteria_of(state), dialogue.objective_of(state))
