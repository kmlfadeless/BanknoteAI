"""Data models shared by the graph, the tools and the catalog.

Two kinds of data, kept apart because of Numista's terms of use (docs/agent-graph.md, "Numista data"):

* Our own data, which may be saved (graph state, database, traces) and sent to the LLM provider: what the customer
  said (`SearchCriteria`), the LLM's own identification (`Identification`), and references to catalog items
  (`ResultRef`, `FoundItem`), saved with their Numista ID and link; the ID and link are never sent to a model (D27).
* Numista data (`ItemSummary`, `ItemDetails`): only in the short-term memory of an active chat
  (app/agent/memory.py), shown to the customer with "Source: Numista · N#...", never saved; of it, only a result's
  title, years and Pick/KM number go to the ranking model (D27).
"""

from __future__ import annotations

from collections.abc import Collection

import hashlib
import math
import re
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Annotated, ClassVar, Literal, get_args

from pydantic import BaseModel, BeforeValidator, Field, model_validator
from pydantic.config import JsonDict
from pydantic.json_schema import SkipJsonSchema

from app.agent.periods import search_years
from app.domain.denomination import stated_value, unit_of

# A field the model must always answer ("" or [] when the message does not state it): an optional field was left
# out of short answers even when stated (e.g. "5 rubles" in a correction was dropped in repeated runs).
# compact_schema (app/agent/llm.py) turns the mark into "required"; an empty value counts as not given.
ALWAYS: JsonDict = {"x-always": True}


# --- Lenient reading of the model's numbers ----------------------------------------------------------------------
# Every structured answer (analysis, identification, overview) is read the same way: a face value given as a number
# (0.5, 0) is a value, a year given as text ("1980") is a year, an impossible year is unknown (None), a reversed
# range is turned round. Never a validation exception for a valid value.
FIRST_YEAR = 1500  # the same bound as app/agent/periods.py


def _as_text(value):
    """A face value given as a number stays a value: 0.5 -> "0.5", 0 -> "0" (zero is a value, not a missing one)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and math.isfinite(value):
        return str(int(value)) if value.is_integer() else format(Decimal(repr(value)), "f")  # 1e13, 0.00001
    return value


def _as_year(value):
    """A year: int, "1980", 1980.0; anything impossible (0, 3000, "the 80s" without digits) is None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        value = int(value) if value.is_integer() else None
    if isinstance(value, str):
        found = re.fullmatch(r"\s*(\d{4})\s*", value)
        value = int(found.group(1)) if found else None
    if isinstance(value, int) and FIRST_YEAR <= value <= date.today().year + 1:
        return value
    return None


def _as_numbers(values):
    """List numbers (3, "3", "#3", 3.0) as ints; anything else is left out."""
    out = []
    for value in values if isinstance(values, list) else []:
        if isinstance(value, str):
            found = re.search(r"\d+", value)
            value = int(found.group()) if found else None
        elif isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, int) and not isinstance(value, bool):
            out.append(value)
    return out


ValueText = Annotated[str | None, BeforeValidator(_as_text)]


def _at_most(count: int):
    """A list cut to `count` entries before validation: a model answer with a few too many is shortened, never
    refused. With max_length=count on the field, the JSON schema the model gets says maxItems too."""
    return BeforeValidator(lambda v: list(v)[:count] if isinstance(v, (list, tuple)) else v)
Year = Annotated[int | None, BeforeValidator(_as_year)]


class _YearRange(BaseModel):
    """A model with year_from / year_to: a reversed range is turned round."""

    @model_validator(mode="after")
    def _ordered_years(self):
        low, high = getattr(self, "year_from", None), getattr(self, "year_to", None)
        if low and high and low > high:
            self.__dict__["year_from"], self.__dict__["year_to"] = high, low
        return self

ItemKind = Literal["banknote", "coin"]
Method = Literal["description", "photo"]
# The side the customer *says* a feature is on. It may be wrong: the search matches features against both sides.
Side = Literal["obverse", "reverse", "unknown"]


# --- What the customer said (ours) ------------------------------------------------------------------------------
class SideDescription(BaseModel):
    """What the customer described on one side of the item."""

    claimed_side: Side = "unknown"
    features: list[str] = Field(default_factory=list, description="portraits, buildings, animals, symbols, ...")
    colors: list[str] = Field(default_factory=list)
    inscriptions: list[str] = Field(default_factory=list, description="text the customer could read")

    def is_empty(self) -> bool:
        return not (self.features or self.colors or self.inscriptions)


Era = Literal["current", "old", "unknown"]
FieldName = Literal["country", "denomination", "period", "theme", "colors", "currency", "catalog_number", "material"]
SearchModeName = Literal["identification", "thematic_search", "currency_overview", "catalog_lookup"]
# A list of field names; a name the model invents ("year") is left out, never a failed reading.
FieldNames = Annotated[list[FieldName], BeforeValidator(
    lambda v: [f for f in v if f in get_args(FieldName)] if isinstance(v, list) else [])]


class CriteriaUpdate(_YearRange):
    """New details from ONE customer message, as the LLM reads them. The place is kept in the customer's words:
    countries are resolved by local code (app/agent/countries.py), not by the LLM. The reading rules are in the
    analyzer's prompt (app/agent/prompts.py), not repeated here: every word of this schema is sent with each call."""

    place: str | None = Field(None, json_schema_extra=ALWAYS)
    denomination: ValueText = Field(None, json_schema_extra=ALWAYS)
    currency: str | None = None
    year_from: Year = None
    year_to: Year = None
    era: Era | None = None
    material: str | None = Field(None, description="silver, bimetallic, paper, polymer, ...")
    category: str | None = Field(None, description="a special kind of item, not an issuer or place: "
                                 "commemorative, Notgeld, military, souvenir, specimen, ...")
    sides: list[SideDescription] = Field(default_factory=list, json_schema_extra=ALWAYS)
    other: list[str] = Field(default_factory=list, description="size, shape, security features, ...")
    not_place: str | None = None
    bought_in: str | None = None
    catalog_number: str | None = Field(None, description="a Pick or KM number, e.g. 'P-222a'")
    unknown_fields: FieldNames = Field(default_factory=list)
    unrestricted_fields: FieldNames = Field(default_factory=list)
    uncertain_fields: FieldNames = Field(default_factory=list)
    preferred_fields: FieldNames = Field(default_factory=list)
    removed_features: list[str] = Field(default_factory=list)
    excluded_features: list[str] = Field(default_factory=list)
    answers_last_question: Literal["unknown", "unrestricted"] | None = None

    def states_something(self) -> bool:
        """Any detail at all: the always-answered fields come back "" or [] when the message states nothing."""
        return any(value not in (None, "", []) for value in self.model_dump().values())


def with_unit(value: str | None, earlier: str | None) -> str | None:
    """A corrected face value without a unit ("not 100, 50") keeps the unit the customer gave before ("100 rubles"
    -> "50 rubles"). A value with its own unit, or without an earlier unit, stays as it is."""
    if not value or not earlier or value == earlier or stated_value(value) is None or unit_of(value):
        return value
    unit = unit_of(earlier)
    return f"{value} {unit}" if unit else value


class SearchCriteria(BaseModel):
    """Everything known about the wanted item, collected over the whole dialogue."""

    countries: list[str] = Field(default_factory=list, description="country codes the customer named")
    related_countries: list[str] = Field(default_factory=list, description="predecessors / successors that fit")
    regions: list[str] = Field(default_factory=list, description="region keys, e.g. europe, balkans")
    place_text: str | None = Field(None, description="the place in the customer's words, if not resolved")
    # The place as the customer worded it, kept next to the resolved codes ("Tsarist Russia", "Austria-Hungary"):
    # the historical context a code loses. Context for our model only: never searched instead of the codes.
    place_words: str | None = None
    denomination: str | None = None
    currency: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    era: Era | None = None  # current / old / unknown (app/agent/periods.py)
    approximate_years: bool = False  # "around 1980", "the 70s": the years are a guess
    material: str | None = None
    category: str | None = None  # a special kind of item (commemorative, Notgeld, ...): neither issuer nor place
    sides: list[SideDescription] = Field(default_factory=list)
    other: list[str] = Field(default_factory=list)
    excluded_countries: list[str] = Field(default_factory=list, description="country codes the customer ruled out")
    bought_in: str | None = None  # where they got it: context only, never the place of issue
    catalog_number: str | None = None  # a Pick / KM number the customer gave (their observation, not verified)
    observations: list[dict] = Field(default_factory=list)  # no longer filled; kept so stored chats still load

    def merged(self, update: CriteriaUpdate | None, correction: bool = False) -> SearchCriteria:
        """New values win; fields the message leaves out keep their values; side descriptions and other details are
        collected, without duplicates. correction: the message corrects earlier details, so the colours it gives
        replace the earlier ones (a corrected colour is not a second colour). The place is set separately
        (`with_place`), from the local country finder."""
        if update is None:
            return self.model_copy(deep=True)
        data = self.model_dump()
        for name in ("denomination", "currency", "year_from", "year_to", "era", "material", "category", "bought_in",
                     "catalog_number"):
            value = getattr(update, name)
            if value not in (None, ""):
                data[name] = value
        data["denomination"] = with_unit(data["denomination"], self.denomination)
        sides = [SideDescription(**s) for s in data["sides"]]
        if correction and any(side.colors for side in update.sides):
            sides = [s.model_copy(update={"colors": []}) for s in sides]
            sides = [s for s in sides if not s.is_empty()]
        for side in update.sides:
            if not side.is_empty() and side not in sides:
                sides.append(side)
        data["sides"] = [s.model_dump() for s in sides]
        data["other"] = list(dict.fromkeys(data["other"] + update.other))
        return SearchCriteria(**data)

    def with_place(self, countries: list[str], related: list[str], regions: list[str],
                   place_text: str | None, place_words: str | None = None) -> SearchCriteria:
        """The place, replaced as a whole: codes, and the customer's own words for it (place_words: kept next to
        resolved codes; place_text: the words when nothing resolved)."""
        return self.model_copy(update={"countries": countries, "related_countries": related, "regions": regions,
                                       "place_text": place_text, "place_words": place_words})

    def with_period(self, year_from: int | None, year_to: int | None, era: Era | None,
                    approximate: bool) -> SearchCriteria:
        """A period read from the customer's words replaces the earlier one (years or era). An era alone keeps the
        earlier years only while they fit it: "modern" after "1950" is a correction, so the years go."""
        if year_from or year_to:
            return self.model_copy(update={"year_from": year_from, "year_to": year_to, "era": None,
                                           "approximate_years": approximate})
        if era == "unknown" and self.era == "old":  # "Old", then "I don't know the years": still old
            return self.model_copy()
        if era in ("current", "old") and (self.year_from or self.year_to):
            low, high = search_years(None, None, era)
            if low and high and not all(low <= y <= high for y in (self.year_from, self.year_to) if y):
                return self.model_copy(update={"era": era, "year_from": None, "year_to": None,
                                               "approximate_years": False})
        return self.model_copy(update={"era": era})

    def has_place(self) -> bool:
        return bool(self.countries or self.regions or self.place_text)

    def specificity(self) -> int:
        """Rough score of how narrow the search would be; compared with MIN_SPECIFICITY_TO_SEARCH."""
        score = 0
        score += 2 if self.countries else 1 if (self.regions or self.place_text) else 0
        score += 2 if self.denomination else 0
        score += 1 if self.currency else 0
        if self.year_from or self.year_to or self.era == "current":
            score += 1
            if self.year_from and self.year_to and self.year_to - self.year_from <= 10:
                score += 1
        score += min(2, sum(1 for s in self.sides if s.features or s.inscriptions))
        score += 1 if any(s.colors for s in self.sides) else 0
        score += 1 if self.material else 0
        return score

    def missing(self, settled: Collection[str] = ()) -> list[str]:
        """The most useful details that are still unknown, most important first. settled: fields (objective FIELDS)
        the customer said they do not know or that do not matter: never asked again. Place words that name no
        country we know ("Spitsbergen", read from the item) are a known place, not a missing one."""
        missing = []
        if not (self.countries or self.place_text) and "country" not in settled:
            missing.append("country" if not self.regions else "which country of the region")
        if not self.denomination and "denomination" not in settled:
            missing.append("denomination (face value)")
        if not (self.year_from or self.year_to or self.era in ("current", "unknown")) and "period" not in settled:
            missing.append("year or approximate period")
        if not any(s.features or s.inscriptions for s in self.sides) and "theme" not in settled:
            missing.append("what is shown on it (portrait, building, animal, ...)")
        if not any(s.colors for s in self.sides) and "colors" not in settled:
            missing.append("main colors")
        return missing


TurnIntent = Literal[
    "describe",  # describes the wanted item, answers a clarifying question, or adds details to search again
    "refine",  # adds or changes a detail of the current search
    "correct",  # corrects something said earlier ("actually, it is Belarusian")
    "relax_constraint",  # says a detail does not matter ("any denomination", "worldwide")
    "change_search_mode",  # changes the objective ("no, I am interested in such banknotes in general")
    "request_more_results",  # asks for more / other results
    "compare",  # compares listed items
    "overview",  # (older chats) a currency in general; the search mode now says this
    "select",  # picks item(s) by number or name (from the result list, or "which one do you mean?")
    "question",  # asks about the listed / chosen item(s)
    "reject",  # says the result is not the item they are looking for
    "new_search",  # wants a DIFFERENT item than the one being searched (needs a new chat)
    "finish",  # thanks, done
    "off_topic",  # anything not about finding a banknote or coin
    "not_english",  # not written in English (the app works in English only)
]


class InputAnalysis(BaseModel):
    """Structured reading of one customer message (one LLM call per turn)."""

    intent: TurnIntent
    criteria_update: CriteriaUpdate | None = Field(None, json_schema_extra=ALWAYS)
    selected_numbers: Annotated[list[int], BeforeValidator(_as_numbers)] = Field(default_factory=list)
    refers_to_all: bool = False
    mentions_defect: bool = False
    search_mode: SearchModeName | None = None


class FirstDescription(_YearRange):
    """The compact reading of a first description (no list on screen, no open question, nothing known yet): no
    dialogue intents, result selection or comparison. The rules are in the prompt, not repeated here."""

    intent: Literal["describe", "not_english", "off_topic"] = "describe"
    search_mode: SearchModeName | None = None
    place: str | None = Field(None, json_schema_extra=ALWAYS)
    not_place: str | None = None
    bought_in: str | None = None
    denomination: ValueText = Field(None, description="digits and unit, e.g. \"1000000 Mark\"",
                                    json_schema_extra=ALWAYS)
    currency: str | None = None
    year_from: Year = None
    year_to: Year = None
    era: Era | None = None
    # Always answered ("" / [] when absent): a fast first reading otherwise skips the physical trait a discovery
    # search is about ("polymer notes", "unusual shapes").
    material: str | None = Field(None, description="paper, polymer, silver, ...", json_schema_extra=ALWAYS)
    category: str | None = None
    catalog_number: str | None = None
    sides: list[SideDescription] = Field(default_factory=list, json_schema_extra=ALWAYS)
    other: list[str] = Field(default_factory=list, description="shape, size, ...", json_schema_extra=ALWAYS)
    excluded_features: list[str] = Field(default_factory=list)
    # Plain strings here (the names are in the prompt; an enum would be sent twice): checked in to_analysis.
    unknown_fields: list[str] = Field(default_factory=list)
    unrestricted_fields: list[str] = Field(default_factory=list)
    uncertain_fields: list[str] = Field(default_factory=list)
    preferred_fields: list[str] = Field(default_factory=list)
    mentions_defect: bool = False

    def to_analysis(self) -> InputAnalysis:
        details = self.model_dump(exclude={"intent", "search_mode", "mentions_defect"})
        for name in ("unknown_fields", "unrestricted_fields", "uncertain_fields", "preferred_fields"):
            details[name] = [f for f in details[name] if f in get_args(FieldName)]
        return InputAnalysis(intent=self.intent, search_mode=self.search_mode, mentions_defect=self.mentions_defect,
                             criteria_update=CriteriaUpdate(**details))


# --- The LLM's own identification (ours: generated without any Numista data) ------------------------------------
class Identification(_YearRange):
    """What the LLM thinks the item is, from the customer's description and its own knowledge only."""

    title: str = Field(description='short name, e.g. "1 Ruble 1961, Soviet Union"')
    country: str
    denomination: ValueText = None
    currency: str | None = None
    year_from: Year = Field(None, description="first year of issue")
    year_to: Year = Field(None, description="last year of issue; the same as year_from for a single year; "
                                            "empty if it is still issued")
    pick: str | None = Field(None, description='Pick number of a banknote, e.g. "P-222"')
    km: str | None = Field(None, description='KM number of a coin, e.g. "KM#129"')
    unit: str | None = Field(None, description='the unit of the face value as printed, e.g. "kopek", "ruble", '
                             '"cent", "paise"; a smaller unit (kopeks) is never the main one (rubles)')
    unit_aliases: Annotated[list[str], BeforeValidator(lambda v: list(v)[:4] if isinstance(v, list) else [])] = Field(
                                    default_factory=list, max_length=4,
                                    description="other spellings of that same unit, e.g. ['kapeek', 'kapeyka']")
    description: str = Field(description="one short sentence")
    obverse: str | None = Field(None, description="what is on the front, a few words")
    reverse: str | None = Field(None, description="what is on the back, a few words")
    # model: our LLM's own knowledge (a hypothesis); reference: our sourced reference notes (app/knowledge)
    source: Literal["model", "reference"] = "model"
    # The photo reader's country when the item showed a more specific related issuer (`vision.issuer`): searched
    # only on "One more search" (`lookup.plan_searches`). Ours, never asked of the model.
    country_read: SkipJsonSchema[str | None] = None
    # The themes of the request our model says it shows, wanted or ruled out ("animals" for a lion), in the request's own
    # words (`ThematicIdentification`). Part of the hypothesis: never evidence from a catalog.
    claimed_themes: SkipJsonSchema[list[str]] = Field(default_factory=list)

    def years(self) -> str | None:
        """"1961", "1935-1957", or "since 1963" (no last year: still issued)."""
        if self.year_from and not self.year_to:
            return f"since {self.year_from}"
        if self.year_from and self.year_to != self.year_from:
            return f"{self.year_from}-{self.year_to}"
        return str(self.year_to) if self.year_to else None

    def last_year(self, this_year: int) -> int | None:
        """The last year of issue; this year for a series still issued."""
        return self.year_to or (this_year if self.year_from else None)


class ThematicIdentification(Identification):
    """A hypothesis of a search by theme: our model also says which of the themes it shows. A theme can be shown without
    being named (a lion for "animals", Marie Curie for "scientists"), which no list of ours could cover."""

    shows_themes: list[str] = Field(default_factory=list, description=(
        "every entry of `themes` this item shows, copied exactly; also when what is on it is a kind or an example of the "
        "theme (a lion shows 'animals', a portrait of Marie Curie shows 'scientists')"), json_schema_extra=ALWAYS)
    shows_excluded: list[str] = Field(default_factory=list, description=(
        "every entry of `excluded_themes` anything on this item shows, copied exactly, judged the same way (an owl shows "
        "'birds'); [] if none"), json_schema_extra=ALWAYS)

    def claims(self, themes: list[str]) -> Identification:
        """The plain hypothesis, with its claims about the themes that were asked for (and no others)."""
        said = {" ".join(t.casefold().split()) for t in (*self.shows_themes, *self.shows_excluded)}
        return Identification(**self.model_dump(include=set(Identification.model_fields)) | {
            "source": "model", "claimed_themes": [t for t in themes if " ".join(t.casefold().split()) in said]})


class NoteName(_YearRange):
    """One banknote / coin of a currency, from our LLM's own knowledge: names the catalog items it agrees with
    (local comparison), so the saved Found list has a name of our own, never Numista's title."""

    title: str = Field(description='short name with value and year, e.g. "100 Karbovantsiv 1992"')
    denomination: Annotated[str, BeforeValidator(_as_text)] = Field(
        description='face value as printed, e.g. "100 Karbovantsiv"')
    year_from: Year = Field(None, description="first year of issue (the year printed on it)")
    year_to: Year = Field(None, description="last year of issue; the same as year_from for a single year")
    pick: str | None = Field(None, description='Pick number of a banknote, e.g. "P-108"')
    km: str | None = Field(None, description='KM number of a coin, e.g. "KM#7"')


class _Currency(_YearRange):
    """One currency, from our LLM's own knowledge: where and when it was used, and how catalogs name it (to keep only its
    items from the country's list)."""

    country: str = Field(description="the issuing country's usual English name")
    currency: str = Field(description="the currency's English name, e.g. 'Karbovanets'")
    catalog_words: Annotated[list[str], _at_most(8)] = Field(default_factory=list, max_length=8,
                                                             description="the currency's name as catalog titles "
                                     "write it, singular and plural forms, e.g. ['Karbovanets', 'Karbovantsi', "
                                     "'Karbovantsiv']")
    year_from: Year = Field(None, description="first year its banknotes or coins were issued")
    year_to: Year = Field(None, description="last year they were issued; empty if still issued")

    def names(self) -> list[str]:
        return [*self.catalog_words, self.currency]


class FurtherCurrency(_Currency):
    # Always asked for: without its names and years the currency could be listed, but its items never found.
    catalog_words: Annotated[list[str], _at_most(8)] = Field(
        default_factory=list, max_length=8, description="its name as catalog titles write it, singular and plural forms",
        json_schema_extra=ALWAYS)
    year_from: Year = Field(None, description="first year its banknotes or coins were issued", json_schema_extra=ALWAYS)
    year_to: Year = Field(None, description="last year they were issued; 0 if still issued", json_schema_extra=ALWAYS)
    notes: Annotated[list[NoteName], _at_most(4)] = Field(default_factory=list, max_length=4,
                                                          description="its best known ones, lowest first, at most 4")


class CurrencyOverview(_Currency):
    """The currency the customer asks about; with `others`, the answer to a question about several of them."""

    notes: Annotated[list[NoteName], _at_most(12)] = Field(default_factory=list, max_length=12,
                                                           description="one per face value, lowest first, at most 12")
    # Required (the live model left the optional field out, and a history became an overview of one currency).
    others: Annotated[list[FurtherCurrency], _at_most(5)] = Field(default_factory=list, max_length=5, description=(
        "decide by `question`. It asks about several currencies or how the money changed over time ('which currencies has "
        "X used', 'before and after the reform', 'from the A to the B'): every other currency it covers, transitional ones "
        "too, each with its own years; the notes stay few. It asks about one currency, or a country's money in general: "
        "[]"), json_schema_extra=ALWAYS)

    def currencies(self) -> list[CurrencyOverview | FurtherCurrency]:
        """Every currency of the answer in the order they were used, each once: the same name is another currency only in
        years of its own (the Belarusian ruble before and after 2016)."""
        def span(c: _Currency) -> tuple[int, int]:
            return c.year_from or c.year_to or 0, c.year_to or 9999

        found: list[CurrencyOverview | FurtherCurrency] = [self]
        for one in self.others:
            first, last = span(one)
            if not any(one.currency.casefold() == c.currency.casefold() and one.country.casefold() == c.country.casefold()
                       and first < span(c)[1] and span(c)[0] < last for c in found):
                found.append(one)
        return sorted(found, key=span)

    @property
    def is_history(self) -> bool:
        return len(self.currencies()) > 1

    def identifications(self) -> list[Identification]:
        """The notes as identifications, for the local comparison with catalog items."""
        return [Identification(title=n.title, country=c.country, denomination=n.denomination,
                               currency=c.currency, year_from=n.year_from, year_to=n.year_to or n.year_from,
                               pick=n.pick, km=n.km, description="") for c in self.currencies() for n in c.notes]


class Identifications(BaseModel):
    items: Annotated[list[Identification], _at_most(5)] = Field(default_factory=list, max_length=5,
                                                                description="most likely first, at most 5")


class ThematicIdentifications(BaseModel):
    items: Annotated[list[ThematicIdentification], _at_most(5)] = Field(default_factory=list, max_length=5,
                                                                        description="most relevant first, at most 5")


# --- References to catalog items (ours: Numista IDs, our scores, our LLM's identification) ----------------------
# Where an open-licence picture comes from: its name on the page ("" = Wikimedia Commons, also in older rows).
# "openverse" and "europeana": only pictures saved while those sources were still used, so those rows still load
# and keep their credit.
PICTURE_SOURCES = {"": "Wikimedia Commons", "smithsonian": "Smithsonian Open Access", "europeana": "Europeana",
                   "openverse": "Openverse"}


class Picture(BaseModel):
    """An open-licence picture (Wikimedia Commons, or a fallback source: app/integrations/open_sources.py): may be
    saved, shown with its author, licence and source. Never Numista's pictures (those live only in the short-term
    memory)."""

    file: str  # "File:Zimbabwe $10 billion 2008 Obverse.jpg"; another source: the record's title
    image: str  # a thumbnail link (upload.wikimedia.org, or the source's own)
    page: str  # the file's (record's) page: author, licence, full size
    author: str = ""
    licence: str = ""
    side: Literal["obverse", "reverse", ""] = ""
    source: Literal["", "smithsonian", "europeana", "openverse"] = ""  # "": Commons; europeana, openverse: legacy
    # Compared with the catalog's own picture (in memory only): verified (looks alike), unverified (could not be
    # compared). Rejected ones (look different) are never shown or saved.
    check: Literal["verified", "unverified", ""] = ""

    @property
    def source_name(self) -> str:
        return PICTURE_SOURCES.get(self.source, "Wikimedia Commons")


class OpenSourceFact(BaseModel):
    """A museum record that shows the item (Smithsonian Open Access): its link and its open (CC0) facts. Saved with
    the result. Never Numista's data: only what that museum's record says."""

    source: Literal["Smithsonian", "Europeana"]  # "Europeana": records saved while it was a source (still shown)
    url: str  # the record's public page
    licence: str = "CC0"  # of the metadata
    title: str = ""  # the record's own title
    years: str = ""
    material: str = ""
    dimensions: str = ""
    notes: str = ""

    # The facts one record may add to another's.
    FIELDS: ClassVar[tuple[str, ...]] = ("years", "material", "dimensions", "notes")

    def missing(self) -> set[str]:
        return {name for name in self.FIELDS if not getattr(self, name)}


def ai_id(identification: Identification) -> str:
    """The stable internal identity of an AI suggestion: from everything it claims (country, value, unit, years,
    catalogue numbers, title), never from a catalog. The same claim in a later list keeps the same id; two items
    that share a title but differ in any of these are two suggestions, never merged."""
    claim = "|".join(" ".join(str(v or "").casefold().split()) for v in (
        identification.country, identification.denomination, identification.year_from, identification.year_to,
        identification.title, identification.unit or identification.currency, identification.pick,
        identification.km))
    return "ai-" + hashlib.sha256(claim.encode()).hexdigest()[:12]


class ResultRef(BaseModel):
    """One search result as the graph state keeps it: no Numista data, only its ID and our own data.

    Two sources share this one reference (and one card layout):
    * source "catalog": a catalog record (id "numista-12345"), possibly linked to one of our hypotheses;
    * source "ai": one of our model's hypotheses, shown as a result in its own right (id `ai_id`, stable). It has
      no N# and no link until the customer checks it in the catalog (`catalog_check`): then `catalog_item` names
      the record it was matched to; its id and list number stay the same.
    Catalog-derived evidence and scores are NOT here (they stay with the record in short-term memory); older saved
    references that still carry them load fine (unknown fields are ignored)."""

    id: str  # internal identity: "numista-12345", or "ai-…" for an AI suggestion
    number: int  # position in the list shown to the customer
    kind: ItemKind
    numista_id: str = ""  # "N#12345": shown with every catalog result; "" for an AI suggestion not matched yet
    url: str | None = None  # built from the ID; never for an AI suggestion without a catalog match
    source: Literal["catalog", "ai"] = "catalog"
    catalog_item: str = ""  # the matched catalog record (short-term memory key) of a checked AI suggestion
    catalog_check: Literal["", "matched", "not_found"] = ""  # the customer's explicit check of an AI suggestion
    # What the catalog record confirms / contradicts of the linked claim (our coarse field names, no catalog text).
    checked: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    # Our model's hypothesis this result agrees with: a HYPOTHESIS, never a verified identification.
    identification: Identification | None = None
    found_by: str = ""  # "catalogue number", "country and years", "description", "currency overview"
    confidence: str = ""  # strong | tentative | weak: coarse control state only
    # Coarse, our own statuses (app/domain/ranking.py): what was and was not checked.
    verification: str = ""  # verified | partially_verified | unverified | contradicted
    theme_status: str = ""  # verified | hypothesis | unverified | not_required
    shared_hypothesis: int = 0  # how many listed records share this hypothesis (0/1: none)
    revision: int = 0  # the published list this reference belongs to (stale list actions are refused)
    pictures: list[Picture] = Field(default_factory=list)  # open licence (app/services/enrichment.py)
    # Museum records that show the item (Smithsonian; Europeana in rows saved earlier): our saved data.
    open_sources: list[OpenSourceFact] = Field(default_factory=list)
    # Rejected earlier in this chat, shown again because the customer since corrected these fields (said so).
    reconsidered: list[str] = Field(default_factory=list)
    # The ranking step's reasons for this result's place (app/agent/ranking_agent.REASONS codes, checked by the server).
    ai_reasons: list[str] = Field(default_factory=list)

    @property
    def catalog_key(self) -> str:
        """The catalog record behind this result ("" for an AI suggestion without a match)."""
        return self.catalog_item or (self.id if self.source == "catalog" else "")

    @property
    def ai_only(self) -> bool:
        """An AI suggestion with no catalog record behind it."""
        return not self.catalog_key


class FoundItem(BaseModel):
    """One item of the customer's Found list (saved): the Numista ID and link, and only LLM-generated texts."""

    numista_id: str  # "" for an AI suggestion that has no catalog match
    url: str | None = None
    item_id: str = ""  # our stable identity of the result (also for AI suggestions)
    status: str = ""  # "AI suggestion, not verified in the catalog", ...: saved with it, never upgraded by saving
    # From our model's hypothesis (provenance below); None: only the N# is shown. Never verified by saving,
    # reloading or selecting it.
    title: str | None = None
    title_source: Literal["ai_hypothesis", ""] = ""
    years: str | None = None
    description: str | None = None
    pictures: list[Picture] = Field(default_factory=list)  # open licence only; none: "No image"
    open_sources: list[OpenSourceFact] = Field(default_factory=list)  # museum records (never Numista's data)


class FoundEntry(BaseModel):
    """One point of the customer's "Found" list: the chosen item(s), or the candidates if none was chosen."""

    chat_id: str
    user_id: str
    kind: ItemKind
    exact: bool
    items: list[FoundItem]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    title: str | None = None  # the chat's name (the customer's first description)
    chat_deleted: bool = False  # the chat was deleted, its items kept here
    total_items: int = 0  # all of the chat's items in Found (a page of the list may show only some of them)


# --- Numista data (short-term memory only) ----------------------------------------------------------------------
class CatalogIds(BaseModel):
    """Catalog numbers that identify an item type (a serial number identifies one single note, not the type)."""

    numista: str | None = Field(None, description="Numista ID: banknotes and coins")
    pick: str | None = Field(None, description="Pick number (Standard Catalog of World Paper Money): banknotes")
    krause: str | None = Field(None, description="KM number (Standard Catalog of World Coins): coins")
    others: list[str] = Field(default_factory=list, description='other catalogues, e.g. "Schön 2"')


class MatchInfo(BaseModel):
    """How a catalog item matches the customer's description (computed locally; transient: short-term memory)."""

    score: float = 0.0
    matched_sides: list[Literal["obverse", "reverse"]] = Field(default_factory=list)
    side_mismatch: bool = False  # the customer put a feature on one side, but it is on the other one
    evidence: list[str] = Field(default_factory=list)  # app/domain/ranking.Code values
    confidence: str = ""  # strong | tentative | weak


class ItemSummary(BaseModel):
    id: str
    kind: ItemKind
    title: str
    country: str
    years: str
    catalog_ids: CatalogIds = Field(default_factory=CatalogIds)
    match: MatchInfo = Field(default_factory=MatchInfo)
    # summary: from a lookup (no sides, no verified numbers); full: the item's own record ("More details").
    record: Literal["summary", "full"] = "full"
    requested_number: str | None = None  # the number a lookup ASKED for: never a fact about the item


class ItemDetails(ItemSummary):
    """A catalog item as Numista describes it."""

    denomination: str
    currency: str
    mintage: str | None = Field(None, description="number printed (banknotes) or minted (coins), per year if known")
    short_description: str
    obverse: str
    reverse: str
    material: str | None = None
    dimensions: str | None = None
    image_urls: list[str] = Field(default_factory=list)
    source_url: str | None = None
    more: list[list[str]] = Field(default_factory=list)  # [label, value]: "More details" on the card
