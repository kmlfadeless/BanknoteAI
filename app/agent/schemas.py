"""Data models shared by the graph, the tools and the catalog.

Two kinds of data, kept apart because of Numista's terms of use (docs/agent-graph.md, "Numista data"):

* Our own data, which may be saved (graph state, database, traces) and sent to the LLM provider: what the customer
  said (`SearchCriteria`), the LLM's own identification (`Identification`), and references to catalog items by their
  Numista ID (`ResultRef`, `FoundItem`).
* Numista data (`ItemSummary`, `ItemDetails`): only in the short-term memory of an active chat
  (app/agent/memory.py), shown to the customer with "Source: Numista · N#...", never saved, never sent to the LLM.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, get_args

from pydantic import BaseModel, Field

# A field the model must always answer ("" or [] when the message does not state it): an optional field was left
# out of short answers even when stated (live runs of 2026-12-18: "5 rubles" in a correction, 3 of 3 times).
# compact_schema (app/agent/llm.py) turns the mark into "required"; an empty value counts as not given.
ALWAYS = {"x-always": True}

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


class CriteriaUpdate(BaseModel):
    """New details from ONE customer message, as the LLM reads them. The place is kept in the customer's words:
    countries are resolved by local code (app/agent/countries.py), not by the LLM. The reading rules are in the
    analyzer's prompt (app/agent/prompts.py), not repeated here: every word of this schema is sent with each call."""

    place: str | None = Field(None, json_schema_extra=ALWAYS)
    denomination: str | None = Field(None, json_schema_extra=ALWAYS)
    currency: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    era: Era | None = None
    material: str | None = Field(None, description="silver, bimetallic, paper, polymer, ...")
    sides: list[SideDescription] = Field(default_factory=list, json_schema_extra=ALWAYS)
    other: list[str] = Field(default_factory=list, description="size, shape, security features, ...")
    not_place: str | None = None
    bought_in: str | None = None
    catalog_number: str | None = Field(None, description="a Pick or KM number, e.g. 'P-222a'")
    unknown_fields: list[FieldName] = Field(default_factory=list)
    unrestricted_fields: list[FieldName] = Field(default_factory=list)
    removed_features: list[str] = Field(default_factory=list)
    excluded_features: list[str] = Field(default_factory=list)
    answers_last_question: Literal["unknown", "unrestricted"] | None = None

    def states_something(self) -> bool:
        """Any detail at all: the always-answered fields come back "" or [] when the message states nothing."""
        return any(value not in (None, "", []) for value in self.model_dump().values())


class SearchCriteria(BaseModel):
    """Everything known about the wanted item, collected over the whole dialogue."""

    countries: list[str] = Field(default_factory=list, description="country codes the customer named")
    related_countries: list[str] = Field(default_factory=list, description="predecessors / successors that fit")
    regions: list[str] = Field(default_factory=list, description="region keys, e.g. europe, balkans")
    place_text: str | None = Field(None, description="the place in the customer's words, if not resolved")
    denomination: str | None = None
    currency: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    era: Era | None = None  # current / old / unknown (app/agent/periods.py)
    approximate_years: bool = False  # "around 1980", "the 70s": the years are a guess
    material: str | None = None
    sides: list[SideDescription] = Field(default_factory=list)
    other: list[str] = Field(default_factory=list)
    excluded_countries: list[str] = Field(default_factory=list, description="country codes the customer ruled out")
    bought_in: str | None = None  # where they got it: context only, never the place of issue
    catalog_number: str | None = None  # a Pick / KM number the customer gave (their observation, not verified)
    # Observations with their source and polarity, kept so a later message can correct an earlier one
    # (app/domain/observations.py). Our own data: the customer's words and our readings of them.
    observations: list[dict] = Field(default_factory=list)

    def merged(self, update: CriteriaUpdate | None) -> SearchCriteria:
        """New values win; side descriptions and other details are collected, without duplicates. The place is set
        separately (`with_place`), from the local country finder."""
        if update is None:
            return self.model_copy(deep=True)
        data = self.model_dump()
        for name in ("denomination", "currency", "year_from", "year_to", "era", "material", "bought_in",
                     "catalog_number"):
            value = getattr(update, name)
            if value not in (None, ""):
                data[name] = value
        sides = [SideDescription(**s) for s in data["sides"]]
        for side in update.sides:
            if not side.is_empty() and side not in sides:
                sides.append(side)
        data["sides"] = [s.model_dump() for s in sides]
        data["other"] = list(dict.fromkeys(data["other"] + update.other))
        return SearchCriteria(**data)

    def with_place(self, countries: list[str], related: list[str], regions: list[str],
                   place_text: str | None) -> SearchCriteria:
        return self.model_copy(update={"countries": countries, "related_countries": related, "regions": regions,
                                       "place_text": place_text})

    def with_period(self, year_from: int | None, year_to: int | None, era: Era | None,
                    approximate: bool) -> SearchCriteria:
        """A period read from the customer's words replaces the earlier one (years or era)."""
        if year_from or year_to:
            return self.model_copy(update={"year_from": year_from, "year_to": year_to, "era": None,
                                           "approximate_years": approximate})
        if era == "unknown" and self.era == "old":  # "Old", then "I don't know the years": still old
            return self.model_copy()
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

    def missing(self) -> list[str]:
        """The most useful details that are still unknown, most important first."""
        missing = []
        if not self.countries:
            missing.append("country" if not self.regions else "which country of the region")
        if not self.denomination:
            missing.append("denomination (face value)")
        if not (self.year_from or self.year_to or self.era in ("current", "unknown")):
            missing.append("year or approximate period")
        if not any(s.features or s.inscriptions for s in self.sides):
            missing.append("what is shown on it (portrait, building, animal, ...)")
        if not any(s.colors for s in self.sides):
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
    selected_numbers: list[int] = Field(default_factory=list)
    refers_to_all: bool = False
    mentions_defect: bool = False
    search_mode: SearchModeName | None = None


class FirstDescription(BaseModel):
    """The compact reading of a first description (no list on screen, no open question, nothing known yet): no
    dialogue intents, result selection or comparison. The rules are in the prompt, not repeated here."""

    intent: Literal["describe", "not_english", "off_topic"] = "describe"
    search_mode: SearchModeName | None = None
    place: str | None = Field(None, json_schema_extra=ALWAYS)
    not_place: str | None = None
    bought_in: str | None = None
    denomination: str | None = Field(None, description="digits and unit, e.g. \"1000000 Mark\"",
                                     json_schema_extra=ALWAYS)
    currency: str | None = None
    year_from: int | None = None
    year_to: int | None = None
    era: Era | None = None
    material: str | None = None
    catalog_number: str | None = None
    sides: list[SideDescription] = Field(default_factory=list, json_schema_extra=ALWAYS)
    excluded_features: list[str] = Field(default_factory=list)
    # Plain strings here (the names are in the prompt; an enum would be sent twice): checked in to_analysis.
    unknown_fields: list[str] = Field(default_factory=list)
    unrestricted_fields: list[str] = Field(default_factory=list)
    mentions_defect: bool = False

    def to_analysis(self) -> InputAnalysis:
        details = self.model_dump(exclude={"intent", "search_mode", "mentions_defect"})
        for name in ("unknown_fields", "unrestricted_fields"):
            details[name] = [f for f in details[name] if f in get_args(FieldName)]
        return InputAnalysis(intent=self.intent, search_mode=self.search_mode, mentions_defect=self.mentions_defect,
                             criteria_update=CriteriaUpdate(**details))


# --- The LLM's own identification (ours: generated without any Numista data) ------------------------------------
class Identification(BaseModel):
    """What the LLM thinks the item is, from the customer's description and its own knowledge only."""

    title: str = Field(description='short name, e.g. "1 Ruble 1961, Soviet Union"')
    country: str
    denomination: str | None = None
    currency: str | None = None
    year_from: int | None = Field(None, description="first year of issue")
    year_to: int | None = Field(None, description="last year of issue; the same as year_from for a single year; "
                                                  "empty if it is still issued")
    pick: str | None = Field(None, description='Pick number of a banknote, e.g. "P-222"')
    km: str | None = Field(None, description='KM number of a coin, e.g. "KM#129"')
    unit: str | None = Field(None, description='the unit of the face value as printed, e.g. "kopek", "ruble", '
                             '"cent", "paise"; a smaller unit (kopeks) is never the main one (rubles)')
    unit_aliases: list[str] = Field(default_factory=list, max_length=4,
                                    description="other spellings of that same unit, e.g. ['kapeek', 'kapeyka']")
    description: str = Field(description="one short sentence")
    obverse: str | None = Field(None, description="what is on the front, a few words")
    reverse: str | None = Field(None, description="what is on the back, a few words")
    # model: our LLM's own knowledge (a hypothesis); reference: our sourced reference notes (app/knowledge)
    source: Literal["model", "reference"] = "model"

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


class NoteName(BaseModel):
    """One banknote / coin of a currency, from our LLM's own knowledge: names the catalog items it agrees with
    (local comparison), so the saved Found list has a name of our own, never Numista's title."""

    title: str = Field(description='short name with value and year, e.g. "100 Karbovantsiv 1992"')
    denomination: str = Field(description='face value as printed, e.g. "100 Karbovantsiv"')
    year_from: int | None = Field(None, description="first year of issue (the year printed on it)")
    year_to: int | None = Field(None, description="last year of issue; the same as year_from for a single year")
    pick: str | None = Field(None, description='Pick number of a banknote, e.g. "P-108"')
    km: str | None = Field(None, description='KM number of a coin, e.g. "KM#7"')


class CurrencyOverview(BaseModel):
    """The currency the customer asks about, from our LLM's own knowledge: where and when it was used, and how
    catalogs name it (to keep only its items from the country's list)."""

    country: str = Field(description="the issuing country's usual English name")
    currency: str = Field(description="the currency's English name, e.g. 'Karbovanets'")
    catalog_words: list[str] = Field(default_factory=list, description="the currency's name as catalog titles "
                                     "write it, singular and plural forms, e.g. ['Karbovanets', 'Karbovantsi', "
                                     "'Karbovantsiv']")
    year_from: int | None = Field(None, description="first year its banknotes or coins were issued")
    year_to: int | None = Field(None, description="last year they were issued; empty if still issued")
    notes: list[NoteName] = Field(default_factory=list, description="one per face value, lowest first, at most 12")

    def identifications(self) -> list[Identification]:
        """The notes as identifications, for the local comparison with catalog items."""
        return [Identification(title=n.title, country=self.country, denomination=n.denomination,
                               currency=self.currency, year_from=n.year_from, year_to=n.year_to or n.year_from,
                               pick=n.pick, km=n.km, description="") for n in self.notes]


class Identifications(BaseModel):
    items: list[Identification] = Field(default_factory=list, description="most likely first, at most 5")


# --- References to catalog items (ours: Numista IDs, our scores, our LLM's identification) ----------------------
class Picture(BaseModel):
    """A picture from Wikimedia Commons (free licence): may be saved, shown with its author and licence. Never
    Numista's pictures (those live only in the short-term memory)."""

    file: str  # "File:Zimbabwe $10 billion 2008 Obverse.jpg"
    image: str  # a thumbnail link (upload.wikimedia.org)
    page: str  # the file's page on Commons: author, licence, full size
    author: str = ""
    licence: str = ""
    side: Literal["obverse", "reverse", ""] = ""
    # Compared with the catalog's own picture (in memory only): verified (looks alike), unverified (could not be
    # compared). Rejected ones (look different) are never shown or saved.
    check: Literal["verified", "unverified", ""] = ""


class ResultRef(BaseModel):
    """One search result as the graph state keeps it: no Numista data, only its ID and our own data.

    Catalog-derived evidence and scores are NOT here (they stay with the record in short-term memory); older saved
    references that still carry them load fine (unknown fields are ignored)."""

    id: str  # internal item id, e.g. "numista-12345"
    number: int  # position in the list shown to the customer
    kind: ItemKind
    numista_id: str  # "N#12345": Numista's terms require showing it with every result
    url: str | None = None  # built from the ID
    # Our model's hypothesis this result agrees with: a HYPOTHESIS, never a verified identification.
    identification: Identification | None = None
    found_by: str = ""  # "catalogue number", "country and years", "description", "currency overview"
    confidence: str = ""  # strong | tentative | weak: coarse control state only
    # Coarse, our own statuses (app/domain/ranking.py): what was and was not checked.
    verification: str = ""  # verified | partially_verified | unverified | contradicted
    theme_status: str = ""  # verified | hypothesis | unverified | not_required
    shared_hypothesis: int = 0  # how many listed records share this hypothesis (0/1: none)
    revision: int = 0  # the published list this reference belongs to (stale list actions are refused)
    pictures: list[Picture] = Field(default_factory=list)  # from Wikimedia Commons (app/agent/pictures.py)


class FoundItem(BaseModel):
    """One item of the customer's Found list (saved): the Numista ID and link, and only LLM-generated texts."""

    numista_id: str
    url: str | None = None
    # From our model's hypothesis (provenance below); None: only the N# is shown. Never verified by saving,
    # reloading or selecting it.
    title: str | None = None
    title_source: Literal["ai_hypothesis", ""] = ""
    years: str | None = None
    description: str | None = None
    pictures: list[Picture] = Field(default_factory=list)  # Wikimedia Commons only; none: "No image"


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
