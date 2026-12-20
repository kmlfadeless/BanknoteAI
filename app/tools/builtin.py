"""The built-in tools (registered by `register_builtin`; app/tools/__init__.build_registry adds the plugins).

What goes back to the model is OUR OWN data only: country codes and names, years, our reference texts with sources,
our model's hypotheses, counts and outcomes. Catalog (Numista) records found by a catalog tool are put into the
run's `sink` for the graph (short-term memory, the customer's list); the model only learns how many were found and
which of OUR hypotheses they agree with.

| tool | cost | on/off by customer |
|---|---|---|
| resolve_country | local | no (safety: place resolution is always on) |
| search_issuer_knowledge | local | yes |
| resolve_currency | local | yes (needs search_issuer_knowledge) |
| search_catalog | catalog (1 metered request) | yes ("Numista catalog": off = local-only mode) |
| search_by_catalog_number | catalog (same shared budget) | yes (needs search_catalog) |
| browse_currency | catalog (program logic: the currency overview) | yes (needs search_catalog) |
| get_identification | local | no (QA: our hypothesis for a listed item) |
| compare_identifications | local | yes |
| find_pictures | external (Wikimedia Commons; then Smithsonian, Europeana if configured) | yes |
| search_theme_knowledge | local | yes |
| ask_customer | control: the search step asks instead of searching | no |
| finish_without_catalog | control: the search step stops without a request | no |
| compare_with_photo | external (the catalog's pictures, in memory): ranking step, a photo similarity 0..1 | no |
| score_parameters | local: ranking step, how each result fits the description and the photo | no |
| search_free_pictures | external (Wikimedia Commons): ranking step, the model's own picture searches | no |
| finish_ranking | control: the ranking step's order and reasons (checked by the server) | no |

The ranking step's tools (app/tools/ranking_agent.py) return our own labels and numbers about the shown results;
their names, years and catalogue numbers are the only catalog data the model gets (the site owner's decision).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.agent import countries
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry, ToolSpec

QA_PHASES = ("results", "selected", "card")


class PlaceArgs(BaseModel):
    text: str = Field(description="the place as the customer wrote it, any language")
    year_from: int | None = None
    year_to: int | None = None


class KnowledgeArgs(BaseModel):
    query: str = Field(description="what to look up: issuer, bank, currency, words printed on the note, any language")
    year_from: int | None = None
    year_to: int | None = None


class CatalogPlanArgs(BaseModel):
    option: int = Field(0, ge=0, description="the number of one of the offered search options (0 = best)")


class NumberArgs(BaseModel):
    number: str = Field(description="a Pick or KM number exactly as written, e.g. 'P-222a' or 'KM# 129'")
    country: str | None = Field(None, description="the country it belongs to, in words")


class ItemArgs(BaseModel):
    number: int = Field(description="the item's number in the list shown to the customer")


class CompareArgs(BaseModel):
    numbers: list[int] = Field(min_length=2, max_length=8, description="list numbers of the items to compare")


class PictureArgs(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)


class CurrencyOverviewArgs(BaseModel):
    pass


class ThemeArgs(BaseModel):
    themes: list[str] = Field(min_length=1, max_length=4, description="what should be shown, e.g. ['cow'], "
                              "['steam locomotive', 'bridge']")
    country: str | None = Field(None, description="a country in words, if the customer named one")
    year_from: int | None = None
    year_to: int | None = None


class AskArgs(BaseModel):
    field: Literal["country", "denomination", "period", "theme", "colors", "currency", "catalog_number",
                   "other"] = Field(description="what you need to know")
    question: str = Field(max_length=240, description="one short, friendly question for the customer")


class FinishArgs(BaseModel):
    reason: Literal["insufficient_information", "answered_from_knowledge", "no_plausible_candidates",
                    "catalog_cannot_verify_theme"] = Field(description="why no catalog request is useful now")


class PhotoArgs(BaseModel):
    refs: list[str] = Field(min_length=1, max_length=2, description="opaque photo references of this message")


def analyze_photo(context: ToolContext, args: PhotoArgs) -> dict:
    """The customer's switch for identification by photo. The photos are read by program logic in the upload step
    (ChatService.submit_photos, app/agent/vision.py), never by a model's tool call: a photo is not data a model
    could pass on, so this tool is not offered to models (for_model=False) and refuses a call."""
    from app.domain.images import ImageUnavailable

    raise ImageUnavailable("upload_only", "Photos are read in the upload step only.")


def resolve_country(context: ToolContext, args: PlaceArgs) -> dict:
    found = countries.find_places(args.text, args.year_from, args.year_to)

    def entry(code: str) -> dict:
        c = countries.country(code)
        return {"code": code, "name": countries.name_of(code), "status": c.status if c else "",
                "years": [c.year_from, c.year_to] if c else None}

    return {"countries": [entry(c) for c in found.countries], "related": [entry(c) for c in found.related],
            "regions": found.regions}


def search_issuer_knowledge(context: ToolContext, args: KnowledgeArgs) -> list[dict]:
    retriever = context.services["knowledge"]
    return [{k: hit[k] for k in ("id", "title", "text", "years", "places", "sources")}
            for hit in retriever(args.query, args.year_from, args.year_to, 4)]


def resolve_currency(context: ToolContext, args: KnowledgeArgs) -> dict:
    retriever = context.services["knowledge"]
    hits = [h for h in retriever(args.query, args.year_from, args.year_to, 6) if h["kind"] != "country"][:3]
    return {"currencies": [{"title": h["title"], "years": h["years"], "places": h["places"],
                            "kind": h["kind"], "id": h["id"]} for h in hits],
            "ambiguous": any(h["kind"] == "disambiguation" for h in hits[:1])}


def _job(context: ToolContext):
    job = context.services.get("search")
    if job is None:
        raise ToolRefused("search_catalog", "no search is being prepared in this step")
    return job


def search_catalog(context: ToolContext, args: CatalogPlanArgs) -> dict:
    """One planned lookup (our plan: our country codes, years, numbers). One request; the turn budget allows one."""
    return _job(context).run_option(args.option)


def search_by_catalog_number(context: ToolContext, args: NumberArgs) -> dict:
    return _job(context).run_number(args.number, args.country)


def browse_currency(context: ToolContext, args: CurrencyOverviewArgs) -> dict:
    raise ToolRefused("browse_currency", "the currency overview is run by the chat itself")


def get_identification(context: ToolContext, args: ItemArgs) -> dict:
    facts = context.services.get("facts", {})
    if args.number not in facts:
        raise ToolRefused("get_identification", f"no item number {args.number} in the list shown")
    return facts[args.number]


def search_theme_knowledge(context: ToolContext, args: ThemeArgs) -> dict:
    """What the theme words mean in our vocabulary (same theme vs related ones) and our SOURCED reference notes of
    items showing them. Incomplete by design: no note does not mean no such item exists."""
    from app.knowledge import themes

    expansions = [themes.expand(t) for t in args.themes]
    places = countries.find_places(args.country, args.year_from, args.year_to).countries if args.country else []
    ids = [e.theme_id for e in expansions if e.theme_id]
    notes = (themes.motifs(ids, places, args.year_from, args.year_to, alternatives=True)
             if len(ids) == len(expansions) else [])
    return {"themes": [e.to_dict() for e in expansions],
            "reference_notes": [{k: n[k] for k in ("title", "places", "years", "denomination", "text", "sources",
                                                   "fits_place", "fits_years")} for n in notes],
            "coverage": "our notes are a small sample: absence is not evidence"}


def ask_customer(context: ToolContext, args: AskArgs) -> dict:
    return _job(context).ask(args.field, args.question)


def finish_without_catalog(context: ToolContext, args: FinishArgs) -> dict:
    return _job(context).finish(args.reason)


def compare_identifications(context: ToolContext, args: CompareArgs) -> dict:
    """Our hypotheses side by side: what differs, and what nobody knows yet (missing evidence)."""
    facts = context.services.get("facts", {})
    missing = [n for n in args.numbers if n not in facts]
    if missing:
        raise ToolRefused("compare_identifications", f"not in the list shown: {missing}")
    rows = {n: facts[n].get("our_identification") or {} for n in args.numbers}
    fields = ("country", "denomination", "currency", "years", "pick", "km", "obverse", "reverse")
    differ = {f: {n: rows[n].get(f) for n in args.numbers} for f in fields
              if len({str(rows[n].get(f)) for n in args.numbers}) > 1}
    unknown = {f: [n for n in args.numbers if not rows[n].get(f)] for f in fields}
    return {"differences": differ, "unknown": {f: ns for f, ns in unknown.items() if ns},
            "note": "These are our model's hypotheses, not verified catalog facts."}


def find_pictures(context: ToolContext, args: PictureArgs) -> list[dict]:
    source = context.services.get("pictures")
    if source is None:
        return []
    from app.agent import pictures

    return [p.model_dump() for p in pictures.search_all(source, args.queries)]


class NumbersArgs(BaseModel):
    numbers: list[int] = Field(default_factory=list, description="list numbers of the results; empty: all of them")


class FreePictureArgs(BaseModel):
    number: int = Field(description="the result's list number")
    queries: list[str] = Field(default_factory=list, max_length=3,
                               description="0-3 short Wikimedia Commons searches: every word must be in the file "
                               "name, e.g. '10 hryvnia 2004', 'Ukraine 10 hryven banknote', 'P-119'")
    prefixes: list[str] = Field(default_factory=list, max_length=3,
                                description="0-3 beginnings of Commons file names, e.g. '10 hryvnia', '10-Hryvnia', "
                                "'10UAH' (case matters after the first letter); a lookup by name, always available")


class RankEntry(BaseModel):
    number: int
    reasons: list[str] = Field(default_factory=list, description="codes from reasons_you_may_give, most important "
                               "first; only what a tool result showed")


class RankingArgs(BaseModel):
    ranking: list[RankEntry] = Field(description="every result, most likely the customer's item first")


def _ranking(context: ToolContext):
    job = context.services.get("ranking")
    if job is None:
        raise ToolRefused("ranking", "only in the ranking step")
    return job


def compare_with_photo(context: ToolContext, args: NumbersArgs) -> dict:
    return _ranking(context).compare_with_photo(args.numbers)


def score_parameters(context: ToolContext, args: NumbersArgs) -> dict:
    return _ranking(context).score_parameters(args.numbers)


def search_free_pictures(context: ToolContext, args: FreePictureArgs) -> dict:
    return _ranking(context).search_free_pictures(args.number, args.queries, args.prefixes)


def finish_ranking(context: ToolContext, args: RankingArgs) -> dict:
    return _ranking(context).finish([e.model_dump() for e in args.ranking])


def register_builtin(registry: ToolRegistry) -> ToolRegistry:
    def has_catalog(deployment: dict) -> bool:
        return deployment.get("catalog", "demo") in ("numista", "demo")

    for spec in (
        ToolSpec("resolve_country", "Countries and regions named in text in any language (keywords, adjectives, "
                 "abbreviations, names printed on money), with predecessors or successors for the given years.",
                 PlaceArgs, resolve_country, "country codes, names, status, years", title="Country finder",
                 group="Always on", user_configurable=False),
        ToolSpec("search_issuer_knowledge", "Our reference notes about issuers, banks and currencies (with "
                 "sources), multilingual: use it for an unclear issuer, bank name or words printed on the money.",
                 KnowledgeArgs, search_issuer_knowledge, "reference texts with sources",
                 title="Reference notes (issuers and history)", group="Knowledge"),
        ToolSpec("resolve_currency", "Which currency (and its periods and issuers) the customer's words mean, "
                 "e.g. 'karbovanets', 'zaichik', 'Notgeld', 'bond notes'. Says when a name is ambiguous.",
                 KnowledgeArgs, resolve_currency, "currencies with years and places", title="Currency finder",
                 group="Knowledge", requires=("search_issuer_knowledge",)),
        ToolSpec("search_catalog", "Run ONE of the offered catalog search options (costs one catalog request; "
                 "only one per message). Returns how many items were found and which of our hypotheses they fit.",
                 CatalogPlanArgs, search_catalog, "count, outcome, our hypotheses confirmed", cost="catalog",
                 title="Numista catalog search", group="Numista catalog", available=has_catalog),
        ToolSpec("search_by_catalog_number", "Look up an exact Pick (banknote) or KM (coin) number in one "
                 "country. Uses the same single catalog request of this message.", NumberArgs,
                 search_by_catalog_number, "count and outcome", cost="catalog", title="Lookup by catalogue number",
                 group="Numista catalog", requires=("search_catalog",), available=has_catalog),
        ToolSpec("search_theme_knowledge", "What a theme means (equivalent terms vs only related ones, e.g. a steam "
                 "locomotive is not any train) and our sourced reference notes of notes or coins showing it. Use it "
                 "before choosing a catalog search for a theme, animal, vehicle, building or person.", ThemeArgs,
                 search_theme_knowledge, "theme vocabulary and sourced notes", title="Reference notes (themes)",
                 group="Knowledge"),
        ToolSpec("ask_customer", "Ask the customer ONE question instead of searching, when the answer would change "
                 "the search (no catalog request).", AskArgs, ask_customer, "the question is sent",
                 title="Ask a clarifying question", group="Always on", user_configurable=False),
        ToolSpec("finish_without_catalog", "Stop without a catalog request: there is not enough to search, the "
                 "reference notes answer it, or no catalog lookup could verify what is asked.", FinishArgs,
                 finish_without_catalog, "the search ends", title="Finish without a catalog search",
                 group="Always on", user_configurable=False),
        ToolSpec("browse_currency", "All notes or coins of a currency in one catalog request (the currency "
                 "overview).", CurrencyOverviewArgs, browse_currency, "a list with honest coverage",
                 cost="catalog", title="Currency overviews", group="Numista catalog", requires=("search_catalog",),
                 available=has_catalog, for_model=False),
        ToolSpec("get_identification", "What a listed item is (by its list number), according to our own "
                 "identification: a hypothesis, not a verified catalog fact.", ItemArgs, get_identification,
                 "our hypothesis for the item", title="Our identification of a listed item", group="Always on",
                 phases=QA_PHASES, user_configurable=False),
        ToolSpec("compare_identifications", "Compare our hypotheses for two or more listed items: what differs "
                 "and what is still unknown.", CompareArgs, compare_identifications, "differences and gaps",
                 title="Compare listed items", group="Answers", phases=QA_PHASES),
        ToolSpec("analyze_photo", "Read the customer's photo(s): country, value, years, text, colours, features.",
                 PhotoArgs, analyze_photo, "readings with confidence", cost="llm", title="Identification by photo",
                 group="Photos", available=lambda deployment: bool(deployment.get("image_recognition")),
                 for_model=False),
        ToolSpec("find_pictures", "Free-licence pictures from Wikimedia Commons for short search phrases (the "
                 "enrichment then asks the configured museum sources).",
                 PictureArgs, find_pictures, "pictures with author and licence", cost="external",
                 title="Open-licence pictures (Wikimedia Commons, museums)", group="Pictures", for_model=False),
        ToolSpec("compare_with_photo", "Compare the customer's photo with each result's catalog picture: a "
                 "similarity 0..1 per result (our own local comparison; you never see the pictures).", NumbersArgs,
                 compare_with_photo, "photo similarity per result", cost="external", title="Photo similarity",
                 group="AI ranking", user_configurable=False),
        ToolSpec("score_parameters", "How each result fits what the customer said and the photo showed: country, "
                 "face value, currency, years, design words and colours found, our catalog check score.",
                 NumbersArgs, score_parameters, "fit labels and scores per result", title="Fit to the description",
                 group="AI ranking", user_configurable=False),
        ToolSpec("search_free_pictures", "Search Wikimedia Commons for free-licence pictures of ONE result with "
                 "your own short searches (its name, value, years, catalogue number). Files that fit the result by "
                 "name are checked and shown on its card.", FreePictureArgs, search_free_pictures,
                 "files kept, how they were checked, licences", cost="external", title="Free pictures by AI search",
                 group="AI ranking", requires=("find_pictures",), user_configurable=False),
        ToolSpec("finish_ranking", "Give the final order of ALL results with reasons (codes). Call it once, last.",
                 RankingArgs, finish_ranking, "the order is applied", title="Rank the results",
                 group="AI ranking", user_configurable=False),
    ):
        registry.register(spec)
    return registry


SEARCH_AGENT_TOOLS = ("resolve_country", "search_issuer_knowledge", "resolve_currency",
                      "search_theme_knowledge", "search_catalog", "search_by_catalog_number", "ask_customer",
                      "finish_without_catalog", "convert_calendar_year")
QA_TOOLS = ("get_identification", "compare_identifications", "search_issuer_knowledge", "resolve_currency",
            "convert_calendar_year")
Choice = Literal["on", "off"]
