"""The built-in tools: ordinary LangChain `@tool` functions, registered by `register_builtin` (plugins add theirs in
app/plugins). The tool groups each agent is offered are at the bottom of this file.

How to read a tool here:
- the function's name is the tool's name, its docstring is the description the model reads, and `args_schema` is the
  Pydantic model of its arguments (each `Field(description=...)` is sent to the model too). The docstrings are
  written with line continuations, so the model reads one paragraph;
- a tool that needs the run (the customer's chat, the search in progress, our reference notes) takes LangChain's
  injected `config` parameter and reads the run's `ToolContext` from it (`tool_context(config)`). That parameter is
  not in the schema: the model can neither see nor set it;
- `register_builtin` adds what the server decides about each tool (`ToolSpec`: phases, dependencies, cost,
  deployment availability). Three entries are capability flags without a tool (`analyze_photo`, `find_pictures`,
  `browse_currency`): program logic runs those capabilities, never a model. The graph's own tools are in
  app/tools/graph.py.

What goes back to the model is OUR OWN data only: country codes and names, years, our reference texts with sources,
our model's hypotheses, counts and outcomes. Catalog (Numista) records found by a catalog tool stay in the
run's `SearchJob.hits` for the graph (short-term memory, the customer's list); the model only learns how many were found and
which of OUR hypotheses they agree with. The ranking tools return our own labels and numbers about the shown
results; their names, years and Pick/KM numbers are the only catalog data the model gets, never the N# (D27, the
site owner's decision).

| tool | cost | agent |
|---|---|---|
| resolve_country | local | search (always on) |
| search_issuer_knowledge | local | search, QA |
| resolve_currency | local | search, QA (needs search_issuer_knowledge) |
| search_theme_knowledge | local | search |
| search_catalog | catalog (1 metered request) | search |
| search_by_catalog_number | catalog (same shared budget) | search (needs search_catalog) |
| ask_customer | control: the search step asks instead of searching | search (always on) |
| finish_without_catalog | control: the search step stops without a request | search (always on) |
| get_identification | local | QA (always on) |
| compare_identifications | local | QA |
| compare_with_photo | external (the catalog's pictures, in memory) | ranking |
| score_parameters | local | ranking |
| search_free_pictures | external (Wikimedia Commons) | ranking (needs find_pictures) |
| finish_ranking | control: the order and reasons, checked by the server | ranking |
| search_again | control: the review step chooses one more search (the server runs it, 1 metered request) | review (needs search_catalog) |
| ask_before_showing | control: the review step asks before showing unclear results | review (always on) |
| show_results | control: the review step shows the results as they are | review (always on) |
| write_history_intros | llm (one request for several results) | goals, QA |
| write_history | llm (one request) | goals, QA |
| search_tavily_offers | external (Tavily, 1 credit; the customer's daily shop limit) | goals, QA (with TAVILY_API_KEY) |
| search_openrouter_offers | external (OpenRouter web search / Exa; same daily limit) | goals, QA |
| finish_goals | control: why the goals agent stops (a reason code; the customer reads our fixed reply) | goals |
"""

from __future__ import annotations

from typing import Literal

from langchain.tools import tool
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

from app.agent import countries
from app.tools.registry import ToolRefused, ToolRegistry, ToolSpec, tool_context

QA_PHASES = ("results", "selected", "card")


# --- Argument schemas (what the model fills in) ----------------------------------------------------------------------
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
    title_words: str = Field("", max_length=60, description="only with the text search option: up to 5 "
                             "distinctive words of our hypotheses or the customer's description for the catalog's "
                             "title search (empty: face value and currency)")


class NumberArgs(BaseModel):
    number: str = Field(description="a Pick or KM number exactly as written, e.g. 'P-222a' or 'KM# 129'")
    country: str | None = Field(None, description="the country it belongs to, in words")


class ItemArgs(BaseModel):
    number: int = Field(description="the item's number in the list shown to the customer")


class CompareArgs(BaseModel):
    numbers: list[int] = Field(min_length=2, max_length=8, description="list numbers of the items to compare")


class ThemeArgs(BaseModel):
    themes: list[str] = Field(min_length=1, max_length=4, description="what should be shown, e.g. ['cow'], "
                              "['steam locomotive', 'bridge']")
    country: str | None = Field(None, description="a country in words, if the customer named one")
    year_from: int | None = None
    year_to: int | None = None


class AskArgs(BaseModel):
    field: Literal["country", "denomination", "period", "theme", "colors", "currency", "catalog_number",
                   "other"] = Field(description="what you need to know")
    question: str = Field(max_length=240, description="one short, friendly question for the customer, in English")


class FinishArgs(BaseModel):
    reason: Literal["insufficient_information", "answered_from_knowledge", "no_plausible_candidates",
                    "catalog_cannot_verify_theme"] = Field(description="why no catalog request is useful now")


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


# --- Places and reference notes (search step, QA) ----------------------------------------------------------------
@tool(args_schema=PlaceArgs)
def resolve_country(text: str, year_from: int | None = None, year_to: int | None = None) -> dict:
    """Countries and regions named in text in any language (keywords, adjectives, abbreviations, names printed on \
money), with predecessors or successors for the given years."""
    found = countries.find_places(text, year_from, year_to)

    def entry(code: str) -> dict:
        c = countries.country(code)
        return {"code": code, "name": countries.name_of(code), "status": c.status if c else "",
                "years": [c.year_from, c.year_to] if c else None}

    return {"countries": [entry(c) for c in found.countries], "related": [entry(c) for c in found.related],
            "regions": found.regions}


@tool(args_schema=KnowledgeArgs)
def search_issuer_knowledge(query: str, year_from: int | None = None, year_to: int | None = None, *,
                            config: RunnableConfig) -> list[dict]:
    """Our reference notes about issuers, banks and currencies (with sources), multilingual: use it for an unclear \
issuer, bank name or words printed on the money."""
    retriever = tool_context(config).services["knowledge"]
    return [{k: hit[k] for k in ("id", "title", "text", "years", "places", "sources")}
            for hit in retriever(query, year_from, year_to, 4)]


@tool(args_schema=KnowledgeArgs)
def resolve_currency(query: str, year_from: int | None = None, year_to: int | None = None, *,
                     config: RunnableConfig) -> dict:
    """Which currency (and its periods and issuers) the customer's words mean, e.g. 'karbovanets', 'zaichik', \
'Notgeld', 'bond notes'. Says when a name is ambiguous."""
    retriever = tool_context(config).services["knowledge"]
    hits = [h for h in retriever(query, year_from, year_to, 6) if h["kind"] != "country"][:3]
    return {"currencies": [{"title": h["title"], "years": h["years"], "places": h["places"],
                            "kind": h["kind"], "id": h["id"]} for h in hits],
            "ambiguous": any(h["kind"] == "disambiguation" for h in hits[:1])}


@tool(args_schema=ThemeArgs)
def search_theme_knowledge(themes: list[str], country: str | None = None, year_from: int | None = None,
                           year_to: int | None = None) -> dict:
    """What a theme means (equivalent terms vs only related ones, e.g. a steam locomotive is not any train) and \
our sourced reference notes of notes or coins showing it. Use it before choosing a catalog search for a theme, \
animal, vehicle, building or person."""
    # Our vocabulary (same theme vs related ones) and our SOURCED notes. Incomplete by design: no note does not mean
    # no such item exists.
    from app.knowledge import themes as theme_data

    expansions = [theme_data.expand(t) for t in themes]
    places = countries.find_places(country, year_from, year_to).countries if country else []
    ids = [e.theme_id for e in expansions if e.theme_id]
    notes = (theme_data.motifs(ids, places, year_from, year_to, alternatives=True)
             if len(ids) == len(expansions) else [])
    return {"themes": [e.to_dict() for e in expansions],
            "reference_notes": [{k: n[k] for k in ("title", "places", "years", "denomination", "text", "sources",
                                                   "fits_place", "fits_years")} for n in notes],
            "coverage": "our notes are a small sample: absence is not evidence"}


# --- The search step's catalog lookups and decisions (they act on the run's SearchJob, app/agent/search_agent.py) ---
def _search(config: RunnableConfig):
    job = tool_context(config).services.get("search")
    if job is None:
        raise ToolRefused("search_catalog", "no search is being prepared in this step")
    return job


@tool(args_schema=CatalogPlanArgs)
def search_catalog(option: int = 0, title_words: str = "", *, config: RunnableConfig) -> dict:
    """Run ONE of the offered catalog search options (costs one catalog request; only one per message). Returns \
how many items were found and which of our hypotheses they fit."""
    return _search(config).run_option(option, title_words)  # our plan (country codes, years, numbers); the turn allows one


@tool(args_schema=NumberArgs)
def search_by_catalog_number(number: str, country: str | None = None, *, config: RunnableConfig) -> dict:
    """Look up an exact Pick (banknote) or KM (coin) number in one country. Uses the same single catalog request \
of this message."""
    return _search(config).run_number(number, country)


# --- The review step after a search that was not clear (they act on the run's ReviewJob, app/agent/review_agent.py) --
class ReviewSearchArgs(BaseModel):
    option: int = Field(ge=0, description="the number of one of the offered search options not tried yet")
    title_words: str = Field("", max_length=60, description="only with the text search option: up to 5 "
                             "distinctive words of our hypotheses or the customer's description for the catalog's "
                             "title search (empty: face value and currency)")


class ReviewAskArgs(BaseModel):
    field: Literal["other_side", "years", "value", "country", "colours", "inscription", "catalogue_number"] = Field(
        description="what the answer would tell: other_side = the side the customer has not described or shown")
    question: str = Field(max_length=300,
                          description="one short, friendly question for the customer, in English, ending with ?")


def _review(config: RunnableConfig):
    job = tool_context(config).services.get("review")
    if job is None:
        raise ToolRefused("show_results", "no search is being reviewed in this step")
    return job


@tool(args_schema=ReviewSearchArgs)
def search_again(option: int, title_words: str = "", *, config: RunnableConfig) -> dict:
    """Run ONE more catalog search with an option not tried yet (another issuer, a catalogue number, a text \
search), because the first search found nothing that clearly fits. Only once per message."""
    return _review(config).search_again(option, title_words)


@tool(args_schema=ReviewAskArgs)
def ask_before_showing(field: str, question: str, *, config: RunnableConfig) -> dict:
    """Ask the customer ONE question before showing the results, when the answer would tell them apart (for \
example the other side, when only one side was described or photographed). The results are kept."""
    return _review(config).ask(field, question)


@tool
def show_results(*, config: RunnableConfig) -> dict:
    """Show the results as they are: nothing better can be done now."""
    return _review(config).show()


@tool(args_schema=AskArgs)
def ask_customer(field: str, question: str, *, config: RunnableConfig) -> dict:
    """Ask the customer ONE question instead of searching, when the answer would change the search (no catalog \
request)."""
    return _search(config).ask(field, question)


@tool(args_schema=FinishArgs)
def finish_without_catalog(reason: str, *, config: RunnableConfig) -> dict:
    """Stop without a catalog request: there is not enough to search, the reference notes answer it, or no catalog \
lookup could verify what is asked."""
    return _search(config).finish(reason)


# --- Questions about the listed items (QA agent) ---------------------------------------------------------------------
@tool(args_schema=ItemArgs)
def get_identification(number: int, *, config: RunnableConfig) -> dict:
    """What a listed item is (by its list number), according to our own identification: a hypothesis, not a \
verified catalog fact. `certainty` says how sure it is: keep that in the answer."""
    facts = tool_context(config).services.get("facts", {})
    if number not in facts:
        raise ToolRefused("get_identification", f"no item number {number} in the list shown")
    return facts[number]


@tool(args_schema=CompareArgs)
def compare_identifications(numbers: list[int], *, config: RunnableConfig) -> dict:
    """Compare our hypotheses for two or more listed items: what differs and what is still unknown."""
    facts = tool_context(config).services.get("facts", {})
    missing = [n for n in numbers if n not in facts]
    if missing:
        raise ToolRefused("compare_identifications", f"not in the list shown: {missing}")
    rows = {n: facts[n].get("our_identification") or {} for n in numbers}
    fields = ("country", "denomination", "currency", "years", "pick", "km", "obverse", "reverse")
    differ = {f: {n: rows[n].get(f) for n in numbers} for f in fields
              if len({str(rows[n].get(f)) for n in numbers}) > 1}
    unknown = {f: [n for n in numbers if not rows[n].get(f)] for f in fields}
    return {"certainty": {n: facts[n].get("certainty") for n in numbers}, "differences": differ, "unknown": {f: ns for f, ns in unknown.items() if ns},
            "note": "These are our model's hypotheses, not verified catalog facts."}


# --- The ranking step (they act on the run's RankJob, app/agent/ranking_agent.py) ---------------------------------
def _ranking(config: RunnableConfig):
    job = tool_context(config).services.get("ranking")
    if job is None:
        raise ToolRefused("ranking", "only in the ranking step")
    return job


@tool(args_schema=NumbersArgs)
def compare_with_photo(numbers: list[int] | None = None, *, config: RunnableConfig) -> dict:
    """Compare the customer's photo with each result's catalog picture (our own local comparison; you never see the \
pictures). One verdict per result: same_design, different_design, inconclusive (no evidence either way) or \
not_compared (nothing to compare); matched_points only with same_design. The same design does not establish the \
exact issue, year, signature or catalogue number."""
    return _ranking(config).compare_with_photo(numbers or [])


@tool(args_schema=NumbersArgs)
def score_parameters(numbers: list[int] | None = None, *, config: RunnableConfig) -> dict:
    """How each result fits what the customer said and the photo showed: country, face value, currency, years, \
design words and colours found, our catalog check score."""
    return _ranking(config).score_parameters(numbers or [])


@tool(args_schema=FreePictureArgs)
def search_free_pictures(number: int, queries: list[str] | None = None, prefixes: list[str] | None = None, *,
                         config: RunnableConfig) -> dict:
    """Search Wikimedia Commons for free-licence pictures of ONE result with your own short searches (its name, \
value, years, catalogue number). Files that fit the result by name are checked and shown on its card."""
    return _ranking(config).search_free_pictures(number, queries or [], prefixes or [])


@tool(args_schema=RankingArgs)
def finish_ranking(ranking: list[RankEntry], *, config: RunnableConfig) -> dict:
    """Give the final order of ALL results with reasons (codes). Call it once, last."""
    return _ranking(config).finish([e.model_dump() for e in ranking])


# --- The customer's goals: history and buying (app/agent/goal_agent.py; also offered to the QA agent) --------------
class HistoryIntroArgs(BaseModel):
    numbers: list[int] = Field(min_length=1, max_length=6,
                               description="list numbers of the results that should get a short history introduction")


class ShopArgs(BaseModel):
    number: int = Field(description="the result's list number")
    language: Literal["local", "english"] = Field(
        "local", description="local: the words of the customer's market (\"kaufen\" in Germany); english: \"for sale\"")
    currency_spelling: str = Field(
        "", description="one of the result's search_options.currency_spellings (empty: the usual one for the language)")
    year_strategy: Literal["auto", "exact", "range", "none"] = Field(
        "auto", description="one of the result's search_options.year_strategies: exact (its one year), range (its "
                            "years as a range), none (any year; the pages are still checked against its years); "
                            "auto: exact when it has one year, else none. A range is never searched as one year.")
    include_year: bool = Field(True, description="false: the same as year_strategy none")
    include_catalogue_reference: bool = Field(
        True, description="the verified Pick / KM number, when the result has one (search_options)")
    feature: str = Field("", max_length=40, description="optional: a few words from one of the result's "
                         "search_options.identifying_features (e.g. a portrait's name) to narrow the search")


def _shop(provider: str, config: RunnableConfig, number: int, language: str, currency_spelling: str,
          include_year: bool, include_catalogue_reference: bool, year_strategy: str = "auto",
          feature: str = "") -> dict:
    return _goals(config).search_shops(provider, number, {
        "language": language, "currency_spelling": currency_spelling, "include_year": include_year,
        "year_strategy": year_strategy, "include_catalogue_reference": include_catalogue_reference,
        "feature": feature})


class FinishGoalsArgs(BaseModel):
    reason: Literal["goal_met", "no_suitable_offers", "results_not_told_apart", "not_sure_enough",
                    "provider_problem", "limit_reached", "nothing_to_do"] = Field(
        description="why you stop: goal_met (good offers or the history are there), no_suitable_offers (the "
                    "searches found no offer of this item from sellers serving the country), results_not_told_apart "
                    "(buying left out: the best results are separate entries a shop search cannot tell apart), "
                    "not_sure_enough (buying left out: the identification is too uncertain), provider_problem, "
                    "limit_reached, nothing_to_do")
    numbers: list[int] = Field(default_factory=list, max_length=6, description="the results this is about")


def _goals(config: RunnableConfig):
    job = tool_context(config).services.get("goals")
    if job is None:
        raise ToolRefused("goals", "history and shop tools are not available in this step")
    return job


@tool(args_schema=HistoryIntroArgs)
def write_history_intros(numbers: list[int], *, config: RunnableConfig) -> dict:
    """Write a short historical introduction (1-3 sentences) for several listed results at once (one AI request). \
Uses only our own identification of each result; a result without one is skipped with a reason. Results that \
already have an introduction are not written again."""
    return _goals(config).write_intros(numbers)


@tool(args_schema=ItemArgs)
def write_history(number: int, *, config: RunnableConfig) -> dict:
    """Write a fuller historical explanation (one or two paragraphs) of one listed result: why it was issued, the \
political and economic circumstances, reforms or inflation, who or what is shown. One AI request; not written again \
if it exists."""
    return _goals(config).write_detail(number)


@tool(args_schema=FinishGoalsArgs)
def finish_goals(reason: str, numbers: list[int] | None = None, *, config: RunnableConfig) -> dict:
    """Stop, with the reason code (the customer gets our fixed message for it, never your words)."""
    return _goals(config).finish_goals(reason, numbers or [])


@tool(args_schema=ShopArgs)
def search_tavily_offers(number: int, language: str = "local", currency_spelling: str = "", include_year: bool = True,
                         include_catalogue_reference: bool = True, year_strategy: str = "auto", feature: str = "", *,
                         config: RunnableConfig) -> dict:
    """Search shops for one listed result with Tavily in the customer's profile country (its country is a ranking
boost, not a filter). The server builds the query from our permitted facts and your options and checks every page;
the observation has the outcome, the sites, each offer's fit and seller market, and a quality summary (the offers
themselves are shown to the customer)."""
    return _shop("tavily", config, number, language, currency_spelling, include_year, include_catalogue_reference,
                 year_strategy, feature)


@tool(args_schema=ShopArgs)
def search_openrouter_offers(number: int, language: str = "local", currency_spelling: str = "",
                             include_year: bool = True, include_catalogue_reference: bool = True,
                             year_strategy: str = "auto", feature: str = "", *, config: RunnableConfig) -> dict:
    """Search shops for one listed result with OpenRouter's web search (Exa; no location filter: the country is only
named in the request). Same query building, checks and observation as search_tavily_offers."""
    return _shop("openrouter", config, number, language, currency_spelling, include_year, include_catalogue_reference,
                 year_strategy, feature)


# --- Registration: what the server decides about each tool -----------------------------------------------------------
def register_builtin(registry: ToolRegistry) -> ToolRegistry:
    def has_catalog(deployment: dict) -> bool:
        return deployment.get("catalog", "demo") in ("numista", "demo")

    for spec in (
        ToolSpec(resolve_country, title="Country finder", group="Always on", user_configurable=False),
        ToolSpec(search_issuer_knowledge, title="Reference notes (issuers and history)", group="Knowledge"),
        ToolSpec(resolve_currency, title="Currency finder", group="Knowledge", requires=("search_issuer_knowledge",)),
        ToolSpec(search_catalog, cost="catalog", title="Numista catalog search", group="Numista catalog",
                 available=has_catalog),
        ToolSpec(search_by_catalog_number, cost="catalog", title="Lookup by catalogue number",
                 group="Numista catalog", requires=("search_catalog",), available=has_catalog),
        ToolSpec(search_theme_knowledge, title="Reference notes (themes)", group="Knowledge"),
        ToolSpec(ask_customer, title="Ask a clarifying question", group="Always on", user_configurable=False),
        ToolSpec(finish_without_catalog, title="Finish without a catalog search", group="Always on",
                 user_configurable=False),
        # Capability flag: the currency overview is run by the graph itself (one catalog request).
        ToolSpec(None, name="browse_currency", cost="catalog", title="Currency overviews", group="Numista catalog",
                 requires=("search_catalog",), available=has_catalog),
        ToolSpec(get_identification, title="Our identification of a listed item", group="Always on",
                 phases=QA_PHASES, user_configurable=False),
        ToolSpec(compare_identifications, title="Compare listed items", group="Answers", phases=QA_PHASES),
        # Capability flag: photos are read by program logic in the upload step (ChatService.submit_photos,
        # app/agent/vision.py), never by a model's tool call.
        ToolSpec(None, name="analyze_photo", cost="llm", title="Identification by photo", group="Photos",
                 available=lambda deployment: bool(deployment.get("image_recognition"))),
        # Capability flag: Wikimedia Commons and the museum sources, searched by the graph (app/tools/graph.py).
        ToolSpec(None, name="find_pictures", cost="external", title="Open-licence pictures (Wikimedia Commons, "
                 "museums)", group="Pictures"),
        ToolSpec(compare_with_photo, cost="external", title="Photo similarity", group="AI ranking",
                 user_configurable=False),
        ToolSpec(score_parameters, title="Fit to the description", group="AI ranking", user_configurable=False),
        ToolSpec(search_free_pictures, cost="external", title="Free pictures by AI search", group="AI ranking",
                 requires=("find_pictures",), user_configurable=False),
        ToolSpec(finish_ranking, title="Rank the results", group="AI ranking", user_configurable=False),
        ToolSpec(search_again, cost="catalog", title="One more search after an unclear result", group="AI review",
                 requires=("search_catalog",), available=has_catalog, user_configurable=False),
        ToolSpec(ask_before_showing, title="Ask before showing unclear results", group="AI review",
                 user_configurable=False),
        ToolSpec(show_results, title="Show the results", group="AI review", user_configurable=False),
        ToolSpec(write_history_intros, cost="llm", title="Short history of each result", group="Customer goals",
                 phases=QA_PHASES, user_configurable=False),
        ToolSpec(write_history, cost="llm", title="History of a result", group="Customer goals", phases=QA_PHASES,
                 user_configurable=False),
        ToolSpec(search_tavily_offers, cost="external", title="Shop offers (Tavily)", group="Customer goals",
                 phases=QA_PHASES, user_configurable=False),
        ToolSpec(search_openrouter_offers, cost="external", title="Shop offers (OpenRouter web search)",
                 group="Customer goals", phases=QA_PHASES, user_configurable=False),
        ToolSpec(finish_goals, title="Finish the customer's goals", group="Customer goals", user_configurable=False),
    ):
        registry.register(spec)
    return registry


# --- Tool groups: the tools each agent may be offered ----------------------------------------------------------------
# The registry still decides per run (deployment, phase); each agent refuses a tool outside its
# group: app/agent/search_agent.py and app/agent/ranking_agent.py `run`, app/agent/qa_agent.py (LangChain's agent runs
# only the tools it was given). convert_calendar_year is the example plugin (app/plugins/calendar_years.py).
SEARCH_AGENT_TOOLS = ("resolve_country", "search_issuer_knowledge", "resolve_currency",
                      "search_theme_knowledge", "search_catalog", "search_by_catalog_number", "ask_customer",
                      "finish_without_catalog", "convert_calendar_year")
RANKING_AGENT_TOOLS = ("compare_with_photo", "score_parameters", "search_free_pictures", "finish_ranking")
REVIEW_AGENT_TOOLS = ("search_again", "ask_before_showing", "show_results")
SHOP_TOOLS = ("search_tavily_offers", "search_openrouter_offers")
GOAL_TOOLS = ("write_history_intros", "write_history", *SHOP_TOOLS)
# Without get_identification and search_issuer_knowledge: the goals agent's brief already carries our identification,
# so in measured runs it never called them; leaving them out saves about 250 tokens a call.
GOAL_AGENT_TOOLS = (*GOAL_TOOLS, "finish_goals")
QA_TOOLS = ("get_identification", "compare_identifications", "search_issuer_knowledge", "resolve_currency",
            "convert_calendar_year", *GOAL_TOOLS)
