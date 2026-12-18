"""The dialogue as a LangGraph StateGraph (diagram and description: docs/agent-graph.md).

One run = one customer action: creating the chat, clicking a button or sending a message. The state of a chat is
kept by the checkpointer (thread id = chat id); `phase` says where the dialogue is:
choose_kind -> choose_method -> describe (-> choose_period) -> results -> selected.

Numista data never enters the state: the catalog search writes it to the chat's short-term memory and returns only
item ids; replies keep only references (app/agent/render.py).
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Checkpointer

from app.agent import countries, lookup, overview, pictures, prompts, render
from app.agent.catalog import Catalog, CatalogError, numista_url
from app.agent.compare import Comparator
from app.agent.llm import Brain
from app.agent.memory import ShortTermMemory
from app.agent.middleware import QAContext
from app.agent.periods import find_period, search_years
from app.agent.results import ResultsStore
from app.agent.schemas import (
    CurrencyOverview,
    Identification,
    InputAnalysis,
    ItemDetails,
    Picture,
    ResultRef,
    SearchCriteria,
)
from app.domain.place_context import read_place_context
from app.knowledge.retriever import search_knowledge
from app.services import budget, evaluation
from app.tools import build_registry, search_agent
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry
from app.tools.search_agent import SearchJob
from app.agent.state import (
    MAX_CLARIFICATION_ROUNDS,
    MAX_RESULTS_SHOWN,
    MIN_SPECIFICITY_TO_SEARCH,
    ChatContext,
    SearchState,
)

SEARCH_LIMIT = MAX_RESULTS_SHOWN * 3  # more than shown: "too many" asks for details first
AFTER_RESULTS = ("results", "selected")  # "selected": chats from before the list kept its details folded


@dataclass
class Dependencies:
    brain: Brain
    tools: dict[str, BaseTool]
    store: ResultsStore  # every result shown, with its visibility (Found list)
    qa_agent: object  # compiled create_agent graph (anything with .invoke(input, context=...))
    catalog: Catalog
    memory: ShortTermMemory
    comparator: Comparator
    # Wikimedia Commons pictures vs Numista's (app/agent/picture_check.py): (pictures, Numista picture links) ->
    # (the pictures that look alike, a verdict for the log). The default keeps them all (tests, no network).
    pictures_check: Callable[[list[Picture], list[str]], tuple[list[Picture], str]] = field(
        default=lambda found, numista: (found, ""))
    registry: ToolRegistry = field(default_factory=build_registry)  # typed tools and plugins (app/tools)
    search_model: object | None = None  # a chat model with bind_tools: the tool-calling search step (None: plans)
    knowledge: Callable[..., list[dict]] = search_knowledge  # our reference notes (app/knowledge)
    # True: the list is published first and the page asks for the Commons pictures afterwards (production).
    lazy_pictures: bool = False


def attach_pictures(deps: Dependencies, state: dict, chat_id: str, enabled: frozenset[str]) -> dict:
    """Wikimedia Commons pictures for the shown items (the `find_pictures` tool), searched with our own data only
    (the items' names from our LLM, the currency's names), matched to the items locally by their file names and then
    compared with Numista's pictures (in memory only): a picture that looks different is never used (rejected), one
    that could not be compared is "unverified" and never replaces a catalog picture on the page.
    Used by the graph node, or after the list is published (`ChatService.enrich_pictures`)."""
    refs = [ResultRef(**r) for r in state.get("results", [])]
    if "find_pictures" not in enabled:  # switched off (or local-only mode): no Commons request
        return {"picture_search": {"skipped": "switched off"}}
    shown = refs if state.get("overview") else refs[:MAX_RESULTS_SHOWN]
    plan = state.get("overview_plan") if state.get("overview") else None
    info = CurrencyOverview(**plan["info"]) if plan and plan.get("info") else None
    named = list({r.identification.title: r.identification for r in shown if r.identification}.values())
    queries = pictures.queries(state["item_kind"], named, SearchCriteria(**state.get("criteria", {})), info)
    turn = budget.current()
    if turn is not None and queries:
        allowed = max(0, min(len(queries), turn.remaining("picture_queries")))
        queries = queries[:allowed]
        if allowed:
            turn.charge("picture_queries", allowed)
    found = [Picture(**p) for p in deps.tools["find_pictures"].invoke({"queries": queries})] if queries else []
    checked: dict[str, str] = {}
    rejected = 0
    for ref in shown:
        item = deps.memory.get(chat_id, ref.id)
        if item is None:
            continue
        fitting = pictures.fitting(item, found)
        kept, verdict = deps.pictures_check(fitting, item.image_urls) if fitting else ([], "")
        rejected += len(fitting) - len(kept)
        state_of = "verified" if verdict and not verdict.startswith("not checked") else "unverified"
        ref.pictures = [p.model_copy(update={"check": state_of}) for p in pictures.front_and_back(kept)]
        if verdict:
            checked[ref.numista_id] = verdict
    return {"results": [r.model_dump() for r in refs],
            "picture_search": {"queries": queries, "files": len(found), "checked": checked, "rejected": rejected}}


def plans_left(state: dict) -> bool:
    """Is there a planned lookup not tried yet ("One more search")?"""
    done = set(state.get("plans_done") or [])
    return any(i not in done for i in range(len(state.get("search_plans") or [])))


# --- Helpers -------------------------------------------------------------------------------------------------
def _say(text: str) -> dict:
    return {"messages": [AIMessage(text, id=str(uuid.uuid4()))]}


ENGLISH_MARKERS = {"it", "says", "say", "the", "a", "an", "is", "on", "with", "note", "coin", "banknote", "from",
                   "written", "reads", "printed", "text", "and", "of", "in", "there", "has", "my", "this", "front",
                   "back", "side", "words", "inscription", "what", "which"}


def looks_english(text: str) -> bool:
    """Local check before any LLM call: mostly non-Latin letters (Cyrillic, Greek, CJK, ...) is not English, unless
    the message is written in English and quotes an inscription ("it says Національний банк України on it").
    Latin-script languages (German, Polish, ...) are recognised by the analyzer."""
    letters = [c for c in text if c.isalpha()]
    latin = sum(1 for c in letters if ord(c) < 0x250)
    if not letters or latin / len(letters) >= 0.5:
        return True
    english = [w for w in re.findall(r"[A-Za-z]+", text) if w.lower() in ENGLISH_MARKERS]
    return len(english) >= 2


def _analysis(state: SearchState) -> InputAnalysis:
    return InputAnalysis(**state["analysis"])


def _criteria(state: SearchState) -> SearchCriteria:
    return SearchCriteria(**state.get("criteria", {}))


def _last_customer_text(state: SearchState) -> str:
    return next((str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")


def shown(state: SearchState) -> dict[int, ResultRef]:
    """The result list as shown: list number -> reference. Numbers stay the same for the whole result."""
    shown = state.get("results", []) if state.get("overview") else state.get("results", [])[:MAX_RESULTS_SHOWN]
    refs = [ResultRef(**r) for r in shown]  # a currency overview shows its whole list
    return {ref.number: ref for ref in refs}


def _on_screen(state: SearchState) -> dict[int, ResultRef]:
    """What numbers in the customer's message refer to: the items of the list."""
    return shown(state) if state.get("phase") in AFTER_RESULTS else {}


def _with_match(fetched: ItemDetails, known: ItemDetails | None) -> ItemDetails:
    """Keep the local match score of the search when the full details are fetched later."""
    return fetched.model_copy(update={"match": known.match}) if known else fetched


def unavailable_reply(error: CatalogError) -> str:
    """Our own message for a catalog that cannot be used now (never the raw exception)."""
    reason = getattr(error, "reason", "")
    if reason.startswith("quota_") or reason == "rate_limited":
        return prompts.CATALOG_PAUSED
    if reason.startswith("budget_"):
        return prompts.CATALOG_BUDGET
    return prompts.SEARCH_FAILED


def build_graph(deps: Dependencies, checkpointer: Checkpointer = None):
    def save_results(state: SearchState, runtime: Runtime[ChatContext], refs: list[ResultRef]) -> None:
        """A list shown: saved (our own data only) as the chat's visible outcome."""
        deps.store.add(runtime.context.chat_id, runtime.context.user_id, state["item_kind"], refs)

    def clarify(state: SearchState, reason: str) -> dict:
        # Words several issuers print ("Banco Nacional"): our reference note is the informative question (no LLM).
        if question := ambiguous_issuer(_criteria(state)):
            return _say(question)
        return _say(deps.brain.clarification_question(state["item_kind"], _criteria(state), reason))

    def find_places(text: str, criteria: SearchCriteria) -> dict:
        return deps.tools["find_country"].invoke(
            {"text": text, "year_from": criteria.year_from, "year_to": criteria.year_to})

    def fuzzy_place(text: str, criteria: SearchCriteria) -> dict | None:
        """A misspelt country name ("Ukrane"): one clear close match among single-word country names (local)."""
        code = countries.fuzzy_country(text)
        if code is None:
            return None
        return {"countries": [code], "regions": [],
                "related_countries": countries.related_for([code], criteria.year_from, criteria.year_to)}

    def ambiguous_issuer(criteria: SearchCriteria) -> str | None:
        """Words that several issuers print ("Banco Nacional") and no country: ask before spending a request."""
        if criteria.countries or criteria.regions:
            return None
        words = " ".join(v for v in (criteria.place_text, criteria.currency, *criteria.other) if v)
        if not words.strip():
            return None
        top = next(iter(deps.knowledge(words, criteria.year_from, criteria.year_to, 1)), None)
        if top and top.get("kind") == "disambiguation" and "exact" in top.get("matched_by", []):
            return prompts.AMBIGUOUS_ISSUER.format(title=top["title"], text=top["text"],
                                                   source=top["sources"][0]["title"])
        return None

    def country_codes(text: str, year_from: int | None, year_to: int | None) -> list[str]:
        return deps.tools["find_country"].invoke({"text": text, "year_from": year_from, "year_to": year_to})["countries"]

    # --- Nodes: start of a chat, buttons (program logic, no LLM) ----------------------------------------------
    def ask_item_kind(state: SearchState) -> dict:
        """The first message of a chat, before any customer input. The page shows the Banknote / Coin buttons."""
        return {**_say(prompts.WELCOME), "phase": "choose_kind"}

    def set_item_kind(state: SearchState) -> dict:
        """A click on Banknote or Coin: the kind came with the run's input."""
        return {"phase": "choose_method"}

    def ask_method(state: SearchState) -> dict:
        """The page shows the Photo (not available yet) / Description buttons."""
        return _say(prompts.ASK_METHOD.format(kind=state["item_kind"]))

    def set_method(state: SearchState) -> dict:
        return {"phase": "describe"}

    def ask_description(state: SearchState) -> dict:
        return _say(prompts.ASK_DESCRIPTION.format(kind=state["item_kind"]))

    def ask_period(state: SearchState) -> dict:
        """Once per chat, when the description has no period: buttons Modern / Old / I don't know (the customer
        may also type the years)."""
        return {**_say(prompts.ASK_PERIOD.format(kind=state["item_kind"])), "phase": "choose_period",
                "period_asked": True}

    def set_period(state: SearchState) -> dict:
        """A click on Modern / Old / I don't know: program logic, no LLM."""
        era = {"modern": "current", "old": "old", "unknown": "unknown"}[state["period_choice"]]
        criteria = _criteria(state).model_copy(update={"era": era})
        return {"criteria": criteria.model_dump(), "period_choice": None, "phase": "describe"}

    def ask_years(state: SearchState) -> dict:
        return _say(prompts.ASK_YEARS)

    # --- Nodes: reading a message -----------------------------------------------------------------------------
    def reply_not_english(state: SearchState) -> dict:
        return _say(prompts.NOT_ENGLISH)

    def analyze_input(state: SearchState) -> dict:
        items = "; ".join(
            f"{n}: {r.identification.title if r.identification else 'catalog item ' + r.numista_id}"
            for n, r in _on_screen(state).items()
        )
        analysis = deps.brain.analyze(state["messages"], state["phase"], state.get("item_kind"), items)
        return {"analysis": analysis.model_dump(), "search_failed": False}

    def defect_notice(state: SearchState) -> dict:
        analysis = _analysis(state).model_copy(update={"mentions_defect": False})
        return {**_say(prompts.DEFECT_NOTICE), "analysis": analysis.model_dump()}

    def reply_off_topic(state: SearchState) -> dict:
        return _say(prompts.OFF_TOPIC.format(target=state["item_kind"]))

    def merge_criteria(state: SearchState) -> dict:
        """Adds the message's details. The place comes from the local country finder (tool find_country) on the
        customer's own words; the LLM's reading of the place is only used when the finder recognises nothing."""
        update = _analysis(state).criteria_update
        criteria = _criteria(state).merged(update)
        period = find_period(_last_customer_text(state))  # local reading wins over the LLM's
        if period:
            criteria = criteria.with_period(period.year_from, period.year_to, period.era, period.approximate)
        text = _last_customer_text(state)
        context = read_place_context(text)  # "bought it in Germany", "not Russian": not the issuer
        ruled_out = [*context.negated, *([update.not_place] if update and update.not_place else [])]
        excluded = [c for word in ruled_out for c in find_places(word, criteria)["countries"]]
        places = find_places(context.issuer_text, criteria)
        if not (places["countries"] or places["regions"]) and update and update.place:
            places = find_places(update.place, criteria)
        if not (places["countries"] or places["regions"]) and context.issuer_text:
            places = fuzzy_place(context.issuer_text, criteria) or places  # "Ukrane"
        places = {**places, "countries": [c for c in places["countries"] if c not in excluded],
                  "related_countries": [c for c in places["related_countries"] if c not in excluded]}
        kept_out = [c for c in dict.fromkeys([*criteria.excluded_countries, *excluded]) if c not in places["countries"]]
        acquired = context.acquired_in[0] if context.acquired_in else (update.bought_in if update else None)
        criteria = criteria.model_copy(update={"excluded_countries": kept_out,
                                               "bought_in": acquired or criteria.bought_in})
        if places["countries"] or places["regions"]:
            criteria = criteria.with_place(places["countries"], places["related_countries"], places["regions"], None)
        elif update and update.place:  # not a place we know (a fantasy name, a typo): kept as the customer said it
            criteria = criteria.with_place([], [], [], update.place)
        elif criteria.countries:  # no new place: the related countries may change with new years
            related = countries.related_for(criteria.countries, criteria.year_from, criteria.year_to)
            criteria = criteria.model_copy(update={"related_countries": related})
        result = {"criteria": criteria.model_dump()}
        if state["phase"] == "choose_period":  # typed instead of clicking: the answer to the period question
            result["phase"] = "describe"
        if state["phase"] in AFTER_RESULTS:  # more details after a result: a fresh list follows
            result |= {"selected_item_ids": [], "pending_question": None}
        return result

    def reject_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Leaves out the items named, or the ones marked "mine". "None of these" about the whole list rejects nothing:
        the new details decide (the customer may be wrong about an item that matches them)."""
        screen = _on_screen(state)
        named = [screen[n].id for n in _analysis(state).selected_numbers if n in screen]
        alone = [ref.id for ref in screen.values()] if len(screen) == 1 else []  # "not this one": the only result
        rejected = named or list(state.get("selected_item_ids", [])) or alone  # or the one(s) marked "mine"
        deps.store.hide(runtime.context.chat_id, rejected)
        return {"rejected_item_ids": [*state.get("rejected_item_ids", []), *rejected],
                "selected_item_ids": [], "pending_question": None}

    def ask_more_details(state: SearchState) -> dict:
        return clarify(state, prompts.REASON_REJECTED)

    def ask_clarification(state: SearchState) -> dict:
        too_many = len(state.get("catalog_hits", [])) > MAX_RESULTS_SHOWN
        reason = prompts.REASON_TOO_MANY if too_many else prompts.REASON_TOO_BROAD
        return {**clarify(state, reason), "clarification_rounds": state.get("clarification_rounds", 0) + 1}

    # --- Nodes: search ----------------------------------------------------------------------------------------
    def identify_item(state: SearchState) -> dict:
        """The LLM's own identification from the customer's description: no catalog data involved."""
        found = deps.brain.identify(state["item_kind"], _criteria(state))
        return {"identifications": [i.model_dump() for i in found]}

    def search_catalog(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """ONE catalog lookup per turn (app/agent/lookup.py). With a tool-calling model and several options, the
        model chooses (app/tools/search_agent.py: local tools first, then one catalog tool); otherwise the best plan
        (fast path). The other plans are kept for an explicit "one more search". The data goes to the chat's
        short-term memory; the state only gets item ids, how they were found and our plans."""
        return run_search(state, runtime, more=False)

    def search_more(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The customer asked for one more search: the next plan not tried yet (one request)."""
        return run_search(state, runtime, more=True) | {"more_search": None}

    def run_search(state: SearchState, runtime: Runtime[ChatContext], more: bool) -> dict:
        criteria = _criteria(state)
        enabled = tools_on(runtime)
        if "search_catalog" not in enabled:  # local-only mode: no catalog request at all
            return {"search_failed": True, "search_error": local_only_reply(criteria), "catalog_hits": [],
                    "last_search": {"skipped": "catalog switched off (local-only mode)", "requests": 0}}
        if not more and (question := ambiguous_issuer(criteria)):  # informative question, no request
            return {"search_failed": True, "search_error": question, "catalog_hits": [],
                    "last_search": {"skipped": "ambiguous issuer: asked first", "requests": 0}}
        candidates = [Identification(**i) for i in state.get("identifications", [])]
        place_from = "customer"
        if not criteria.has_place():  # for the description search: the countries our LLM expects
            named = " ; ".join(c.country for c in candidates)
            places = find_places(named, criteria) if named else None
            if places and places["countries"]:
                criteria = criteria.with_place(places["countries"][:3], [], [], None)
                place_from = "llm identification"
        trace: list[dict] = []
        last_search = {"candidates": len(candidates), "place_from": place_from if criteria.has_place() else "none",
                       "countries": criteria.countries, "related_countries": criteria.related_countries,
                       "regions": criteria.regions, "place_text": criteria.place_text, "era": criteria.era,
                       "queries": trace}
        if more:
            plans = [lookup.Plan(**p) for p in state.get("search_plans", [])]
            done = list(state.get("plans_done") or [])
        else:
            plans = lookup.plan_searches(state["item_kind"], candidates, criteria, country_codes, trace)
            done = []
        if "search_by_catalog_number" not in enabled:  # switched off: no number plans either
            plans = [p for p in plans if p.method != lookup.BY_NUMBER]
        left = [i for i in range(len(plans)) if i not in done]
        if not left:
            return {"search_failed": False, "catalog_hits": [], "plans_done": done,
                    "last_search": last_search | {"requests": 0, "plans": len(plans), "no_plan_left": True}}
        job = SearchJob(deps.catalog, deps.comparator, state["item_kind"], candidates, criteria, plans, trace,
                        SEARCH_LIMIT, done=[])
        agent_run = None
        if not more and deps.search_model is not None and len(plans) > 1:
            context = ToolContext(user_id=runtime.context.user_id, chat_id=runtime.context.chat_id,
                                  phase=state.get("phase") or "describe", enabled=enabled,
                                  revision=state.get("result_revision", 0),
                                  services={"knowledge": deps.knowledge})
            agent_run = search_agent.run(deps.search_model, deps.registry, context, job)
            last_search["agent"] = agent_run.to_dict() | {"tool_calls": context.calls}
        if not job.searched:  # fast path: the best plan (or the next one for "one more search")
            try:
                job.run_option(left[0])
            except ToolRefused:
                pass
        done = done + job.done
        if job.error is not None:
            return {"search_failed": True, "search_error": unavailable_reply(job.error), "plans_done": done,
                    "search_plans": [p.to_dict() for p in job.plans],
                    "last_search": last_search | {"error": getattr(job.error, "reason", "unavailable")}}
        hits, plans = job.hits, job.plans
        rejected = set(state.get("rejected_item_ids", []))
        excluded = set(criteria.excluded_countries)
        kept = [h for h in hits if h.item.id not in rejected
                and countries.identify_issuer(h.item.country) not in excluded]
        deps.memory.put(runtime.context.chat_id, [h.item for h in kept])
        found_by: dict[str, int] = {}
        for hit in kept:
            found_by[hit.found_by] = found_by.get(hit.found_by, 0) + 1
        return {"catalog_hits": [{"id": h.item.id, "found_by": h.found_by, "identification": h.identification}
                                 for h in kept],
                "search_plans": [p.to_dict() for p in plans], "plans_done": done, "search_error": None,
                "last_search": last_search | {"requests": len([q for q in trace if "hits" in q]), "plans": len(plans),
                                              "plan": done[-1] if done else None, "found_by": found_by,
                                              "left_out": len(hits) - len(kept)}}

    def compare_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Local ranking by independent evidence (no LLM call, app/services/evaluation.py): the customer's criteria
        first, our model's hypotheses only on what the customer did not state, the model's order as a tie-breaker.
        The evidence stays with the record in short-term memory; the state gets the coarse confidence only."""
        candidates = [Identification(**i) for i in state.get("identifications", [])]
        criteria, chat_id = _criteria(state), runtime.context.chat_id
        entries, links, found = [], {}, {}
        for position, hit in enumerate(state.get("catalog_hits", [])):
            item = deps.memory.get(chat_id, hit["id"])
            if item is None:
                continue
            index = hit["identification"]
            pool = [candidates[index]] if index is not None and index < len(candidates) else candidates
            [comparison] = deps.comparator.compare(pool, [item]) if pool else [None]
            linked = None
            if comparison is not None and comparison.identification is not None:
                linked = index if index is not None else comparison.identification
            links[item.id], found[item.id] = linked, hit["found_by"]
            prior = linked if linked is not None else len(candidates) + position
            entries.append((item, linked, prior))
        ranked, outcome = evaluation.evaluate(entries, criteria, candidates, state["item_kind"])
        items = {item.id: item for item, _, _ in entries}
        revision = state.get("result_revision", 0) + 1
        refs = []
        for number, r in enumerate(ranked[:SEARCH_LIMIT], 1):
            item = items[r.item_id]
            deps.memory.put(chat_id, [item.model_copy(update={"match": evaluation.match_info(r)})])
            numista_id = item.catalog_ids.numista or item.id
            linked = links[item.id]
            refs.append(ResultRef(
                id=item.id, number=number, kind=item.kind, numista_id=numista_id,
                url=numista_url(numista_id, item.kind),
                identification=candidates[linked] if linked is not None else None,
                found_by=found[item.id], confidence=r.confidence, revision=revision))
        return {"results": [r.model_dump() for r in refs], "results_saved": False, "overview": False,
                "search_outcome": outcome, "result_revision": revision}

    def name_items(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Every shown item gets a name of our own (saved in Found instead of Numista's title): an item the LLM
        identification does not cover is compared locally with our LLM's list of the currency's notes. The overview
        has that list already; a search asks our LLM for it only if some shown item has no name (no catalog data
        goes to the LLM: only the customer's criteria)."""
        refs = [ResultRef(**r) for r in state.get("results", [])]
        shown = refs if state.get("overview") else refs[:MAX_RESULTS_SHOWN]
        unnamed = [ref for ref in shown if ref.identification is None]
        if not unnamed:
            return {"naming": {"unnamed": 0}}
        plan = state.get("overview_plan") if state.get("overview") else None
        asked_llm = not (plan and plan.get("info"))
        info = deps.brain.overview(state["item_kind"], _criteria(state)) if asked_llm else CurrencyOverview(**plan["info"])
        notes = info.identifications() if info else []
        named = 0
        for ref in unnamed:
            item = deps.memory.get(runtime.context.chat_id, ref.id)
            if item is None or not notes:
                continue
            [comparison] = deps.comparator.compare(notes, [item])
            if comparison.identification is not None:
                ref.identification = notes[comparison.identification]
                named += 1
        return {"results": [r.model_dump() for r in refs],
                "naming": {"unnamed": len(unnamed), "named": named, "asked_llm": asked_llm, "llm_notes": len(notes)}}

    def find_pictures(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """After the Numista lookup (when pictures are not loaded lazily by the page): Commons pictures."""
        return attach_pictures(deps, state, runtime.context.chat_id, tools_on(runtime))

    def name_currency(state: SearchState) -> dict:
        """A currency in general: all its banknotes / coins in one list (app/agent/overview.py). Here our LLM names
        the currency, its country, years and notes; then ONE Numista request (`browse_currency`), the names and the
        pictures (`name_items`, `find_pictures`) and the list (`present_overview`)."""
        criteria = _criteria(state)
        info = deps.brain.overview(state["item_kind"], criteria)
        this_year = date.today().year
        if criteria.year_from or criteria.year_to or criteria.era in ("current", "old"):
            year_from, year_to = search_years(criteria.year_from, criteria.year_to, criteria.era, this_year)
        elif info is not None and (info.year_from or info.year_to):
            year_from, year_to = info.year_from or info.year_to, info.year_to or this_year
        else:
            year_from, year_to = None, None
        country = (info.country if info else "") or criteria.place_text or ""
        codes = criteria.countries or (country_codes(country, year_from, year_to) if country else [])
        if not (codes or country):
            return {**_say(prompts.OVERVIEW_NEED_PLACE), "overview_plan": None}
        return {"overview_plan": {"info": info.model_dump() if info else None, "country": country, "codes": codes,
                                  "years": [year_from, year_to]}}

    def browse_currency(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The one Numista request of an overview; program logic keeps the currency's items, sorted by face value.
        The data goes to the short-term memory; the state gets the item ids (as the new result list) only."""
        plan, kind, criteria = state["overview_plan"], state["item_kind"], _criteria(state)
        info = CurrencyOverview(**plan["info"]) if plan["info"] else None
        year_from, year_to = plan["years"]
        trace: list[dict] = []
        last_search = {"overview": plan["info"], "countries": plan["codes"], "years": plan["years"], "queries": trace}
        if "browse_currency" not in tools_on(runtime):  # switched off (or local-only mode): no catalog request
            return {"search_failed": True, "search_error": local_only_reply(criteria),
                    "last_search": last_search | {"skipped": "catalog switched off", "requests": 0}}
        try:
            items = deps.catalog.browse(kind, plan["codes"], plan["country"], year_from, year_to, trace)
        except CatalogError as error:
            return {"search_failed": True, "search_error": unavailable_reply(error),
                    "last_search": last_search | {"error": getattr(error, "reason", "unavailable")}}
        names = [*(info.catalog_words if info else []), *([info.currency] if info else []),
                 *([criteria.currency] if criteria.currency else [])]
        rejected = set(state.get("rejected_item_ids", []))
        kept = overview.by_face_value([i for i in overview.of_currency(items, names) if i.id not in rejected])
        last_search |= {"requests": len([q for q in trace if "hits" in q]), "found": len(items), "kept": len(kept)}
        if not kept:
            return {"search_failed": False, "last_search": last_search, "catalog_hits": []}
        deps.memory.put(runtime.context.chat_id, kept)
        refs = []
        revision = state.get("result_revision", 0) + 1
        for number, item in enumerate(kept, 1):
            numista_id = item.catalog_ids.numista or item.id
            refs.append(ResultRef(id=item.id, number=number, kind=item.kind, numista_id=numista_id,
                                  url=numista_url(numista_id, item.kind), found_by="currency overview",
                                  revision=revision))
        return {"search_failed": False, "last_search": last_search, "catalog_hits": [{"id": i.id} for i in kept],
                "results": [r.model_dump() for r in refs], "results_saved": False, "overview": True,
                "result_revision": revision}

    def report_no_overview(state: SearchState) -> dict:
        return _say(prompts.OVERVIEW_NOTHING.format(kinds_lower=f"{state['item_kind']}s"))

    def present_overview(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The overview's list: every value (not limited to MAX_RESULTS_SHOWN), all of it in Found: the customer
        asked about the collection, so no "This is mine" buttons (saying so in the chat still narrows Found)."""
        plan, kind, chat_id = state["overview_plan"], state["item_kind"], runtime.context.chat_id
        refs = [ResultRef(**r) for r in state["results"]]
        deps.store.add(chat_id, runtime.context.user_id, kind, refs)  # the whole collection goes to Found
        info = CurrencyOverview(**plan["info"]) if plan["info"] else None
        year_from, year_to = plan["years"]
        intro = prompts.OVERVIEW_INTRO.format(
            kinds=f"{kind.capitalize()}s",
            currency=(info.currency if info else _criteria(state).currency) or "currency",
            country=plan["country"] or ", ".join(plan["codes"]), years=overview.years_text(year_from, year_to))
        footer = prompts.OVERVIEW_FOOTER.format(kinds_lower=f"{kind}s")
        # Honest coverage: one page. "More" only when the catalog's own total says so; otherwise unknown.
        coverage = next((q.get("coverage") for q in state.get("last_search", {}).get("queries", []) if "hits" in q),
                        "unknown")
        if coverage == "partial":
            footer += " " + prompts.OVERVIEW_PARTIAL
        elif coverage == "unknown" and state.get("last_search", {}).get("found", 0) >= overview.PAGE_SIZE:
            footer += " " + prompts.OVERVIEW_ONE_PAGE
        message = render.results_message(refs, kind, intro, footer, mine_buttons=False,
                                         revision=state.get("result_revision", 0))
        return {"messages": [message], "phase": "results", "published_revision": state.get("result_revision", 0),
                "results_saved": True, "selected_item_ids": [], "identifications": [], "catalog_hits": []}

    def report_search_error(state: SearchState) -> dict:
        return _say(state.get("search_error") or prompts.SEARCH_FAILED)

    def report_no_results(state: SearchState) -> dict:
        if state.get("last_search", {}).get("no_plan_left"):
            return _say(prompts.NO_MORE_SEARCHES.format(kind=state["item_kind"]))
        text = prompts.NO_RESULTS.format(kind=state["item_kind"])
        if more_plans(state):
            text += "\n\n" + prompts.MORE_SEARCH_OFFER
        return {**_say(text), "phase": "describe" if state.get("phase") not in AFTER_RESULTS else state["phase"]}

    def present_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The list: every item with its details folded ("More details", fetched when opened). The whole list is
        the answer and goes to Found; "This is mine" (a button or a message) narrows Found to that item."""
        refs = list(shown(state).values())
        save_results(state, runtime, refs)
        footer = prompts.RESULTS_FOOTER
        if state.get("search_outcome") == "weak":
            footer = prompts.RESULTS_WEAK + "\n\n" + footer
        if more_plans(state):
            footer += "\n\n" + prompts.MORE_SEARCH_OFFER
        message = render.results_message(refs, state["item_kind"], footer=footer,
                                         revision=state.get("result_revision", 0), more_search=more_plans(state))
        return {"messages": [message], "phase": "results", "selected_item_ids": [], "results_saved": True,
                "published_revision": state.get("result_revision", 0)}

    def mark_mine(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """"This is mine": a button (program logic, no LLM) or a message ("number 3 is mine"). Found keeps only
        those items of the list; the list stays, the conversation goes on."""
        listed = shown(state)
        numbers = [state["mine_number"]] if state.get("mine_number") else _analysis(state).selected_numbers
        if len(listed) == 1 and not numbers:
            numbers = list(listed)  # "this is it" about the only item
        mine = [listed[n] for n in dict.fromkeys(numbers) if n in listed]
        if not mine:
            return {**_say(prompts.WHICH_IS_YOURS.format(numbers=", ".join(map(str, listed)))), "mine_number": None}
        deps.store.choose(runtime.context.chat_id, [ref.id for ref in mine])
        names = ", ".join(render.own_name(ref) for ref in mine)
        return {**_say(prompts.MINE_SAVED.format(names=names, kind=state["item_kind"])), "mine_number": None,
                "selected_item_ids": [ref.id for ref in mine]}

    def answer_question(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The question-answering agent gets only our own data: numbers, N# and our LLM identification (on demand,
        through its tools, which follow the customer's switches)."""
        screen = _on_screen(state)
        analysis = _analysis(state)
        focus = () if analysis.refers_to_all else tuple(n for n in analysis.selected_numbers if n in screen)
        selected = set(state.get("selected_item_ids", []))
        context = QAContext(
            kind=state["item_kind"],
            numbers=tuple(screen),
            selected_numbers=tuple(n for n, r in screen.items() if r.id in selected),
            facts={n: {"numista_id": r.numista_id, "found_by": r.found_by, "confidence": r.confidence,
                       "our_identification": r.identification.model_dump(exclude_none=True) if r.identification
                       else None, "provenance": "our model's hypothesis, not verified by the catalog"}
                   for n, r in screen.items()},
            focus_numbers=focus,
            question=state.get("pending_question"),
            user_id=runtime.context.user_id, chat_id=runtime.context.chat_id,
            phase=state.get("phase") or "results", enabled_tools=tools_on(runtime),
        )
        conversation = [m for m in state["messages"] if isinstance(m, (HumanMessage, AIMessage))]
        result = deps.qa_agent.invoke({"messages": conversation}, context=context)
        return {**_say(str(result["messages"][-1].content)), "pending_question": None}

    def suggest_new_chat(state: SearchState) -> dict:
        return _say(prompts.NEW_CHAT.format(kind=state["item_kind"]))

    def finish(state: SearchState) -> dict:
        return _say(prompts.FINISH)

    def more_plans(state: SearchState) -> bool:
        return plans_left(state)

    def tools_on(runtime: Runtime[ChatContext]) -> frozenset[str]:
        """The customer's tool switches (from the server, per run); None in the context: the defaults."""
        chosen = runtime.context.tools
        return chosen if chosen is not None else deps.registry.enabled({}, {})

    def local_only_reply(criteria: SearchCriteria) -> str:
        words = " ".join(v for v in (criteria.place_text, criteria.currency, criteria.denomination,
                                     *criteria.other) if v)
        notes = deps.knowledge(words, criteria.year_from, criteria.year_to, 2) if words.strip() else []
        notes = [n for n in notes if n.get("kind") != "country" or len(notes) == 1]
        if not notes:
            return f"{prompts.LOCAL_ONLY} {prompts.LOCAL_ONLY_NOTHING}"
        lines = [f"- **{n['title']}**: {n['text']} (Source: {n['sources'][0]['title']})" if n.get("sources")
                 else f"- **{n['title']}**: {n['text']}" for n in notes]
        return "\n".join([prompts.LOCAL_ONLY, "", prompts.LOCAL_ONLY_NOTES, *lines, "", prompts.LOCAL_ONLY_NOTHING])

    # --- Routing ---------------------------------------------------------------------------------------------
    def route_start(state: SearchState) -> str:
        """No input yet: greet and offer the buttons. A button click: program logic. Text: checked, then the LLM.
        (ChatService only runs the graph with a valid kind / method in the button phases.)"""
        if not state.get("messages"):
            return "ask_item_kind"
        if state.get("phase") == "choose_kind":
            return "set_item_kind"
        if state.get("phase") == "choose_method":
            return "set_method"
        if state.get("phase") == "choose_period" and state.get("period_choice"):
            return "set_period"
        if state.get("phase") in AFTER_RESULTS and state.get("mine_number"):
            return "mark_mine"  # the "This is mine" button
        if state.get("more_search"):
            return "search_more"  # the "one more search" button: exactly one more lookup
        return "analyze_input" if looks_english(_last_customer_text(state)) else "reply_not_english"

    def route_after_analysis(state: SearchState) -> str:
        analysis = _analysis(state)
        phase = state["phase"]
        if analysis.intent == "not_english":
            return "reply_not_english"
        if analysis.mentions_defect:
            return "defect_notice"
        if analysis.intent == "off_topic":
            return "reply_off_topic"
        if phase in ("describe", "choose_period"):  # choose_period: the years typed instead of a click
            return "merge_criteria"
        fixed = {"new_search": "suggest_new_chat", "finish": "finish", "reject": "reject_results",
                 "describe": "merge_criteria", "overview": "merge_criteria"}  # more details after a result: search again
        if analysis.intent in fixed:
            return fixed[analysis.intent]
        # After a list: "this one is mine", or a question about the items (also "tell me more about number 3").
        return "mark_mine" if analysis.intent == "select" else "answer_question"

    def route_after_reject(state: SearchState) -> str:
        return "merge_criteria" if _analysis(state).criteria_update else "ask_more_details"

    def route_after_merge(state: SearchState) -> str:
        criteria = _criteria(state)
        if state.get("analysis") and _analysis(state).intent == "overview":  # a currency in general: no period question
            return "name_currency"
        if not state.get("period_asked") and not criteria.has_period() \
                and state.get("phase") not in AFTER_RESULTS:
            return "ask_period"
        return route_to_search(state)

    def route_after_period(state: SearchState) -> str:
        return "ask_years" if _criteria(state).era == "old" else route_to_search(state)

    def route_to_search(state: SearchState) -> str:
        enough = _criteria(state).specificity() >= MIN_SPECIFICITY_TO_SEARCH
        out_of_rounds = state.get("clarification_rounds", 0) >= MAX_CLARIFICATION_ROUNDS
        return "identify_item" if enough or out_of_rounds else "ask_clarification"

    def route_after_search(state: SearchState) -> str:
        if state.get("search_failed"):
            return "report_search_error"
        return "compare_results" if state.get("catalog_hits") else "report_no_results"

    def route_after_compare(state: SearchState) -> str:
        """Too many to show: more details first (no names or pictures searched for a list nobody sees)."""
        count = len(state["results"])
        if count > MAX_RESULTS_SHOWN and state.get("clarification_rounds", 0) < MAX_CLARIFICATION_ROUNDS:
            return "ask_clarification"
        return "name_items"

    def route_after_pictures(state: SearchState) -> str:
        return "present_overview" if state.get("overview") else "present_results"

    def route_after_naming(state: SearchState) -> str:
        return "browse_currency" if state.get("overview_plan") else END

    def route_after_browse(state: SearchState) -> str:
        if state.get("search_failed"):
            return "report_search_error"
        return "name_items" if state.get("catalog_hits") else "report_no_overview"

    # --- Graph -----------------------------------------------------------------------------------------------
    graph = StateGraph(SearchState, context_schema=ChatContext)
    replies = (ask_item_kind, ask_method, ask_description, ask_period, ask_years, reply_not_english,
               reply_off_topic, ask_clarification,
               ask_more_details, report_search_error, report_no_results, present_results, mark_mine,
               present_overview, report_no_overview, answer_question, suggest_new_chat, finish)
    steps = (set_item_kind, set_method, set_period, analyze_input, defect_notice, merge_criteria, reject_results,
             identify_item, search_catalog, search_more, compare_results, name_items, find_pictures, name_currency,
             browse_currency)
    for node in (*steps, *replies):
        graph.add_node(node.__name__, node)

    after_analysis = ["reply_not_english", "defect_notice", "reply_off_topic", "merge_criteria", "reject_results",
                      "mark_mine", "answer_question", "suggest_new_chat", "finish"]
    graph.add_conditional_edges(
        START, route_start,
        ["ask_item_kind", "set_item_kind", "set_method", "set_period", "mark_mine", "search_more", "analyze_input",
         "reply_not_english"])
    graph.add_edge("set_item_kind", "ask_method")
    graph.add_edge("set_method", "ask_description")
    graph.add_conditional_edges("analyze_input", route_after_analysis, after_analysis)
    graph.add_conditional_edges("defect_notice", route_after_analysis, after_analysis[2:])
    graph.add_conditional_edges("reject_results", route_after_reject, ["merge_criteria", "ask_more_details"])
    graph.add_conditional_edges("merge_criteria", route_after_merge, ["ask_period", "name_currency", "identify_item",
                                                                      "ask_clarification"])
    graph.add_conditional_edges("set_period", route_after_period, ["ask_years", "identify_item", "ask_clarification"])
    graph.add_edge("identify_item", "search_catalog")
    for search_node in ("search_catalog", "search_more"):
        graph.add_conditional_edges(search_node, route_after_search,
                                    ["report_search_error", "report_no_results", "compare_results"])
    graph.add_conditional_edges("compare_results", route_after_compare, ["ask_clarification", "name_items"])
    # After the Numista lookup: our own names, then the Wikimedia Commons pictures (one after the other).
    graph.add_conditional_edges(
        "name_items", lambda state: route_after_pictures(state) if deps.lazy_pictures else "find_pictures",
        ["find_pictures", "present_overview", "present_results"])
    graph.add_conditional_edges("find_pictures", route_after_pictures,
                                ["present_overview", "present_results"])
    graph.add_conditional_edges("name_currency", route_after_naming, ["browse_currency", END])
    graph.add_conditional_edges("browse_currency", route_after_browse,
                                ["report_search_error", "name_items", "report_no_overview"])
    for node in replies:
        graph.add_edge(node.__name__, END)
    return graph.compile(checkpointer=checkpointer, name="banknote_search")
