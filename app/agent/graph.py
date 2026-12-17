"""The dialogue as a LangGraph StateGraph (diagram and description: docs/agent-graph.md).

One run = one customer action: creating the chat, clicking a button or sending a message. The state of a chat is
kept by the checkpointer (thread id = chat id); `phase` says where the dialogue is:
choose_kind -> choose_method -> describe (-> choose_period) -> results -> selected.

Numista data never enters the state: the catalog search writes it to the chat's short-term memory and returns only
item ids; replies keep only references (app/agent/render.py).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Checkpointer

from app.agent import countries, lookup, overview, prompts, render
from app.agent.catalog import Catalog, CatalogError, match_item, numista_url
from app.agent.compare import Comparator
from app.agent.llm import Brain
from app.agent.memory import ShortTermMemory
from app.agent.middleware import QAContext
from app.agent.periods import find_period, search_years
from app.agent.results import ResultsStore
from app.agent.schemas import (
    Identification,
    InputAnalysis,
    ItemDetails,
    ResultRef,
    SearchCriteria,
)
from app.agent.state import (
    MAX_CLARIFICATION_ROUNDS,
    MAX_RESULTS_SHOWN,
    MIN_SPECIFICITY_TO_SEARCH,
    ChatContext,
    SearchState,
)

SEARCH_LIMIT = MAX_RESULTS_SHOWN * 3  # more than shown: "too many" asks for details first


@dataclass
class Dependencies:
    brain: Brain
    tools: dict[str, BaseTool]
    store: ResultsStore  # every result shown, with its visibility (Found list)
    qa_agent: object  # compiled create_agent graph (anything with .invoke(input, context=...))
    catalog: Catalog
    memory: ShortTermMemory
    comparator: Comparator


# --- Helpers -------------------------------------------------------------------------------------------------
def _say(text: str) -> dict:
    return {"messages": [AIMessage(text, id=str(uuid.uuid4()))]}


def looks_english(text: str) -> bool:
    """Local check before any LLM call: mostly non-Latin letters (Cyrillic, Greek, CJK, ...) is not English.
    Latin-script languages (German, Polish, ...) are recognised by the analyzer."""
    letters = [c for c in text if c.isalpha()]
    latin = sum(1 for c in letters if ord(c) < 0x250)
    return not letters or latin / len(letters) >= 0.5


def _analysis(state: SearchState) -> InputAnalysis:
    return InputAnalysis(**state["analysis"])


def _criteria(state: SearchState) -> SearchCriteria:
    return SearchCriteria(**state.get("criteria", {}))


def _last_customer_text(state: SearchState) -> str:
    return next((str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")


def _shown(state: SearchState) -> dict[int, ResultRef]:
    """The result list as shown: list number -> reference. Numbers stay the same for the whole result."""
    shown = state.get("results", []) if state.get("overview") else state.get("results", [])[:MAX_RESULTS_SHOWN]
    refs = [ResultRef(**r) for r in shown]  # a currency overview shows its whole list
    return {ref.number: ref for ref in refs}


def _chosen(state: SearchState) -> dict[int, ResultRef]:
    selected = state.get("selected_item_ids", [])
    return {n: ref for n, ref in _shown(state).items() if ref.id in selected}


def _on_screen(state: SearchState) -> dict[int, ResultRef]:
    """What numbers in the customer's message refer to: the chosen items, or else the whole list."""
    if state.get("phase") == "selected":
        return _chosen(state)
    if state.get("phase") == "results":
        return _shown(state)
    return {}


def _with_match(fetched: ItemDetails, known: ItemDetails | None) -> ItemDetails:
    """Keep the local match score of the search when the full details are fetched later."""
    return fetched.model_copy(update={"match": known.match}) if known else fetched


def build_graph(deps: Dependencies, checkpointer: Checkpointer = None):
    def save_results(state: SearchState, runtime: Runtime[ChatContext], refs: list[ResultRef]) -> None:
        """A list shown: saved (our own data only) as the chat's visible outcome."""
        deps.store.add(runtime.context.chat_id, runtime.context.user_id, state["item_kind"], refs)

    def clarify(state: SearchState, reason: str) -> dict:
        return _say(deps.brain.clarification_question(state["item_kind"], _criteria(state), reason))

    def find_places(text: str, criteria: SearchCriteria) -> dict:
        return deps.tools["find_country"].invoke(
            {"text": text, "year_from": criteria.year_from, "year_to": criteria.year_to})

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
        places = find_places(_last_customer_text(state), criteria)
        if not (places["countries"] or places["regions"]) and update and update.place:
            places = find_places(update.place, criteria)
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
        if state["phase"] in ("results", "selected"):  # more details after a result: a fresh choice follows
            result |= {"selected_item_ids": [], "pending_question": None}
        return result

    def reject_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Leaves out the items named, or the chosen ones. "None of these" about the whole list rejects nothing:
        the new details decide (the customer may be wrong about an item that matches them)."""
        screen = _on_screen(state)
        named = [screen[n].id for n in _analysis(state).selected_numbers if n in screen]
        rejected = named or (list(state.get("selected_item_ids", [])) if state["phase"] == "selected" else [])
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
        """Numista lookups for our LLM's candidates (app/agent/lookup.py), the description search as the last
        resort. The data goes to the chat's short-term memory; the state only gets item ids and how they were found."""
        criteria = _criteria(state)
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
        try:
            hits = lookup.find_items(deps.catalog, deps.comparator, state["item_kind"], candidates, criteria,
                                     country_codes, trace, SEARCH_LIMIT)
        except CatalogError as error:
            return {"search_failed": True, "last_search": last_search | {"error": type(error).__name__}}
        rejected = set(state.get("rejected_item_ids", []))
        kept = [h for h in hits if h.item.id not in rejected]
        deps.memory.put(runtime.context.chat_id, [h.item for h in kept])
        found_by: dict[str, int] = {}
        for hit in kept:
            found_by[hit.found_by] = found_by.get(hit.found_by, 0) + 1
        return {"catalog_hits": [{"id": h.item.id, "found_by": h.found_by, "identification": h.identification}
                                 for h in kept],
                "last_search": last_search | {"requests": len([q for q in trace if "hits" in q]),
                                              "found_by": found_by, "left_out_as_rejected": len(hits) - len(kept)}}

    def compare_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Local confirmation and ranking (no LLM call). An item found for a candidate is compared with that
        candidate; one found by the description with all of them. Order: the LLM's most likely candidate first,
        then the stronger agreement and the closer match with the customer's description."""
        candidates = [Identification(**i) for i in state.get("identifications", [])]
        criteria = _criteria(state)
        ranked = []
        for hit in state.get("catalog_hits", []):
            item = deps.memory.get(runtime.context.chat_id, hit["id"])
            if item is None:
                continue
            item = item.model_copy(update={"match": match_item(item, criteria)})
            index = hit["identification"]
            pool = [candidates[index]] if index is not None and index < len(candidates) else candidates
            [comparison] = deps.comparator.compare(pool, [item]) if pool else [None]
            linked = None
            if comparison is not None and comparison.identification is not None:
                linked = index if index is not None else comparison.identification
            score = comparison.rank_score(item.match.score) if comparison else item.match.score
            ranked.append((linked if linked is not None else len(candidates), -score, item, comparison, linked,
                           hit["found_by"]))
        ranked.sort(key=lambda r: (r[0], r[1]))
        refs = []
        for number, (_, negative_score, item, comparison, linked, found_by) in enumerate(ranked[:SEARCH_LIMIT], 1):
            numista_id = item.catalog_ids.numista or item.id
            refs.append(ResultRef(
                id=item.id, number=number, kind=item.kind, numista_id=numista_id,
                url=numista_url(numista_id, item.kind), score=-negative_score,
                side_mismatch=item.match.side_mismatch,
                identification=candidates[linked] if linked is not None else None,
                match_score=item.match.score, agreement=comparison.agreement if comparison else 0.0,
                reasons=comparison.reasons if comparison else [], matched_sides=list(item.match.matched_sides),
                found_by=found_by,
            ))
        return {"results": [r.model_dump() for r in refs], "results_saved": False, "overview": False}

    def currency_overview(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """A currency in general: all its banknotes / coins in one list (app/agent/overview.py). Our LLM names the
        currency, its country and years; ONE Numista request gets the country's items of those years; program
        logic keeps the currency's items and sorts them by face value. Saved, but only items the customer chooses
        go to Found."""
        kind, chat_id = state["item_kind"], runtime.context.chat_id
        criteria = _criteria(state)
        info = deps.brain.overview(kind, criteria)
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
            return _say(prompts.OVERVIEW_NEED_PLACE)
        trace: list[dict] = []
        last_search = {"overview": info.model_dump() if info else None, "countries": codes,
                       "years": [year_from, year_to], "queries": trace}
        try:
            items = deps.catalog.browse(kind, codes, country, year_from, year_to, trace)  # the one request
        except CatalogError as error:
            return {**_say(prompts.SEARCH_FAILED), "last_search": last_search | {"error": type(error).__name__}}
        names = [*(info.catalog_words if info else []), *([info.currency] if info else []),
                 *([criteria.currency] if criteria.currency else [])]
        rejected = set(state.get("rejected_item_ids", []))
        kept = overview.by_face_value([i for i in overview.of_currency(items, names) if i.id not in rejected])
        last_search |= {"requests": len([q for q in trace if "hits" in q]), "found": len(items), "kept": len(kept)}
        if not kept:
            return {**_say(prompts.OVERVIEW_NOTHING.format(kinds_lower=f"{kind}s")), "last_search": last_search}
        deps.memory.put(chat_id, kept)
        refs = []
        for number, item in enumerate(kept, 1):
            numista_id = item.catalog_ids.numista or item.id
            refs.append(ResultRef(id=item.id, number=number, kind=item.kind, numista_id=numista_id,
                                  url=numista_url(numista_id, item.kind), found_by="currency overview"))
        deps.store.add(chat_id, runtime.context.user_id, kind, refs, visible=False)
        intro = prompts.OVERVIEW_INTRO.format(
            kinds=f"{kind.capitalize()}s", currency=(info.currency if info else criteria.currency) or "currency",
            country=country or ", ".join(codes), years=overview.years_text(year_from, year_to))
        footer = prompts.OVERVIEW_FOOTER.format(kinds_lower=f"{kind}s")
        if len(items) >= overview.PAGE_SIZE:
            footer += " " + prompts.OVERVIEW_PARTIAL.format(count=len(items))
        return {"messages": [render.results_message(refs, kind, intro, footer)], "phase": "results",
                "results": [r.model_dump() for r in refs], "results_saved": True, "selected_item_ids": [],
                "overview": True, "identifications": [], "catalog_hits": [], "last_search": last_search}

    def report_search_error(state: SearchState) -> dict:
        return _say(prompts.SEARCH_FAILED)

    def report_no_results(state: SearchState) -> dict:
        return {**_say(prompts.NO_RESULTS.format(kind=state["item_kind"])), "phase": "describe"}

    def present_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        refs = list(_shown(state).values())
        save_results(state, runtime, refs)
        return {"messages": [render.results_message(refs, state["item_kind"])], "phase": "results",
                "selected_item_ids": [], "results_saved": True}

    def answer_card(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """A click under the card: "Yes, this is mine" (its number) or "No, not this one" (0). Program logic, no
        LLM: the same paths as the customer saying so ("finish", or "reject": what else do you remember?)."""
        number = state.get("card_answer") or 0
        chosen = _chosen(state)
        if number in chosen:
            deps.store.choose(runtime.context.chat_id, [chosen[number].id])  # only this one stays in Found
            answer = InputAnalysis(intent="finish")
            return {"analysis": answer.model_dump(), "card_answer": None, "card_confirmed": True,
                    "selected_item_ids": [chosen[number].id]}
        return {"analysis": InputAnalysis(intent="reject").model_dump(), "card_answer": None}

    def pick_items(state: SearchState) -> dict:
        """Ticked in the result list and "Choose" clicked: program logic, no LLM. Same path as "number 2"."""
        picked = InputAnalysis(intent="select", selected_numbers=list(state.get("picked_numbers") or []))
        return {"analysis": picked.model_dump(), "picked_numbers": None}

    def select_items(state: SearchState) -> dict:
        shown = _shown(state)
        numbers = _analysis(state).selected_numbers if len(shown) > 1 else [1]  # a single result needs no choice
        chosen = [shown[n].id for n in dict.fromkeys(numbers) if n in shown]
        if not chosen:
            return _say(prompts.CHOOSE_FROM_LIST.format(numbers=", ".join(map(str, shown))))
        return {"selected_item_ids": chosen}

    def describe_items(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Cards of the chosen items. Items known only from the search list (or no longer in the short-term
        memory) are fetched from the catalog into the memory first."""
        chosen = list(_chosen(state).values())
        chat_id = runtime.context.chat_id
        for ref in chosen:
            item = deps.memory.get(chat_id, ref.id)
            if item is None or not item.short_description:
                try:
                    fetched = deps.catalog.get(ref.id)
                except CatalogError:
                    fetched = None  # the card shows our own data and the N# link
                if fetched is not None:
                    deps.memory.put(chat_id, [_with_match(fetched, item)])
        if not state.get("results_saved"):  # the single result went straight to its card: no list was saved
            save_results(state, runtime, chosen)
        deps.store.choose(chat_id, [ref.id for ref in chosen])
        # Chosen from the list by the customer: that is the answer. Shown without a choice (the search found exactly
        # one item): "Yes, this is my banknote" / "No, not this one" ask for it.
        chosen_by_customer = bool(state.get("analysis")) and _analysis(state).intent == "select"
        return {"messages": [render.cards_message(chosen, state["item_kind"], ask=not chosen_by_customer)],
                "phase": "selected", "results_saved": True, "card_confirmed": chosen_by_customer}

    def ask_which_item(state: SearchState) -> dict:
        lines = [prompts.WHICH_ITEM] + [render.own_line(ref) for ref in _chosen(state).values()]
        return {**_say("\n".join(lines)), "pending_question": _last_customer_text(state)}

    def answer_question(state: SearchState) -> dict:
        """The question-answering agent gets only our own data: numbers, N# and our LLM identification."""
        screen = _on_screen(state)
        analysis = _analysis(state)
        focus = () if analysis.refers_to_all else tuple(n for n in analysis.selected_numbers if n in screen)
        selected = set(state.get("selected_item_ids", []))
        context = QAContext(
            kind=state["item_kind"],
            numbers=tuple(screen),
            selected_numbers=tuple(n for n, r in screen.items() if r.id in selected),
            facts={n: {"numista_id": r.numista_id,
                       "identification": r.identification.model_dump() if r.identification else None}
                   for n, r in screen.items()},
            focus_numbers=focus,
            question=state.get("pending_question"),
        )
        conversation = [m for m in state["messages"] if isinstance(m, (HumanMessage, AIMessage))]
        result = deps.qa_agent.invoke({"messages": conversation}, context=context)
        return {**_say(str(result["messages"][-1].content)), "pending_question": None}

    def suggest_new_chat(state: SearchState) -> dict:
        return _say(prompts.NEW_CHAT.format(kind=state["item_kind"]))

    def finish(state: SearchState) -> dict:
        return _say(prompts.FINISH)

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
        if state.get("phase") == "results" and state.get("picked_numbers"):
            return "pick_items"
        if state.get("phase") == "selected" and state.get("card_answer") is not None:
            return "answer_card"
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
        if phase == "results":
            return "select_items" if analysis.intent == "select" else "answer_question"
        # selected: a question (or the answer to "which one do you mean?")
        if state.get("pending_question") and analysis.selected_numbers:
            return "answer_question"
        unclear = not analysis.selected_numbers and not analysis.refers_to_all
        return "ask_which_item" if len(_chosen(state)) > 1 and unclear else "answer_question"

    def route_after_reject(state: SearchState) -> str:
        return "merge_criteria" if _analysis(state).criteria_update else "ask_more_details"

    def route_after_merge(state: SearchState) -> str:
        criteria = _criteria(state)
        if state.get("analysis") and _analysis(state).intent == "overview":  # a currency in general: no period question
            return "currency_overview"
        if not state.get("period_asked") and not criteria.has_period() and state.get("phase") != "results" \
                and state.get("phase") != "selected":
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
        count = len(state["results"])
        if count == 1:
            return "select_items"  # the exact item, no alternatives: straight to its card
        if count > MAX_RESULTS_SHOWN and state.get("clarification_rounds", 0) < MAX_CLARIFICATION_ROUNDS:
            return "ask_clarification"
        return "present_results"

    def route_after_select(state: SearchState) -> str:
        return "describe_items" if state.get("selected_item_ids") else END

    # --- Graph -----------------------------------------------------------------------------------------------
    graph = StateGraph(SearchState, context_schema=ChatContext)
    replies = (ask_item_kind, ask_method, ask_description, ask_period, ask_years, reply_not_english,
               reply_off_topic, ask_clarification,
               ask_more_details, report_search_error, report_no_results, present_results, describe_items,
               currency_overview,
               ask_which_item, answer_question, suggest_new_chat, finish)
    steps = (set_item_kind, set_method, set_period, analyze_input, defect_notice, merge_criteria, reject_results, identify_item,
             search_catalog, compare_results, pick_items, answer_card, select_items)
    for node in (*steps, *replies):
        graph.add_node(node.__name__, node)

    after_analysis = ["reply_not_english", "defect_notice", "reply_off_topic", "merge_criteria", "reject_results",
                      "select_items", "ask_which_item", "answer_question", "suggest_new_chat", "finish"]
    graph.add_conditional_edges(
        START, route_start,
        ["ask_item_kind", "set_item_kind", "set_method", "set_period", "pick_items", "answer_card", "analyze_input",
         "reply_not_english"])
    graph.add_edge("set_item_kind", "ask_method")
    graph.add_edge("pick_items", "select_items")
    graph.add_conditional_edges("answer_card", route_after_analysis, ["finish", "reject_results"])
    graph.add_edge("set_method", "ask_description")
    graph.add_conditional_edges("analyze_input", route_after_analysis, after_analysis)
    graph.add_conditional_edges("defect_notice", route_after_analysis, after_analysis[2:])
    graph.add_conditional_edges("reject_results", route_after_reject, ["merge_criteria", "ask_more_details"])
    graph.add_conditional_edges("merge_criteria", route_after_merge, ["ask_period", "currency_overview", "identify_item",
                                                                      "ask_clarification"])
    graph.add_conditional_edges("set_period", route_after_period, ["ask_years", "identify_item", "ask_clarification"])
    graph.add_edge("identify_item", "search_catalog")
    graph.add_conditional_edges("search_catalog", route_after_search,
                                ["report_search_error", "report_no_results", "compare_results"])
    graph.add_conditional_edges("compare_results", route_after_compare,
                                ["select_items", "ask_clarification", "present_results"])
    graph.add_conditional_edges("select_items", route_after_select, ["describe_items", END])
    for node in replies:
        graph.add_edge(node.__name__, END)
    return graph.compile(checkpointer=checkpointer, name="banknote_search")
