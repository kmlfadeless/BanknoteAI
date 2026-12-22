"""The dialogue as a LangGraph StateGraph (diagram and description: docs/agent-graph.md).

One run = one customer action: creating the chat, clicking a button or sending a message. The state of a chat is
kept by the checkpointer (thread id = chat id); `phase` says where the dialogue is:
choose_kind -> choose_era -> describe or await_photos (-> choose_period) -> results -> selected
(choose_method only in chats saved while the start asked the method first).

This module is orchestration and routing. The decisions live in services: what a message changes and what to do
next (app/services/dialogue.py), one search turn and the local ranking (app/services/search_flow.py), what is
presented (app/services/presentation.py). The persistent search objective (mode, constraint statuses, themes) is
`state["objective"]` (app/domain/objective.py).

Numista data never enters the state: the catalog search writes it to the chat's short-term memory and returns only
item ids; replies keep only references (app/agent/render.py).
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import date

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Checkpointer

from app.agent import countries, evidence, goal_agent, overview, prompts, render, replies, vision
from app.agent.catalog import Catalog, CatalogError, numista_url
from app.agent.compare import Comparator
from app.agent.llm import Brain, NoAnswer, criteria_facts
from app.agent.memory import ShortTermMemory
from app.agent.middleware import QAContext
from app.agent.periods import search_years, valid_years
from app.agent.results import ResultsStore
from app.agent.schemas import (
    CriteriaUpdate,
    CurrencyOverview,
    Identification,
    InputAnalysis,
    Picture,
    ResultRef,
    SearchCriteria,
    ai_id,
)
from app.domain.denomination import face_value
from app.domain.objective import ConstraintStatus, SearchMode, SearchObjective
from app.knowledge.retriever import search_knowledge
from app.services import budget, dialogue, evaluation, failures, offers, search_flow
from app.services.enrichment import attach_pictures
from app.services.search_flow import unavailable_reply
from app.tools import build_registry
from app.tools.registry import ToolContext, ToolRegistry
from app.agent.state import MAX_CLARIFICATION_ROUNDS, MAX_RESULTS_SHOWN, ChatContext, SearchState

log = logging.getLogger(__name__)

AFTER_RESULTS = ("results", "selected")  # "selected": chats from before the list kept its details folded


def catalog_listed(state: dict) -> bool:
    """A list with at least one catalog record is on screen. A list of AI suggestions only confirms nothing: the
    dialogue still collects facts as before a list (fixed questions, the same policy)."""
    return state.get("phase") in AFTER_RESULTS and any(not ResultRef(**r).ai_only for r in state.get("results", []))
# Intents after a list whose own step does not apply details: details the message also states are kept first.
# ("new_search" details belong to another item, a new chat; "finish" ends the search.)
KEEPS_DETAILS = ("select", "question", "compare", "request_more_results")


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
    # The customer's photos vs the open-licence pictures the catalog's picture could not confirm (ChatService
    # `check_with_photo`): (chat id, pictures, kind) -> (the pictures that show the photographed item, a verdict).
    # None: no such check (tests, no vision model).
    photo_check: Callable[[str, list[Picture], str], tuple[list[Picture], str]] | None = None
    registry: ToolRegistry = field(default_factory=build_registry)  # typed tools and plugins (app/tools)
    search_model: object | None = None  # a chat model with bind_tools: the tool-calling search step (None: plans)
    knowledge: Callable[..., list[dict]] = search_knowledge  # our reference notes (app/knowledge)
    # True: the list is published first and the page asks for the Commons pictures afterwards (production).
    lazy_pictures: bool = False
    # The fallback open-licence sources after Commons, in priority order (app/integrations/open_sources.py): only
    # those whose credentials are set. Switched on and off with `find_pictures`.
    open_sources: list = field(default_factory=list)
    # The ranking step (app/agent/ranking_agent.py, runs with `search_model`): the customer's photos of the chat (in
    # memory, base64 JPEG) and our photo-vs-catalog-picture similarity ((photo keypoints, catalog links) -> score).
    customer_photos: Callable[[str], list[str]] | None = None
    picture_similarity: Callable[[list, list[str]], dict] | None = None
    # The goals agent (app/agent/goal_agent.py, runs with `search_model`): the shop providers, the customer's daily
    # shop allowance (both providers together) and their profile country (user id -> code; Germany by default).
    offer_search: object | None = None
    shop_allowance: object | None = None
    country_of: Callable[[str], str] | None = None


def plans_left(state: dict) -> bool:
    """Is there a planned lookup not tried yet ("One more search")?"""
    done = set(state.get("plans_done") or [])
    return any(i not in done for i in range(len(state.get("search_plans") or [])))


# --- Helpers -------------------------------------------------------------------------------------------------
def _say(text: str, model_text: str | None = None) -> dict:
    """One reply. model_text: the same reply without a catalog record's N# (what an external model may see)."""
    extra = {render.MODEL_TEXT_KEY: model_text} if model_text is not None else {}
    return {"messages": [AIMessage(text, id=str(uuid.uuid4()), additional_kwargs=extra)]}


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
    """The reading of the current message; nothing stated when there is none (it could not be read)."""
    return InputAnalysis(**(state.get("analysis") or {"intent": "describe"}))


def _criteria(state: SearchState) -> SearchCriteria:
    return SearchCriteria(**state.get("criteria", {}))


def _last_customer_text(state: SearchState) -> str:
    return next((str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")


UNCERTAIN_YEAR_SPAN = 5  # "approximately 2015": an overview searches this many years either side
BROAD_EXAMPLES = 5  # a broad answer (overview) shows this many ranked examples, the rest on request
ZERO_EURO = "zero_euro"  # our code of the zero euro souvenir notes: one catalog issuer for the notes of all countries


def zero_euro_scope(criteria: SearchCriteria) -> bool:
    """Is the search about zero euro souvenir notes (their issuer, or a face value of 0 euro)?"""
    money = f"{criteria.currency or ''} {criteria.denomination or ''}".lower()
    return ZERO_EURO in criteria.countries or (face_value(criteria.denomination) == 0 and "euro" in money)
BUTTON_TEXTS = {"Banknote", "Coin", "By description", "Modern", "Historical", "Old", "Unknown", "I don't know",
                "Modern (still issued)", "Modern (last 25 years)"}  # the older label: chats saved before


def _customer_words(state: SearchState) -> str:
    """The customer's own typed messages (not the button labels), oldest first: the hypotheses see corrections."""
    words = [str(m.content) for m in state["messages"] if isinstance(m, HumanMessage)
             and str(m.content) not in BUTTON_TEXTS and not str(m.content).startswith(("Number ", "Check number "))]
    return "\n".join(words[-6:])


def shown(state: SearchState) -> dict[int, ResultRef]:
    """The result list as shown: list number -> reference. Numbers stay the same for the whole result."""
    shown = state.get("results", []) if state.get("overview") else state.get("results", [])[:MAX_RESULTS_SHOWN]
    refs = [ResultRef(**r) for r in shown]  # a currency overview shows its whole list
    return {ref.number: ref for ref in refs}


def _on_screen(state: SearchState) -> dict[int, ResultRef]:
    """What numbers in the customer's message refer to: the items of the list."""
    return shown(state) if state.get("phase") in AFTER_RESULTS else {}


objective_of = dialogue.objective_of


def build_graph(deps: Dependencies, checkpointer: Checkpointer = None):  # noqa: C901
    def save_results(state: SearchState, runtime: Runtime[ChatContext], refs: list[ResultRef],
                     visible: bool = True) -> None:
        """A list shown: saved (our own data only). visible: in the customer's Found list now."""
        deps.store.add(runtime.context.chat_id, runtime.context.user_id, state["item_kind"], refs, visible=visible)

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

    def country_codes(text: str, year_from: int | None, year_to: int | None) -> list[str]:
        return deps.tools["find_country"].invoke({"text": text, "year_from": year_from, "year_to": year_to})["countries"]

    def place_codes(text: str) -> list[str]:
        return countries.find_places(text).countries

    def decision_of(state: SearchState) -> dialogue.Decision:
        data = (state.get("dialogue") or {}).get("decision") or {}
        return dialogue.Decision(data.get("action", "search"), list(data.get("fields", [])), data.get("code", ""))

    def next_step(state: SearchState, objective: SearchObjective, criteria: SearchCriteria,
                  material: bool = True) -> dialogue.Decision:
        return dialogue.decide(objective, criteria, state.get("clarification_rounds", 0), MAX_CLARIFICATION_ROUNDS,
                               after_results=catalog_listed(state), material=material)

    # --- Nodes: start of a chat, buttons (program logic, no LLM) ----------------------------------------------
    def ask_item_kind(state: SearchState) -> dict:
        """The first message of a chat, before any customer input. The page shows the Banknote / Coin buttons."""
        return {**_say(replies.WELCOME), "phase": "choose_kind"}

    def set_item_kind(state: SearchState) -> dict:
        """A click on Banknote or Coin: the kind came with the run's input. Next: Modern / Historical / Unknown."""
        return {**_say(replies.ASK_ERA.format(kind=state["item_kind"])), "phase": "choose_era",
                "method": "description", "objective": SearchObjective().model_dump(mode="json")}

    def set_era(state: SearchState) -> dict:
        """A click on Modern / Historical / Unknown at the start: program logic, no LLM. The period counts as asked,
        so the dialogue policy never asks it again; then the free-text description."""
        era = {"modern": "current", "historical": "old", "old": "old", "unknown": "unknown"}[state["period_choice"]]
        objective = dialogue.ask_record(SearchObjective(), dialogue.Decision("ask_period", ["period"], "start"))
        objective.asked = []
        if era == "unknown":
            objective.statuses["period"] = ConstraintStatus.UNKNOWN
        criteria = _criteria(state).model_copy(update={"era": era})
        return {"criteria": criteria.model_dump(), "period_choice": None, "phase": "describe", "method": "description",
                "objective": objective.model_dump(mode="json"), "photo_offered": True}

    def set_method(state: SearchState) -> dict:
        """A click on "By photo" (after the era, before a description): the upload step. "By description" back from
        it, or in chats saved while the start asked the method first: the description. Program logic, no LLM."""
        kind = state["item_kind"]
        update = {"method_choice": None, "photo_offered": False, "photo_readings": None}
        if state.get("phase") == "choose_method":
            update["objective"] = SearchObjective().model_dump(mode="json")
        if state.get("method_choice") == "photo":
            return {**_say(replies.ASK_PHOTOS.format(kind=kind)), **update, "phase": "await_photos", "method": "photo"}
        return {**_say(replies.ASK_DESCRIPTION.format(kind=kind)), **update, "phase": "describe",
                "method": "description"}

    def read_photos(state: SearchState) -> dict:
        """The photos' readings (app/agent/vision.py; read by the service before this run) as a description: the
        facts they show are applied like the customer's words, and each item on them is a hypothesis for the
        search (no further LLM call). Nothing usable: say why and wait for other photos."""
        kind = state["item_kind"]
        readings = [vision.PhotoReading.model_validate(r) for r in state.get("photo_readings") or []]
        found = vision.groups(readings, kind)
        # Why a photo of this message was not read (a code per failed call, for the developer log; no retry).
        failed = {"photo_failures": [r.failure for r in readings if r.failure] or None}
        if not found:
            reasons = "; ".join(dict.fromkeys(r.why_not(kind) for r in readings)) or "nothing could be read"
            return {**_say(replies.PHOTOS_UNREADABLE.format(reasons=reasons, kind=kind)), "photo_readings": None,
                    **failed}
        analysis = InputAnalysis(intent="describe", criteria_update=vision.criteria_update(found))
        result, _ = apply_message({**state, "analysis": analysis.model_dump(), "phase": "describe"}, scan_text=False)
        hypotheses = [i.model_dump() for i in (vision.identification(g) for g in found) if i]
        if "identifications" in result:  # the photo's facts changed the criteria: stale hypotheses go, except the
            # earlier ones this photo continues (another side of the same item: identify_item keeps the more
            # specific one, completed). Another face value, country or period: dropped as before.
            result["identifications"] = [i.model_dump() for i in evidence.still_held(
                [Identification.model_validate(i) for i in state.get("identifications") or []],
                [Identification.model_validate(h) for h in hypotheses])]
        return {**result, "analysis": analysis.model_dump(), "phase": "describe", "photo_readings": None, **failed,
                "photo_offered": False, "photo_hypotheses": hypotheses, "search_failed": False,
                "agent_question": None, "search_decision": None}

    def ask_description(state: SearchState) -> dict:
        return _say(replies.ASK_DESCRIPTION.format(kind=state["item_kind"]))

    def ask_period(state: SearchState) -> dict:
        """Chosen by the clarification policy when the period is the most useful open question: buttons Modern /
        Old / I don't know (the customer may also type the years)."""
        objective = dialogue.ask_record(objective_of(state), dialogue.Decision("ask_period", ["period"],
                                                                               decision_of(state).code))
        return {**_say(replies.ASK_PERIOD.format(kind=state["item_kind"])), "phase": "choose_period",
                "period_asked": True, "objective": objective.model_dump(mode="json"),
                "clarification_rounds": state.get("clarification_rounds", 0) + 1}

    def set_period(state: SearchState) -> dict:
        """A click on Modern / Old / I don't know: program logic, no LLM."""
        era = {"modern": "current", "historical": "old", "old": "old", "unknown": "unknown"}[state["period_choice"]]
        criteria = _criteria(state).model_copy(update={"era": era})
        objective = objective_of(state)
        objective.asked = []
        if era == "unknown":
            objective.statuses["period"] = ConstraintStatus.UNKNOWN
        else:
            objective.statuses.pop("period", None)
        decision = next_step(state, objective, criteria)
        return {"criteria": criteria.model_dump(), "period_choice": None, "phase": "describe",
                "objective": objective.model_dump(mode="json"),
                "dialogue": {"turn": {"button": state["period_choice"]}, "decision": decision.to_dict(),
                             "statuses": dialogue.statuses(objective, criteria)}}

    def ask_years(state: SearchState) -> dict:
        return _say(replies.ASK_YEARS)

    # --- Nodes: reading a message -----------------------------------------------------------------------------
    def reply_not_english(state: SearchState) -> dict:
        return _say(replies.NOT_ENGLISH)

    def analyze_input(state: SearchState) -> dict:
        items = "; ".join(
            f"{n}: {r.identification.title if r.identification else 'a catalog item (no name of ours)'}"
            for n, r in _on_screen(state).items()
        )
        # The analyzer sees what we know so far (our own data: the objective, the criteria, the fields we asked):
        # one structured call reads the message in that context; local code below validates and applies it.
        known = objective_of(state).summary() | {"details": criteria_facts(_criteria(state))}
        history = [render.for_model(m) for m in state["messages"]]  # without N# and record links (D27)
        analysis = deps.brain.analyze(history, state["phase"], state.get("item_kind"), items,
                                      objective=known)
        if analysis is None:  # the model failed: the search, an open question and kept results stay as they are
            return {**_say(replies.ANALYSIS_FAILED), "analysis": None}
        return {"analysis": analysis.model_dump(), "search_failed": False, "agent_question": None,
                "search_decision": None, "photo_offered": False}

    def defect_notice(state: SearchState) -> dict:
        analysis = _analysis(state).model_copy(update={"mentions_defect": False})
        return {**_say(replies.DEFECT_NOTICE), "analysis": analysis.model_dump()}

    def reply_off_topic(state: SearchState) -> dict:
        return _say(replies.OFF_TOPIC.format(target=state["item_kind"]))

    def apply_message(state: SearchState, scan_text: bool = True) -> tuple[dict, dialogue.TurnResult]:
        """Applies the analyzer's typed reading of the message (what is the issuer, where it was bought, what is ruled
        out, the period), validated by local code: countries come from our country finder, years are checked. Then
        updates the search objective (app/services/dialogue.py) and chooses the next step. scan_text: a place the
        reading left out may be taken from the customer's words (not for a question or a selection: a country they
        ask about is not a fact they state)."""
        analysis = _analysis(state)
        update = analysis.criteria_update or CriteriaUpdate()
        before = _criteria(state)
        criteria = before.merged(update, correction=analysis.intent == "correct")
        text = _last_customer_text(state)
        if update.year_from or update.year_to or update.era:  # a new period replaces the earlier one
            year_from, year_to = valid_years(update.year_from, update.year_to)
            if year_from or year_to or update.era:
                criteria = criteria.with_period(year_from, year_to, update.era,
                                                bool(year_from and year_to and year_to - year_from > 1))
            else:  # impossible years: never searched, the earlier period stays
                criteria = criteria.model_copy(update={"year_from": before.year_from, "year_to": before.year_to})
        excluded = find_places(update.not_place, criteria)["countries"] if update.not_place else []
        if update.place:  # the issuer as the analyzer read it, resolved (and a misspelling corrected) locally
            places = find_places(update.place, criteria)
            if not (places["countries"] or places["regions"]):
                places = fuzzy_place(update.place, criteria) or places
        elif scan_text and not (update.bought_in or update.not_place):  # safeguard: a country the reading left out
            places = find_places(text, criteria)
            if not (places["countries"] or places["regions"]):
                places = fuzzy_place(text, criteria) or places  # "Ukrane"
        else:
            places = {"countries": [], "related_countries": [], "regions": []}
        places = {**places, "countries": [c for c in places["countries"] if c not in excluded],
                  "related_countries": [c for c in places["related_countries"] if c not in excluded]}
        kept_out = [c for c in dict.fromkeys([*criteria.excluded_countries, *excluded]) if c not in places["countries"]]
        criteria = criteria.model_copy(update={"excluded_countries": kept_out})
        if places["countries"] or places["regions"]:
            codes, related, regions = places["countries"], places["related_countries"], places["regions"]
            words = update.place or (criteria.place_words if codes == criteria.countries else None)
            if not codes and criteria.countries and all(countries.in_regions(c, regions) for c in criteria.countries):
                # "used in Europe" after "German": a geographic restriction next to the issuer, not a new place.
                codes, related = criteria.countries, criteria.related_countries
                words = "; ".join(w for w in dict.fromkeys((criteria.place_words, update.place)) if w) or None
            if codes and ZERO_EURO not in codes and zero_euro_scope(before):
                # "Only Germany" about zero euro notes: the souvenir notes stay the issuer (the catalog lists them
                # all under it); the country narrows them (browse_currency keeps the notes that name it).
                codes, related = [ZERO_EURO, *codes], []
            criteria = criteria.with_place(codes, related, regions, None, words)
        elif update and update.place:  # not a place we know (a fantasy name, a typo): kept as the customer said it
            criteria = criteria.with_place([], [], [], update.place)
        elif criteria.countries:  # no new place: the related countries may change with new years
            related = countries.related_for(criteria.countries, criteria.year_from, criteria.year_to)
            criteria = criteria.model_copy(update={"related_countries": related})
        if zero_euro_scope(criteria) and (ZERO_EURO not in criteria.countries or "eu" in criteria.countries):
            # A face value of 0 euro: the souvenir notes are the issuer, never the Eurozone ("euro banknote" names
            # it); a country the customer named narrows them (browse_currency keeps the notes that name it).
            kept = [c for c in criteria.countries if c not in (ZERO_EURO, "eu")]
            criteria = criteria.model_copy(update={"countries": [ZERO_EURO, *kept], "related_countries": [
                c for c in criteria.related_countries if c != "eu"]})
        proposed = SearchMode(analysis.search_mode) if analysis.search_mode else (
            SearchMode.CURRENCY_OVERVIEW if analysis.intent == "overview" else None)
        turn = dialogue.apply_turn(objective_of(state), before, criteria, update, text, proposed, place_codes,
                                   analysis.intent)
        objective, criteria = turn.objective, turn.criteria
        # A rejection changes what may be shown, so a list follows even without new details.
        decision = next_step(state, objective, criteria, material=turn.material or analysis.intent == "reject")
        result = {"criteria": criteria.model_dump(), "objective": objective.model_dump(mode="json"),
                  "dialogue": {"intent": analysis.intent, "proposed_mode": str(proposed) if proposed else None,
                               "turn": turn.changes, "decision": decision.to_dict(),
                               "statuses": dialogue.statuses(objective, criteria)}}
        if any(turn.changes.get(k) for k in ("added", "removed", "relaxed", "unknown", "withdrawn", "softened",
                                             "themes_added", "themes_removed", "themes_excluded")):
            result["identifications"] = []  # hypotheses from the facts before a change never outlive them
        return result, turn

    def merge_criteria(state: SearchState) -> dict:
        """The message describes, refines or corrects the search: apply it, then the policy's next step."""
        result, _ = apply_message(state)
        if state["phase"] in ("choose_period", "choose_era"):  # typed instead of clicking
            result["phase"] = "describe"
        if state["phase"] in AFTER_RESULTS and result["dialogue"]["decision"]["action"] != "acknowledge":
            result |= {"selected_item_ids": [], "pending_question": None}  # a fresh list follows
        return result

    def note_details(state: SearchState) -> dict:
        """A message after a list that selects, asks, compares or asks for more AND states details ("number 2 is
        close, but mine is 50"): the details are kept (they are never lost to the routing), then the message's own
        intent is handled. Only "more results" with a material change searches again with them."""
        result, turn = apply_message(state, scan_text=False)
        research = _analysis(state).intent == "request_more_results" and turn.material
        result["dialogue"] |= {"kept_for": _analysis(state).intent, "search_again": research}
        if research:
            result |= {"selected_item_ids": [], "pending_question": None}
        return result

    def reject_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Leaves out the items named, the ones marked "mine", or the whole list when the customer rejects all of it
        (refers_to_all). A vague "not it" about several items rejects none of them: the new details decide.
        Each rejection keeps the facts it was made under (search_flow.still_rejected: a later correction of one of
        them may justify showing the item again, with a note)."""
        screen = _on_screen(state)
        analysis = _analysis(state)
        named = [screen[n].id for n in analysis.selected_numbers if n in screen]
        alone = [ref.id for ref in screen.values()] if len(screen) == 1 else []  # "not this one": the only result
        everything = [ref.id for ref in screen.values()] if analysis.refers_to_all else []
        rejected = named or everything or list(state.get("selected_item_ids", [])) or alone
        overview = bool(everything) and objective_of(state).mode == SearchMode.CURRENCY_OVERVIEW
        update = analysis.criteria_update
        if alone and rejected == alone and not (update and update.states_something()):
            # "not this one" about the only result: the same as the Not this one button
            return {"not_mine_number": next(iter(screen)), "pending_question": None}
        return {**_rejected(state, runtime, rejected, overview), "pending_question": None}

    def _rejected(state: SearchState, runtime: Runtime[ChatContext], rejected: list[str],
                  overview: bool = False) -> dict:
        """Hidden from Found and left out of later searches, each with the facts it was rejected under."""
        deps.store.hide(runtime.context.chat_id, rejected)
        basis = search_flow.rejection_basis(_criteria(state))
        if overview:
            # A whole overview rejected: its summaries showed no design. A design clue named later may bring back the
            # one record that shows it (search_flow.reconsidered), never the others.
            basis = {**basis, search_flow.OVERVIEW_DESIGN: search_flow.design_terms(_criteria(state))}
        return {"rejected_item_ids": list(dict.fromkeys([*state.get("rejected_item_ids", []), *rejected])),
                "rejected_under": {**(state.get("rejected_under") or {}), **{i: basis for i in rejected}},
                "selected_item_ids": []}

    def not_mine(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """"This is not mine" under the only item of a list (a button: program logic, no LLM): it leaves Found and
        later searches, and the reply says how to search again (what to tell, or One more search)."""
        listed = shown(state)
        ref = listed.get(state["not_mine_number"])
        update = _rejected(state, runtime, [ref.id]) if ref is not None else {}
        text = replies.NOT_MINE + ("\n\n" + replies.NOT_MINE_MORE if plans_left(state) else "")
        return {**update, **_say(text), "not_mine_number": None}

    def ask_more_details(state: SearchState) -> dict:
        return _say(question_for_details(state, prompts.REASON_REJECTED))

    def question_for_details(state: SearchState, reason: str, settled: Collection[str] = ()) -> str:
        """Our model's question; a fixed one when it could not write one."""
        kind, criteria = state["item_kind"], _criteria(state)
        return deps.brain.clarification_question(kind, criteria, reason, settled) \
            or replies.more_details(kind, criteria.missing(settled))

    def ask_clarification(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """ONE question. Chosen by the clarification policy (a fixed, field-specific question: no LLM call), or by the
        search step's own decision (its question), or after a list too long to show (the LLM writes it)."""
        objective = objective_of(state)
        decision = decision_of(state)
        rounds = state.get("clarification_rounds", 0) + 1
        agent = state.get("agent_question")  # already checked against earlier questions (search_flow.may_ask)
        if agent:
            field_name = agent.get("field") or "other"
            objective = dialogue.ask_record(objective, dialogue.Decision("ask", [field_name], "search_step_asked"))
            return {**_say(agent["question"]), "objective": objective.model_dump(mode="json"),
                    "clarification_rounds": rounds, "agent_question": None}
        if question := search_flow.issuer_question(deps, state, _criteria(state), objective,
                                                          tools_on(runtime)):  # sourced note
            objective = dialogue.ask_record(objective, dialogue.Decision("ask", ["country"], "ambiguous_issuer"))
            return {**_say(question), "objective": objective.model_dump(mode="json"), "clarification_rounds": rounds}
        if decision.action == "ask" and decision.fields and not catalog_listed(state) \
                and not len(state.get("catalog_hits") or []) > MAX_RESULTS_SHOWN:
            objective = dialogue.ask_record(objective, decision)
            return {**_say(replies.question_for(decision.fields[0], objective.mode, state["item_kind"])),
                    "objective": objective.model_dump(mode="json"), "clarification_rounds": rounds}
        too_many = len(state.get("catalog_hits", [])) > MAX_RESULTS_SHOWN
        reason = prompts.REASON_TOO_MANY if too_many else prompts.REASON_TOO_BROAD
        return {**_say(question_for_details(state, reason, dialogue.settled_fields(objective))),
                "clarification_rounds": rounds}

    def acknowledge(state: SearchState) -> dict:
        """The message changed nothing that a new search could use ("any" after a list): no request."""
        objective = objective_of(state)
        return _say(replies.ACKNOWLEDGE.format(objective=replies.describe_objective(
            objective, _criteria(state), state["item_kind"], countries.name_of)))

    def explain_insufficient(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Nothing a search could start from, and nothing left worth asking: say so honestly (no request)."""
        objective, criteria = objective_of(state), _criteria(state)
        notes = search_flow.knowledge_notes(deps, criteria, objective, tools_on(runtime))
        text = replies.INSUFFICIENT.format(kind=state["item_kind"])
        if notes:
            text += "\n\n" + "\n".join([replies.LOCAL_ONLY_NOTES, *search_flow.notes_text(notes)])
        return _say(text)

    # --- Nodes: search ----------------------------------------------------------------------------------------
    def identify_item(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Hypotheses before the lookup: our LLM's own (no catalog data involved) and our sourced reference notes on
        the required themes. A thematic search asks the LLM for items showing the theme, not for one item."""
        objective, criteria = objective_of(state), _criteria(state)
        if state.get("photo_hypotheses"):  # read from the customer's photos (read_photos): no identification call
            found = evidence.keep_specific(  # the same item seen before: its more specific hypothesis stays
                [Identification.model_validate(i) for i in state.get("identifications") or []],
                [Identification.model_validate(i) for i in state["photo_hypotheses"]])
        else:
            found = deps.brain.identify(state["item_kind"], criteria, objective=objective.summary(),
                                        description=_customer_words(state))
            if found is None:  # the model failed: the hypotheses made from the same facts stay (a change of the
                # facts has dropped them already: apply_message), and the lookup works without any
                found = [i for i in map(Identification.model_validate, state.get("identifications") or [])
                         if i.source != "reference"]
        found += search_flow.reference_hypotheses(criteria, objective, found, tools_on(runtime))
        return {"identifications": [i.model_dump() for i in found], "photo_hypotheses": None}

    def search_catalog(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """At most ONE catalog lookup per turn (app/services/search_flow.py): the search step decides (or a
        documented deterministic rule); asking or stopping without a request are legitimate outcomes."""
        # A new message's search: reviewed once at most (the review step), nothing held from an earlier question.
        return search_flow.run_search(deps, state, runtime.context.user_id, runtime.context.chat_id,
                                      tools_on(runtime), more=False, objective=objective_of(state)) | {
            "follow_up_done": False, "held_hits": None, "held_identifications": None, "review": None, "review_next": None}

    def search_more(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The customer asked for one more search: the next plan not tried yet (one request)."""
        return search_flow.run_search(deps, state, runtime.context.user_id, runtime.context.chat_id,
                                      tools_on(runtime), more=True, objective=objective_of(state)) | {"more_search": None}

    def review_search(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """After an unclear automatic search, our model chooses: one more search, one question before showing the
        results, or show them (app/agent/review_agent.py; the server checks and runs the choice)."""
        return search_flow.review(deps, state, runtime.context.user_id, runtime.context.chat_id, tools_on(runtime),
                                  objective_of(state))

    def search_follow_up(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The review step's one more search (the turn's second and last automatic catalog request)."""
        return search_flow.follow_up_search(deps, state, runtime.context.user_id, runtime.context.chat_id,
                                            tools_on(runtime), objective_of(state))

    def _typed_answer(state: SearchState) -> bool:
        """This turn is the customer's typed answer stating details (not the skip button, not photos)."""
        analysis = _analysis(state)
        return (not state.get("show_held") and not state.get("photo_hypotheses")
                and analysis.intent in ("describe", "refine", "correct")
                and analysis.criteria_update is not None and analysis.criteria_update.states_something())

    def rerank_held(state: SearchState) -> dict:
        """The results kept while the review step's question was open: ranked again with the answer (or shown on
        the skip button), without a new request. The answer, a photo of the other side or the customer's
        typed words, adds what it shows to the hypotheses the results were found with (app/agent/evidence.py: one
        merge for both; another item is searched anew by the router instead)."""
        held, record = state.get("held_identifications"), None
        if held and state.get("photo_hypotheses"):
            held, record = evidence.merge_photos(held, state["photo_hypotheses"])
        elif held and _typed_answer(state):
            held, record = evidence.merge_text(held, _analysis(state).criteria_update, _criteria(state),
                                               state["item_kind"])
        return {**({"clarification": record} if record else {}),
                "catalog_hits": state.get("held_hits") or [], "held_hits": None, "show_held": None,
                **({"identifications": held} if held is not None else {}), "held_identifications": None,
                "follow_up_done": True, "agent_question": None, "search_failed": False, "photo_hypotheses": None,
                "review_next": None}

    def compare_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Local ranking by independent evidence and the presentation policy (no LLM call)."""
        return search_flow.rank_and_present(deps, state, runtime.context.chat_id, objective_of(state))

    def show_considered(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """"Show the others": the records of the last page that were ranked but not shown (no new request)."""
        considered = [c for c in state.get("considered") or [] if deps.memory.get(runtime.context.chat_id, c["id"])]
        revision = state.get("result_revision", 0) + 1
        refs = []
        for number, c in enumerate(considered[:MAX_RESULTS_SHOWN], 1):
            item = deps.memory.get(runtime.context.chat_id, c["id"])
            numista_id = item.catalog_ids.numista or item.id
            refs.append(ResultRef(id=item.id, number=number, kind=item.kind, numista_id=numista_id,
                                  url=numista_url(numista_id, item.kind), found_by=c.get("found_by", ""),
                                  confidence="weak", verification="unverified",
                                  theme_status="unverified" if objective_of(state).required_themes() else "",
                                  revision=revision))
        if not refs:
            return _say(replies.NOTHING_ELSE_ON_PAGE)
        message = render.results_message(refs, state["item_kind"], intro=replies.CONSIDERED_INTRO,
                                         footer=replies.CONSIDERED_FOOTER, revision=revision,
                                         mine_label=replies.SAVE_LABEL)
        save_results(state, runtime, refs, visible=False)
        return {"messages": [message], "results": [r.model_dump() for r in refs], "result_revision": revision,
                "published_revision": revision, "considered": considered[MAX_RESULTS_SHOWN:], "phase": "results",
                "overview": False, "results_saved": True}

    def name_items(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Every shown item gets a name of our own (saved in Found instead of Numista's title): an item the LLM
        identification does not cover is compared locally with our LLM's list of the currency's notes. The overview
        has that list already; a search asks our LLM for it only if some shown item has no name (no catalog data
        goes to the LLM: only the customer's criteria)."""
        refs = [ResultRef(**r) for r in state.get("results", [])]
        shown_refs = refs if state.get("overview") else refs[:MAX_RESULTS_SHOWN]
        unnamed = [ref for ref in shown_refs if ref.identification is None]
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
        # One claim for several catalog records: neutral labels, never the same identity twice. Compared by the whole
        # claim (ai_id), not the title: two different items that share a title are not one hypothesis.
        claims = [ai_id(r.identification) for r in shown_refs if r.identification and r.source == "catalog"]
        for ref in shown_refs:
            if ref.identification and ref.source == "catalog" and claims.count(ai_id(ref.identification)) > 1:
                ref.shared_hypothesis = max(ref.shared_hypothesis, claims.count(ai_id(ref.identification)))
        return {"results": [r.model_dump() for r in refs],
                "naming": {"unnamed": len(unnamed), "named": named, "asked_llm": asked_llm, "llm_notes": len(notes)}}

    def rank_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Our model orders the shown catalog results with tools (photo similarity, fit to the description, its own
        free-picture searches): app/agent/ranking_agent.py. Skipped for a currency overview, without a tool-calling
        model, or with fewer than two catalog results."""
        return search_flow.rank_with_agent(deps, state, runtime.context.user_id, runtime.context.chat_id,
                                           tools_on(runtime))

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
        if criteria.year_from and criteria.year_from == criteria.year_to \
                and "period" in objective_of(state).soft_fields():
            # "Approximately 2015": one uncertain year is never the only year searched.
            year_from = criteria.year_from - UNCERTAIN_YEAR_SPAN
            year_to = min(criteria.year_to + UNCERTAIN_YEAR_SPAN, this_year)
        elif criteria.year_from or criteria.year_to or criteria.era in ("current", "old"):
            year_from, year_to = search_years(criteria.year_from, criteria.year_to, criteria.era, this_year)
        elif info is not None and (info.year_from or info.year_to):
            year_from, year_to = info.year_from or info.year_to, info.year_to or this_year
        else:
            year_from, year_to = None, None
        # The customer's own place wins over our model's reading of it (a historical issuer is never replaced by a
        # modern successor the model named); the model's country only when the customer named none.
        customer_place = criteria.place_text or criteria.place_words or ""
        country = (info.country if info else "") or customer_place
        codes = criteria.countries or (country_codes(customer_place, year_from, year_to) if customer_place else []) \
            or (country_codes(info.country, year_from, year_to) if info and info.country else [])
        if not (codes or country):
            return {**_say(replies.OVERVIEW_NEED_PLACE), "overview_plan": None}
        return {"overview_plan": {"info": info.model_dump() if info else None, "country": country, "codes": codes,
                                  "years": [year_from, year_to]}}

    def browse_currency(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The one Numista request of an overview; program logic keeps the currency's items, sorted by face value.
        The data goes to the short-term memory; the state gets the item ids (as the new result list) only."""
        plan, kind, criteria = state["overview_plan"], state["item_kind"], _criteria(state)
        info = CurrencyOverview(**plan["info"]) if plan["info"] else None
        year_from, year_to = plan["years"]
        trace: list[dict] = []
        last_search = {"mode": "currency_overview", "overview": plan["info"], "countries": plan["codes"],
                       "years": plan["years"], "queries": trace}
        if "browse_currency" not in tools_on(runtime):  # switched off (or local-only mode): no catalog request
            return {"search_failed": True,
                    "search_error": search_flow.local_only_reply(deps, criteria, objective_of(state),
                                                                 tools_on(runtime)),
                    "last_search": last_search | {"skipped": "catalog switched off", "requests": 0}}
        # The same overview request made earlier in this chat is not paid again: its page comes from short-term
        # memory, and an empty page stays empty (search_flow.cached_page).
        key = ("overview", kind, *sorted(plan["codes"]), plan["country"] or "", str(year_from), str(year_to))
        items = search_flow.cached_page(deps, state, runtime.context.chat_id, key)
        cache: dict = {}
        if items is not None:
            last_search["reused"] = True
        else:
            try:
                items = deps.catalog.browse(kind, plan["codes"], plan["country"], year_from, year_to, trace)
            except CatalogError as error:
                return {"search_failed": True, "search_error": unavailable_reply(error),
                        "last_search": last_search | {"error": getattr(error, "reason", "unavailable")}}
            deps.memory.put(runtime.context.chat_id, items)
            cache = search_flow.page_update(state, key, items, "currency overview")
        names = [*(info.catalog_words if info else []), *([info.currency] if info else []),
                 *([criteria.currency] if criteria.currency else [])]
        rejected = search_flow.still_rejected(state, criteria, {i.id: i for i in items}.get)
        kept = overview.by_face_value([i for i in overview.of_currency(items, names) if i.id not in rejected])
        if items and not kept and not criteria.currency and not overview.of_currency(items, names):
            # Our model's currency words name none of the country's items (a spelling it did not know): the page of
            # the customer's own country and years is kept rather than thrown away. A currency the customer named
            # still filters.
            kept = overview.by_face_value([i for i in items if i.id not in rejected])
            last_search["currency_filter"] = "no currency word matched: the country's page kept"
        if ZERO_EURO in plan["codes"] and len(plan["codes"]) > 1:
            # Zero euro notes of one country: the catalog's issuer is the souvenir notes; the country is in each
            # note's title or design.
            kept = overview.naming_places(kept, [c for c in plan["codes"] if c != ZERO_EURO])
            last_search["place_filter"] = [c for c in plan["codes"] if c != ZERO_EURO]
        if criteria.denomination and face_value(criteria.denomination) is not None \
                and "denomination" not in objective_of(state).soft_fields():
            # A face value the customer named narrows the overview to it (an empty result says so honestly).
            kept = overview.of_value(kept, criteria.denomination)
            last_search["value_filter"] = criteria.denomination
        coverage = next((q.get("coverage") for q in trace if "hits" in q), "unknown")
        last_search |= {"requests": len([q for q in trace if "hits" in q]), "found": len(items), "kept": len(kept),
                        "page_coverage": coverage}
        if not kept:
            return {"search_failed": False, "last_search": last_search, "catalog_hits": [], **cache}
        deps.memory.put(runtime.context.chat_id, kept)
        # A few examples, the ones showing what the customer prefers ("something related to Berlin") first; the rest
        # spread over the face values; all of them on request.
        preferred = evaluation.theme_alternatives(objective_of(state).preferred_themes())
        liked, others = overview.preferred_first(kept, preferred)
        shown_items = (liked + overview.representatives(others, BROAD_EXAMPLES - len(liked)))[:BROAD_EXAMPLES]
        refs = []
        revision = state.get("result_revision", 0) + 1
        for number, item in enumerate(shown_items, 1):
            numista_id = item.catalog_ids.numista or item.id
            refs.append(ResultRef(id=item.id, number=number, kind=item.kind, numista_id=numista_id,
                                  url=numista_url(numista_id, item.kind), found_by="currency overview",
                                  revision=revision))
        return {"search_failed": False, "last_search": last_search, "catalog_hits": [{"id": i.id} for i in kept],
                "results": [r.model_dump() for r in refs], "results_saved": False, "overview": True,
                "result_revision": revision, **cache,
                "considered": [{"id": i.id, "found_by": "currency overview"} for i in kept if i not in shown_items]}

    def report_no_overview(state: SearchState) -> dict:
        return _say(replies.OVERVIEW_NOTHING.format(kinds_lower=f"{state['item_kind']}s"))

    def present_overview(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The overview's answer: a few representative examples of the page (lowest to highest value), saved in
        Found, with the scope in counts we really have: one catalog page is never called the whole collection."""
        plan, kind, chat_id = state["overview_plan"], state["item_kind"], runtime.context.chat_id
        refs = [ResultRef(**r) for r in state["results"]]
        deps.store.add(chat_id, runtime.context.user_id, kind, refs)
        info = CurrencyOverview(**plan["info"]) if plan["info"] else None
        year_from, year_to = plan["years"]
        intro = replies.OVERVIEW_INTRO.format(
            kinds=f"{kind.capitalize()}s",
            currency=(info.currency if info else _criteria(state).currency) or "currency",
            country=plan["country"] or ", ".join(plan["codes"]), years=overview.years_text(year_from, year_to),
            shown=len(refs))
        coverage = state.get("last_search", {}).get("page_coverage", "unknown")
        full_page = state.get("last_search", {}).get("found", 0) >= overview.PAGE_SIZE
        count = state.get("last_search", {}).get("kept", len(refs))
        template = replies.OVERVIEW_FOOTER_PAGE if coverage == "partial" or (coverage == "unknown" and full_page) \
            else replies.OVERVIEW_FOOTER
        footer = template.format(shown=len(refs), count=count, kinds_lower=f"{kind}s", kind=kind)
        message = render.results_message(refs, kind, intro, footer, mine_buttons=False,
                                         revision=state.get("result_revision", 0))
        return {"messages": [message], "phase": "results", "published_revision": state.get("result_revision", 0),
                "results_saved": True, "selected_item_ids": [], "identifications": [], "catalog_hits": []}

    def report_search_error(state: SearchState) -> dict:
        return _say(state.get("search_error") or replies.SEARCH_FAILED)

    def report_without_catalog(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The search step (or a rule) decided that a catalog request would not help now: say why, with our sourced
        notes when we have some. No request was sent."""
        objective, criteria = objective_of(state), _criteria(state)
        reason = (state.get("search_decision") or {}).get("reason") or (state.get("search_decision") or {}).get("code")
        notes = search_flow.knowledge_notes(deps, criteria, objective, tools_on(runtime))
        text = replies.without_catalog(reason, objective, state["item_kind"])
        if notes:
            text += "\n\n" + "\n".join([replies.LOCAL_ONLY_NOTES, *search_flow.notes_text(notes)])
        if reason in ("no_plan_left", "equivalent_search_done"):
            text = replies.NO_MORE_SEARCHES.format(kind=state["item_kind"])
        return _say(text)

    def report_no_results(state: SearchState) -> dict:
        if state.get("last_search", {}).get("no_plan_left"):
            return _say(replies.NO_MORE_SEARCHES.format(kind=state["item_kind"]))
        text = replies.NO_RESULTS.format(kind=state["item_kind"])
        if plans_left(state):
            text += "\n\n" + replies.MORE_SEARCH_OFFER
        return {**_say(text), "phase": "describe" if state.get("phase") not in AFTER_RESULTS else state["phase"]}

    def report_unconfirmed(state: SearchState) -> dict:
        """The lookup returned records, but none could be linked to the description or a hypothesis: not presented
        as matches (they stay available: "show the others", no new request)."""
        objective = objective_of(state)
        count = len(state.get("considered") or [])
        text = replies.unconfirmed(count, replies.describe_objective(objective, _criteria(state),
                                                                     state["item_kind"], countries.name_of))
        if plans_left(state):
            text += "\n\n" + replies.MORE_SEARCH_OFFER
        return {**_say(text), "phase": "results" if state.get("published_revision") else "describe"}

    def present_results(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The list with honest statuses. Identification: saved in Found as the chat's outcome ("This is mine"
        narrows it). Thematic search: a bounded list of candidates, saved only when the customer saves one."""
        objective = objective_of(state)
        refs = list(shown(state).values())
        thematic = objective.mode == SearchMode.THEMATIC_SEARCH
        save_results(state, runtime, refs, visible=not thematic)
        text = replies.results_texts(refs, state, objective, countries.name_of,
                                     search_flow.unchecked_hypotheses(state), plans_left(state))
        message = render.results_message(refs, state["item_kind"], intro=text["intro"], footer=text["footer"],
                                         revision=state.get("result_revision", 0), more_search=plans_left(state),
                                         mine_label=replies.SAVE_LABEL if thematic else None)
        return {"messages": [message], "phase": "results", "selected_item_ids": [], "results_saved": True,
                "published_revision": state.get("result_revision", 0)}

    def mark_mine(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """"This is mine" (identification) or "Save" (thematic): a button (program logic, no LLM) or a message.
        Identification: Found keeps only those items. Thematic: each saved item is added to Found."""
        listed = shown(state)
        numbers = [state["mine_number"]] if state.get("mine_number") else _analysis(state).selected_numbers
        if len(listed) == 1 and not numbers:
            numbers = list(listed)  # "this is it" about the only item
        mine = [listed[n] for n in dict.fromkeys(numbers) if n in listed]
        if not mine:
            return {**_say(replies.WHICH_IS_YOURS.format(numbers=", ".join(map(str, listed)))), "mine_number": None}
        thematic = objective_of(state).mode == SearchMode.THEMATIC_SEARCH
        chosen = [ref.id for ref in mine]
        if thematic:  # added to what was saved before (also from earlier lists)
            deps.store.save(runtime.context.chat_id, chosen)
            chosen = list(dict.fromkeys([*state.get("selected_item_ids", []), *chosen]))
        else:
            deps.store.choose(runtime.context.chat_id, chosen)
        names = ", ".join(render.own_name(ref) for ref in mine)
        model_names = ", ".join(render.own_name(ref, catalog_id=False) for ref in mine)
        goals = has_goals(state)
        reply = replies.SAVED_TO_FOUND if thematic else replies.MINE_SAVED_GOALS if goals else replies.MINE_SAVED
        them = "them" if len(mine) > 1 else "it"
        return {**_say(reply.format(names=names, kind=state["item_kind"], them=them),
                       model_text=reply.format(names=model_names, kind=state["item_kind"], them=them)),
                "mine_number": None,
                "selected_item_ids": chosen, "goal_event": "confirmed" if goals and not thematic else None}

    def goal_job(state: SearchState, runtime: Runtime[ChatContext], event: dict) -> goal_agent.GoalJob:
        """What the goals tools may work with in this run: our own data, the profile country, the limits."""
        user_id = runtime.context.user_id
        selected = set(state.get("selected_item_ids", []))
        return goal_agent.GoalJob(
            kind=state["item_kind"], items=goal_agent.items_of(
                shown(state), state["item_kind"], selected, render.status_label,
                lambda ref: deps.memory.get(runtime.context.chat_id, ref.catalog_key) if ref.catalog_key else None),
            country=deps.country_of(user_id) if deps.country_of else offers.DEFAULT,
            wants=state.get("wants") or {}, event=event, user_id=user_id,
            history_writer=getattr(deps.brain, "history", None), offer_search=deps.offer_search,
            offer_judge=getattr(deps.brain, "judge_offers", None),
            allowance=deps.shop_allowance, history=json.loads(json.dumps(state.get("history") or {})),
            remember=lambda key, found: deps.memory.keep(runtime.context.chat_id, f"shop:{key}", found),
            recall=lambda key: deps.memory.recall(runtime.context.chat_id, f"shop:{key}"),
            shop=json.loads(json.dumps(state.get("shop") or {})), searched=list(state.get("shop_searched") or []))

    def goal_update(state: SearchState, job: goal_agent.GoalJob) -> dict:
        """The goals' results for the state, a history message for each fuller story written, and what the
        customer asked for (offers, an introduction) as new messages: our fixed English texts (goal_agent)."""
        names = {item.ref_id: item for item in job.items.values()}
        messages = []
        for one in job.customer_messages():
            extra = {render.MODEL_TEXT_KEY: one["model_text"]} if one.get("model_text") else {}
            if one.get("history"):
                extra[render.HISTORY_KEY] = one["history"]
            if one.get("offers"):
                extra[render.OFFERS_KEY] = one["offers"]
            messages.append(AIMessage(one["text"], id=str(uuid.uuid4()), additional_kwargs=extra))
        for ref_id, part in job.written:
            item = names.get(ref_id)
            if part != "detail" or item is None or item.facts is None:
                continue
            text = job.history[ref_id]["detail"]
            history = {"number": item.number, "name": item.facts.name, "text": text}
            messages.append(AIMessage(f"**History: {item.facts.name}**\n\n{text}", id=str(uuid.uuid4()),
                                      additional_kwargs={render.HISTORY_KEY: history}))
        return {"messages": messages, "history": job.history, "shop": job.shop, "shop_searched": job.searched}

    def pursue_goals(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The goals agent (app/agent/goal_agent.py): history and shop offers, as the customer's goals and the
        agent's own reading of the evidence and of each tool's outcome decide. Runs after a new list or a confirmed
        result in a chat with goals, and on the History / Where to buy buttons."""
        request = state.get("goal_request")
        if request:
            event = {"type": "customer_asked", "goal": request["goal"], "number": request["number"]}
        elif state.get("goal_event") == "confirmed":
            selected = set(state.get("selected_item_ids", []))
            event = {"type": "confirmed", "numbers": [n for n, r in shown(state).items() if r.id in selected]}
        else:
            event = {"type": "new_list"}
        job = goal_job(state, runtime, event)
        clear = {"goal_request": None, "goal_event": None}
        if deps.search_model is None:
            return {**clear, "goals": {"outcome": "no_model", "event": event["type"]}}
        context = ToolContext(user_id=runtime.context.user_id, chat_id=runtime.context.chat_id,
                              phase=state.get("phase") or "results", enabled=tools_on(runtime),
                              revision=state.get("published_revision") or 0,
                              services={"facts": qa_facts(state, runtime)})
        turn = budget.current()
        if turn is not None:  # its own bounded share of the message's budget, once per message
            turn.grant("model_calls", goal_agent.MAX_ROUNDS + goal_agent.MAX_SHOP_REQUESTS,
                       "customer_goals_model_calls")
            turn.grant("tool_calls", goal_agent.MAX_ROUNDS * 2, "customer_goals_tool_calls")
        result = goal_agent.run(deps.search_model, deps.registry, context, job)
        update = goal_update(state, job)
        if request and not update["messages"]:  # nothing to show: say why, by what happened (never a guess)
            update["messages"] = _say(goal_not_done(job, request))["messages"]
        return {**update, **clear, "goals": result.to_dict() | {"event": event["type"]}}

    def goal_not_done(job: goal_agent.GoalJob, request: dict) -> str:
        """The customer pressed History or Where to buy and the agent ended without anything to show."""
        reason = (job.finish or {}).get("reason")
        item = job.items.get(request["number"])
        if request["goal"] == "buy":
            if reason == "limit_reached" or job.limit_reached:
                return job.blocked_text(None, "daily_limit_reached")
            if reason == "provider_problem":
                return replies.OFFERS_FAILED
            if item is not None and (item.facts is None or not item.facts.usable):
                return job.blocked_text(item, "insufficient_identification")
        return replies.GOAL_NOT_DONE

    def goal_note(job: goal_agent.GoalJob) -> str:
        """The customer's goals and profile country for the QA agent's instructions (trusted, our own data)."""
        goals = [g for g in ("history", "buy") if job.wants.get(g)]
        return (f"The customer's goals in this chat: {', '.join(goals) or 'none ticked'}. Their profile country for "
                f"shop searches: {offers.COUNTRIES[job.country].name}.")

    def qa_facts(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """Our own facts per listed number, for get_identification (QA and goals agents)."""
        return {n: {"catalog_record": bool(r.numista_id), "found_by": r.found_by, "confidence": r.confidence,
                    "verification": r.verification, "verification_means": evaluation.VERIFICATION_MEANS,
                    "theme_status": r.theme_status,
                    "our_identification": evaluation.stated_identification(
                        r, deps.memory.get(runtime.context.chat_id, r.catalog_key) if r.catalog_key else None),
                    "provenance": "our sourced reference notes" if r.identification and
                    r.identification.source == "reference" else "our model's hypothesis, not verified by the "
                                                                "catalog"}
                for n, r in _on_screen(state).items()}

    def answer_question(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """The question-answering agent gets only our own data: list numbers and our LLM identification (on demand,
        through its tools), never the N# or a record link (D27)."""
        screen = _on_screen(state)
        analysis = _analysis(state)
        focus = () if analysis.refers_to_all else tuple(n for n in analysis.selected_numbers if n in screen)
        selected = set(state.get("selected_item_ids", []))
        job = goal_job(state, runtime, {"type": "conversation"})
        context = QAContext(
            kind=state["item_kind"],
            numbers=tuple(screen),
            selected_numbers=tuple(n for n, r in screen.items() if r.id in selected),
            facts=qa_facts(state, runtime),
            focus_numbers=focus,
            question=state.get("pending_question"),
            general=not screen and state.get("phase") not in AFTER_RESULTS,  # asked before any list
            user_id=runtime.context.user_id, chat_id=runtime.context.chat_id,
            phase=state.get("phase") or "results", enabled_tools=tools_on(runtime),
            goals=job if screen else None, goal_note=goal_note(job) if screen else "",
        )
        conversation = [render.for_model(m) for m in state["messages"] if isinstance(m, (HumanMessage, AIMessage))]
        failed = False
        try:
            last = deps.qa_agent.invoke({"messages": conversation}, context=context)["messages"][-1]
            text = str(last.text).strip() if isinstance(last, AIMessage) else ""
            if not text:
                raise NoAnswer
        except Exception as error:  # a reply, not a failed chat; what its tools already wrote or found is kept
            log.warning("question answering failed: %s", type(error).__name__)
            failures.record(runtime.context.chat_id, "model: qa", error)
            text, failed = replies.QA_FAILED, True
        update = goal_update(state, job) if screen else {"messages": []}
        return {**update, "messages": [*_say(text)["messages"], *update["messages"]],
                **({} if failed else {"pending_question": None})}  # kept for the next try

    def verify_candidate(state: SearchState, runtime: Runtime[ChatContext]) -> dict:
        """"Check in catalog" under an AI suggestion: ONE targeted lookup for that suggestion only (none when the
        same request's page is still in short-term memory). The suggestion keeps its id and number; it gets the
        catalog record it matches (N#, link, what is confirmed or contradicted) or "not found". The list is
        published again with that one card updated; no other result changes."""
        update = search_flow.verify_candidate(deps, state, runtime.context.chat_id, state["verify_number"],
                                              tools_on(runtime))
        refs = [ResultRef(**r) for r in update.get("results", state.get("results", []))]
        if update.get("results"):
            checked = next(r for r in refs if r.number == state["verify_number"])
            deps.store.update(runtime.context.chat_id, checked)
            published = {**state, **update}
            objective = objective_of(state)
            text = replies.results_texts(refs, published, objective, countries.name_of,
                                         search_flow.unchecked_hypotheses(published), plans_left(published))
            thematic = objective.mode == SearchMode.THEMATIC_SEARCH
            message = render.results_message(refs, state["item_kind"], intro=update["verify"]["text"],
                                             model_intro=update["verify"].get("model_text"),
                                             footer=text["footer"], revision=update["result_revision"],
                                             mine_label=replies.SAVE_LABEL if thematic else None)
            return {**update, "messages": [message], "published_revision": update["result_revision"],
                    "pictures_revision": update["result_revision"], "verify_number": None}
        return {**_say(update["verify"]["text"], update["verify"].get("model_text")),
                **{k: v for k, v in update.items() if k != "verify"},
                "verify_number": None}

    def suggest_new_chat(state: SearchState) -> dict:
        return _say(replies.NEW_CHAT.format(kind=state["item_kind"]))

    def finish(state: SearchState) -> dict:
        return _say(replies.FINISH)

    def tools_on(runtime: Runtime[ChatContext]) -> frozenset[str]:
        """The customer's tool switches (from the server, per run); None in the context: the defaults."""
        chosen = runtime.context.tools
        return chosen if chosen is not None else deps.registry.enabled({}, {})

    # --- Routing ---------------------------------------------------------------------------------------------
    def route_start(state: SearchState) -> str:
        """No input yet: greet and offer the buttons. A button click: program logic. Text: checked, then the LLM.
        (ChatService only runs the graph with a valid kind / method in the button phases.)"""
        if not state.get("messages"):
            return "ask_item_kind"
        if state.get("phase") == "choose_kind":
            return "set_item_kind"
        if state.get("phase") == "choose_era" and state.get("period_choice"):
            return "set_era"
        if state.get("method_choice") or state.get("phase") == "choose_method":
            return "set_method"
        if state.get("phase") == "await_photos" and state.get("photo_readings"):
            return "read_photos"
        if state.get("phase") == "choose_period" and state.get("period_choice"):
            return "set_period"
        if state.get("phase") in AFTER_RESULTS and state.get("mine_number"):
            return "mark_mine"  # the "This is mine" button
        if state.get("phase") in AFTER_RESULTS and state.get("not_mine_number"):
            return "not_mine"  # "This is not mine" under the only item
        if state.get("phase") in AFTER_RESULTS and state.get("goal_request"):
            return "pursue_goals"  # History / Where to buy under a result: the goals agent decides how
        if state.get("phase") in AFTER_RESULTS and state.get("verify_number"):
            return "verify_candidate"  # the "Check in catalog" button: one targeted lookup
        if state.get("show_held") and state.get("held_hits"):
            return "rerank_held"  # the skip button while the review step's question is open
        if state.get("more_search"):
            return "search_more"  # the "one more search" button: exactly one more lookup
        return "analyze_input" if looks_english(_last_customer_text(state)) else "reply_not_english"

    def route_after_analysis(state: SearchState) -> str:
        if state.get("analysis") is None:
            return END  # the message could not be read: answered already
        analysis = _analysis(state)
        phase = state["phase"]
        if analysis.intent == "not_english":
            return "reply_not_english"
        if analysis.mentions_defect:
            return "defect_notice"
        if analysis.intent == "off_topic":
            return "reply_off_topic"
        if phase in ("describe", "choose_period", "choose_era"):  # the period or description typed, no click
            if analysis.intent == "question" and not analysis.search_mode:
                # A general numismatic question (nothing to find yet): our QA agent and its knowledge tools answer
                # the question as asked; details it states are kept first.
                update = analysis.criteria_update
                return "note_details" if update is not None and update.states_something() else "answer_question"
            return "merge_criteria"
        update = analysis.criteria_update
        if analysis.intent in KEEPS_DETAILS and update is not None and update.states_something():
            return "note_details"  # the details first, then the message's own intent (route_after_note)
        return route_intent(state)

    def route_after_note(state: SearchState) -> str:
        if (state.get("dialogue") or {}).get("search_again"):
            return route_on_decision(state)  # "more, but the 50 ones": a new search with the new details
        return route_intent(state)

    def route_intent(state: SearchState) -> str:
        """After a list: the message's intent decides (details it states were applied first: note_details)."""
        analysis = _analysis(state)
        if analysis.intent == "request_more_results":  # the rest of the page first (free), else one more search
            return "show_considered" if state.get("considered") else (
                "search_more" if plans_left(state) else "merge_criteria")
        fixed = {"new_search": "suggest_new_chat", "finish": "finish", "reject": "reject_results",
                 "compare": "answer_question"}
        if analysis.intent in fixed:
            return fixed[analysis.intent]
        if analysis.intent in ("describe", "overview", "refine", "correct", "relax_constraint", "change_search_mode"):
            return "merge_criteria"  # more details after a result: the objective decides what follows
        # After a list: "this one is mine", or a question about the items (also "tell me more about number 3").
        return "mark_mine" if analysis.intent == "select" else "answer_question"

    def route_after_reject(state: SearchState) -> str:
        if state.get("not_mine_number"):
            return "not_mine"
        update = _analysis(state).criteria_update
        return "merge_criteria" if update and update.states_something() else "ask_more_details"

    def route_on_decision(state: SearchState) -> str:
        decision = decision_of(state)
        if state.get("held_hits"):  # the answer to the review step's question: rank the kept results again
            if _typed_answer(state) and not evidence.continues(state.get("held_identifications"), evidence.text_claims(
                    state.get("held_identifications") or [], _analysis(state).criteria_update, _criteria(state),
                    state["item_kind"]), by_years=True):
                return "identify_item"  # another item, or other years than the kept results were looked up for
            return "rerank_held"
        if decision.action == "ask_period" and _criteria(state).era == "old":
            return "ask_years"
        return {"ask": "ask_clarification", "ask_period": "ask_period", "overview": "name_currency",
                "acknowledge": "acknowledge", "insufficient": "explain_insufficient"}.get(decision.action,
                                                                                         "identify_item")

    def route_after_photos(state: SearchState) -> str:
        """Photos read: our hypotheses from them are searched at once (the photos are the full description); none
        (no country could be read): the clarification policy, as after a description. Unusable photos: done."""
        if state.get("held_hits") and state.get("phase") != "await_photos" and evidence.continues(
                state.get("held_identifications"), state.get("photo_hypotheses")):
            return "rerank_held"  # a photo of the other side, asked by the review step: rank the kept results
        # A photo of another item (another country or face value): searched as a new item, never merged into the
        # kept results (the search drops them).
        if state.get("photo_hypotheses"):
            return "identify_item"
        return END if state.get("phase") == "await_photos" else route_on_decision(state)

    def route_after_period(state: SearchState) -> str:
        if _criteria(state).era == "old" and not (_criteria(state).year_from or _criteria(state).year_to):
            return "ask_years"
        return route_on_decision(state)

    def route_after_search(state: SearchState) -> str:
        """A lookup that found nothing (or was not worth making) never discards our plausible hypotheses: they are
        ranked and shown as unverified AI suggestions (compare_results), with what the catalog did not confirm."""
        decision = state.get("search_decision") or {}
        if state.get("search_failed"):
            return "report_search_error"
        if decision.get("outcome") == "clarify" and state.get("agent_question"):
            return "ask_clarification"
        if state.get("catalog_hits") or state.get("identifications"):
            return "compare_results"
        if decision.get("outcome") == "finished":
            return "report_without_catalog"
        return "report_no_results"

    def route_after_compare(state: SearchState) -> str:
        """Nothing linked: say so (not a list of the country). Too many to show: more details first."""
        if search_flow.should_review(deps, state, objective_of(state)):
            return "review_search"  # unclear: our model chooses one more search, a question, or the list
        return route_after_review(state)

    def route_after_review(state: SearchState) -> str:
        action = state.get("review_next")  # set by the review step, cleared when done
        if action == "search":
            return "search_follow_up"
        if action == "ask" and state.get("agent_question"):
            return "ask_clarification"
        if state.get("search_outcome") in ("unconfirmed", "empty"):
            if not state.get("catalog_hits"):  # no record and no suggestion to show
                decision = state.get("search_decision") or {}
                return "report_without_catalog" if decision.get("outcome") == "finished" else "report_no_results"
            return "report_unconfirmed"
        count = len(state["results"])
        identification = objective_of(state).mode != SearchMode.THEMATIC_SEARCH
        if identification and count > MAX_RESULTS_SHOWN \
                and state.get("clarification_rounds", 0) < MAX_CLARIFICATION_ROUNDS \
                and _criteria(state).missing(dialogue.settled_fields(objective_of(state))):  # still worth asking
            return "ask_clarification"
        return "name_items"

    def has_goals(state: SearchState) -> bool:
        wants = state.get("wants") or {}
        return bool(wants.get("history") or wants.get("buy")) and deps.search_model is not None

    def route_after_presenting(state: SearchState) -> str:
        """A new list or a confirmed result in a chat with goals (history, buying): the goals agent next.
        Without goals there is nothing to decide: the reply is complete."""
        return "pursue_goals" if has_goals(state) else END

    def route_after_overview(state: SearchState) -> str:
        """A currency's examples: the goals agent only when one has our identification to write about (else it
        would be a model call with nothing to do)."""
        has_facts = any(r.get("identification") for r in state.get("results") or [])
        return "pursue_goals" if has_goals(state) and has_facts else END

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
    reply_nodes = (ask_item_kind, ask_description, ask_period, ask_years, reply_not_english,
               reply_off_topic, ask_clarification, acknowledge, explain_insufficient,
               ask_more_details, report_search_error, report_no_results, report_without_catalog, report_unconfirmed,
               not_mine, show_considered, verify_candidate,
               report_no_overview, answer_question, suggest_new_chat, finish)
    steps = (set_item_kind, set_era, set_method, read_photos, set_period, analyze_input, defect_notice, merge_criteria,
             note_details,
             reject_results,
             identify_item, search_catalog, search_more, compare_results, review_search, search_follow_up, rerank_held,
             name_items, rank_results, find_pictures,
             present_results, present_overview, mark_mine, pursue_goals,
             name_currency,
             browse_currency)
    for node in (*steps, *reply_nodes):
        graph.add_node(node.__name__, node)

    after_analysis = ["reply_not_english", "defect_notice", "reply_off_topic", "merge_criteria", "reject_results",
                      "mark_mine", "answer_question", "suggest_new_chat", "finish", "show_considered", "search_more",
                      "note_details"]
    graph.add_conditional_edges(
        START, route_start,
        ["ask_item_kind", "set_item_kind", "set_era", "set_method", "read_photos", "set_period", "mark_mine",
         "not_mine", "rerank_held", "pursue_goals",
         "search_more", "verify_candidate", "analyze_input", "reply_not_english"])
    graph.add_edge("set_item_kind", END)
    graph.add_edge("set_era", "ask_description")
    graph.add_edge("set_method", END)
    graph.add_conditional_edges("analyze_input", route_after_analysis, [*after_analysis, END])
    graph.add_conditional_edges("defect_notice", route_after_analysis, after_analysis[2:])
    decided = ["ask_clarification", "ask_period", "ask_years", "name_currency", "acknowledge", "explain_insufficient",
               "identify_item", "rerank_held"]
    graph.add_conditional_edges("note_details", route_after_note,
                                ["mark_mine", "answer_question", "show_considered", "search_more", "merge_criteria",
                                 *decided])
    graph.add_conditional_edges("reject_results", route_after_reject, ["merge_criteria", "ask_more_details", "not_mine"])
    graph.add_conditional_edges("merge_criteria", route_on_decision, decided)
    graph.add_conditional_edges("set_period", route_after_period, decided)
    graph.add_conditional_edges("read_photos", route_after_photos, [*decided, END])
    graph.add_edge("identify_item", "search_catalog")
    for search_node in ("search_catalog", "search_more", "search_follow_up"):
        graph.add_conditional_edges(search_node, route_after_search,
                                    ["report_search_error", "report_no_results", "compare_results",
                                     "ask_clarification", "report_without_catalog"])
    graph.add_conditional_edges("compare_results", route_after_compare,
                                ["ask_clarification", "name_items", "report_unconfirmed", "report_no_results",
                                 "report_without_catalog", "review_search"])
    graph.add_conditional_edges("review_search", route_after_review,
                                ["search_follow_up", "ask_clarification", "name_items", "report_unconfirmed",
                                 "report_no_results", "report_without_catalog"])
    graph.add_edge("rerank_held", "compare_results")
    # After the Numista lookup: our own names, then the Wikimedia Commons pictures (one after the other).
    graph.add_edge("name_items", "rank_results")  # then our model's ranking with tools
    graph.add_conditional_edges(
        "rank_results", lambda state: route_after_pictures(state) if deps.lazy_pictures else "find_pictures",
        ["find_pictures", "present_overview", "present_results"])
    graph.add_conditional_edges("find_pictures", route_after_pictures,
                                ["present_overview", "present_results"])
    graph.add_conditional_edges("name_currency", route_after_naming, ["browse_currency", END])
    graph.add_conditional_edges("browse_currency", route_after_browse,
                                ["report_search_error", "name_items", "report_no_overview"])
    graph.add_conditional_edges("present_results", route_after_presenting, ["pursue_goals", END])
    graph.add_conditional_edges("present_overview", route_after_overview, ["pursue_goals", END])
    graph.add_conditional_edges("mark_mine", route_after_presenting, ["pursue_goals", END])
    graph.add_edge("pursue_goals", END)
    for node in reply_nodes:
        graph.add_edge(node.__name__, END)
    return graph.compile(checkpointer=checkpointer, name="banknote_search")
