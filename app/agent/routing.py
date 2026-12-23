"""The graph's conditional edges: which node comes next. Plain functions of the state, no model call and no side effect;
the few that also depend on what this deployment has take `deps` first. `build_graph` names the possible targets."""

from __future__ import annotations

import re

from langgraph.graph import END

from app.agent import evidence
from app.agent.dependencies import Dependencies, has_goals
from app.agent.schemas import CriteriaUpdate
from app.agent.state import MAX_CLARIFICATION_ROUNDS, MAX_RESULTS_SHOWN, SearchState
from app.agent.state_view import (
    AFTER_RESULTS,
    BEFORE_RESULTS,
    analysis_of,
    criteria_of,
    decision_of,
    drafted,
    kind_of,
    last_customer_text,
    photos_in_question,
    plans_left,
    typed_answer,
)
from app.domain.objective import SearchMode
from app.services import dialogue, search_flow
from app.services.dialogue import objective_of

# Intents after a list whose own step does not apply details: details the message also states are kept first.
# ("new_search" details belong to another item, a new chat; "finish" ends the search.)
KEEPS_DETAILS = ("select", "question", "compare", "request_more_results")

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


def route_start(state: SearchState) -> str:
    """No input yet: greet and offer the buttons. A button click: program logic. Text: checked, then the LLM.
    (ChatService only runs the graph with a valid kind / method in the button phases.)"""
    if not state.get("messages"):
        return "ask_item_kind"
    if state.get("phase") == "choose_kind":
        return "set_item_kind"
    if state.get("phase") == "choose_era" and state.get("period_choice"):
        return "set_era"
    if state.get("method_choice"):
        return "set_method"
    if state.get("photo_readings"):  # words sent with the photos are read first: read_photos applies both
        return "analyze_input" if state.get("photo_text") and looks_english(last_customer_text(state)) \
            else "read_photos"
    if photos_in_question(state) and (evidence.chosen_source(last_customer_text(state))
                                      or dialogue.bare_reply(last_customer_text(state))):
        return "settle_photos"  # "the photo is right": no model call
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
    return "analyze_input" if looks_english(last_customer_text(state)) else "reply_not_english"


def route_after_analysis(state: SearchState) -> str:
    if state.get("photo_readings"):  # whatever the words are, the photos sent with them are used
        return "defect_notice" if analysis_of(state).mentions_defect else "read_photos"
    if state.get("analysis") is None:
        return END  # the message could not be read: answered already
    analysis = analysis_of(state)
    phase = state["phase"]
    if analysis.intent == "not_english":
        return "reply_not_english"
    if analysis.mentions_defect:
        return "defect_notice"
    if analysis.intent == "off_topic":
        return "reply_off_topic"
    if phase in (*BEFORE_RESULTS, "choose_period", "choose_era"):  # the period or description typed, no click
        if analysis.intent == "question" and not analysis.search_mode:
            # A general numismatic question (nothing to find yet): our QA agent and its knowledge tools answer
            # the question as asked; details it states are kept first.
            update = analysis.criteria_update
            return "note_details" if update is not None and update.states_something() else "answer_question"
        return "settle_photos" if photos_in_question(state) else "merge_criteria"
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
    analysis = analysis_of(state)
    if analysis.intent == "request_more_results":  # the rest of the page first (free), else one more search
        if state.get("held_hits"):
            return "rerank_held"  # the newest results are still waiting behind a question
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
    update = analysis_of(state).criteria_update
    return "merge_criteria" if update and update.states_something() else "ask_more_details"


def route_on_decision(state: SearchState) -> str:
    decision = decision_of(state)
    if state.get("held_hits"):  # the answer to the review step's question: rank the kept results again
        if typed_answer(state) and not evidence.continues(state.get("held_identifications"), evidence.text_claims(
                state.get("held_identifications") or [], analysis_of(state).criteria_update or CriteriaUpdate(), criteria_of(state),
                kind_of(state)), by_years=True):
            return "identify_item"  # another item, or other years than the kept results were looked up for
        return "rerank_held"
    if decision.action == "ask_period" and criteria_of(state).era == "old":
        return "ask_years"
    return {"ask": "ask_clarification", "ask_period": "ask_period", "overview": "name_currency",
            "acknowledge": "acknowledge", "insufficient": "explain_insufficient"}.get(decision.action,
                                                                                      "identify_item")


def route_after_photos(state: SearchState) -> str:
    """Photos read: our hypotheses from them are searched at once (the photos are the full description); none
    (no country could be read, or the customer's words say it is another item): the clarification policy, as after a
    description. Nothing usable, or the customer has to say whether the photo or the description is right: done."""
    if state.get("photo_conflict"):
        return END
    if state.get("held_hits") and state.get("phase") != "await_photos" and evidence.continues(
            state.get("held_identifications"), state.get("photo_hypotheses")):
        return "rerank_held"  # a photo of the other side, asked by the review step: rank the kept results
    # A photo of another item (another country or face value): searched as a new item, never merged into the
    # kept results (the search drops them).
    if state.get("photo_hypotheses"):
        return "identify_item"
    return END if state.get("phase") == "await_photos" else route_on_decision(state)


def route_after_period(state: SearchState) -> str:
    if criteria_of(state).era == "old" and not (criteria_of(state).year_from or criteria_of(state).year_to):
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


def route_after_compare(deps: Dependencies, state: SearchState) -> str:
    """Nothing linked: say so (not a list of the country). Too many to show: more details first."""
    if search_flow.should_review(deps, drafted(state), objective_of(state)):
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
    count = len(drafted(state)["results"])
    identification = objective_of(state).mode != SearchMode.THEMATIC_SEARCH
    if identification and count > MAX_RESULTS_SHOWN \
            and state.get("clarification_rounds", 0) < MAX_CLARIFICATION_ROUNDS \
            and criteria_of(state).missing(dialogue.settled_fields(objective_of(state))):  # still worth asking
        return "ask_clarification"
    return "name_items"


def route_after_presenting(deps: Dependencies, state: SearchState) -> str:
    """A new list or a confirmed result in a chat with goals (history, buying): the goals agent next.
    Without goals there is nothing to decide: the reply is complete."""
    return "pursue_goals" if has_goals(deps, state) else END


def route_after_overview(deps: Dependencies, state: SearchState) -> str:
    """A currency's examples: the goals agent only when one has our identification to write about (else it
    would be a model call with nothing to do)."""
    has_facts = any(r.get("identification") for r in state.get("results") or [])
    return "pursue_goals" if has_goals(deps, state) and has_facts else END


def route_after_pictures(state: SearchState) -> str:
    return "present_overview" if drafted(state).get("overview") else "present_results"


def route_after_ranking(deps: Dependencies, state: SearchState) -> str:
    """The Commons pictures now, or afterwards when the page asks for them."""
    return route_after_pictures(state) if deps.lazy_pictures else "find_pictures"


def route_after_naming(state: SearchState) -> str:
    return "browse_currency" if state.get("overview_plan") else END


def route_after_browse(state: SearchState) -> str:
    if state.get("search_failed"):
        return "report_search_error"
    return "name_items" if state.get("catalog_hits") else "report_no_overview"
