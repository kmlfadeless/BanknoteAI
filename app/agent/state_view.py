"""Reading a chat's state: what the graph's nodes and its routing both need to know, as plain functions of the state."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from app.agent.schemas import InputAnalysis, ResultRef, SearchCriteria
from app.agent.state import MAX_CLARIFICATION_ROUNDS, MAX_RESULTS_SHOWN, SearchState
from app.domain.objective import SearchObjective
from app.services import dialogue

AFTER_RESULTS = ("results", "selected")  # "selected": chats from before the list kept its details folded


def catalog_listed(state: dict) -> bool:
    """A list with at least one catalog record is on screen. A list of AI suggestions only confirms nothing: the
    dialogue still collects facts as before a list (fixed questions, the same policy)."""
    return state.get("phase") in AFTER_RESULTS and any(not ResultRef(**r).ai_only for r in state.get("results", []))


def plans_left(state: dict) -> bool:
    """Is there a planned lookup not tried yet ("One more search")?"""
    done = set(state.get("plans_done") or [])
    return any(i not in done for i in range(len(state.get("search_plans") or [])))


def analysis_of(state: SearchState) -> InputAnalysis:
    """The reading of the current message; nothing stated when there is none (it could not be read)."""
    return InputAnalysis(**(state.get("analysis") or {"intent": "describe"}))


def criteria_of(state: SearchState) -> SearchCriteria:
    return SearchCriteria(**state.get("criteria", {}))


def last_customer_text(state: SearchState) -> str:
    return next((str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")


def shown(state: SearchState) -> dict[int, ResultRef]:
    """The result list as shown: list number -> reference. Numbers stay the same for the whole result."""
    shown = state.get("results", []) if state.get("overview") else state.get("results", [])[:MAX_RESULTS_SHOWN]
    refs = [ResultRef(**r) for r in shown]  # a currency overview shows its whole list
    return {ref.number: ref for ref in refs}


def on_screen(state: SearchState) -> dict[int, ResultRef]:
    """What numbers in the customer's message refer to: the items of the list."""
    return shown(state) if state.get("phase") in AFTER_RESULTS else {}


def decision_of(state: SearchState) -> dialogue.Decision:
    data = (state.get("dialogue") or {}).get("decision") or {}
    return dialogue.Decision(data.get("action", "search"), list(data.get("fields", [])), data.get("code", ""))


def next_step(state: SearchState, objective: SearchObjective, criteria: SearchCriteria,
              material: bool = True) -> dialogue.Decision:
    return dialogue.decide(objective, criteria, state.get("clarification_rounds", 0), MAX_CLARIFICATION_ROUNDS,
                           after_results=catalog_listed(state), material=material)


def typed_answer(state: SearchState) -> bool:
    """This turn is the customer's typed answer stating details (not the skip button, not photos)."""
    analysis = analysis_of(state)
    return (not state.get("show_held") and not state.get("photo_hypotheses")
            and analysis.intent in ("describe", "refine", "correct")
            and analysis.criteria_update is not None and analysis.criteria_update.states_something())
