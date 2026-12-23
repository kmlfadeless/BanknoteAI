"""Reading a chat's state: what the graph's nodes and its routing both need to know, as plain functions of the state."""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from app.agent.schemas import InputAnalysis, ItemKind, ResultRef, SearchCriteria
from app.agent.state import MAX_CLARIFICATION_ROUNDS, MAX_RESULTS_SHOWN, ReadState
from app.domain.objective import SearchObjective
from app.services import dialogue

BEFORE_RESULTS = ("choose_method", "describe", "await_photos")  # the item is asked for: words, photos or both
AFTER_RESULTS = ("results", "selected")  # "selected": chats from before the list kept its details folded


def kind_of(state: ReadState) -> ItemKind:
    """Banknote or coin: a button, chosen before anything else can run."""
    kind = state["item_kind"]
    if kind is None:
        raise ValueError("the chat has no item kind yet")
    return kind


def catalog_listed(state: ReadState) -> bool:
    """A list with at least one catalog record is on screen. A list of AI suggestions only confirms nothing: the
    dialogue still collects facts as before a list (fixed questions, the same policy)."""
    return state.get("phase") in AFTER_RESULTS and any(not ResultRef(**r).ai_only for r in state.get("results", []))


def photos_in_question(state: ReadState) -> bool:
    """Is it open whether the photo or the customer's description is right?"""
    return bool(state.get("photo_conflict")) and state.get("phase") in BEFORE_RESULTS


def plans_left(state: ReadState) -> bool:
    """Is there a planned lookup not tried yet ("One more search")?"""
    done = set(state.get("plans_done") or [])
    return any(i not in done for i in range(len(state.get("search_plans") or [])))


def analysis_of(state: ReadState) -> InputAnalysis:
    """The reading of the current message; nothing stated when there is none (it could not be read)."""
    return InputAnalysis(**(state.get("analysis") or {"intent": "describe"}))


def criteria_of(state: ReadState) -> SearchCriteria:
    return SearchCriteria(**state.get("criteria", {}))


def last_customer_text(state: ReadState) -> str:
    return next((str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")


DRAFT_FIELDS = ("results", "overview")


def drafted(state: ReadState) -> dict:
    """The state with the list being prepared in place of the one on screen: for the steps between the search and the
    list (names, order, pictures, the review step, presenting)."""
    return {**state, **(state.get("draft") or {})}


def to_draft(state: ReadState, update: dict) -> dict:
    """A step's update with its list kept as the draft: the list on screen changes only when a new one is shown."""
    changed = {k: update[k] for k in DRAFT_FIELDS if k in update}
    if not changed:
        return update
    return {k: v for k, v in update.items() if k not in changed} | {"draft": {**(state.get("draft") or {}), **changed}}


# A published list replaces the draft and whatever an open question was holding back.
PUBLISHED = {"draft": None, "results_saved": True, "phase": "results", "held_hits": None, "held_identifications": None}


def shown(state: ReadState) -> dict[int, ResultRef]:
    """The result list as shown: list number -> reference. Numbers stay the same for the whole result."""
    shown = state.get("results", []) if state.get("overview") else state.get("results", [])[:MAX_RESULTS_SHOWN]
    refs = [ResultRef(**r) for r in shown]  # a currency overview shows its whole list
    published = state.get("published_revision")
    if published and any(ref.revision > published for ref in refs):
        return {}  # saved by an earlier version, which put the draft here: not the list the customer sees
    return {ref.number: ref for ref in refs}


def on_screen(state: ReadState) -> dict[int, ResultRef]:
    """What numbers in the customer's message refer to: the items of the list."""
    return shown(state) if state.get("phase") in AFTER_RESULTS else {}


def decision_of(state: ReadState) -> dialogue.Decision:
    data = (state.get("dialogue") or {}).get("decision") or {}
    return dialogue.Decision(data.get("action", "search"), list(data.get("fields", [])), data.get("code", ""))


def next_step(state: ReadState, objective: SearchObjective, criteria: SearchCriteria,
              material: bool = True) -> dialogue.Decision:
    return dialogue.decide(objective, criteria, state.get("clarification_rounds", 0), MAX_CLARIFICATION_ROUNDS,
                           after_results=catalog_listed(state), material=material)


def typed_answer(state: ReadState) -> bool:
    """This turn is the customer's typed answer stating details (not the skip button, not photos)."""
    analysis = analysis_of(state)
    return (not state.get("show_held") and not state.get("photo_hypotheses")
            and analysis.intent in ("describe", "refine", "correct")
            and analysis.criteria_update is not None and analysis.criteria_update.states_something())
