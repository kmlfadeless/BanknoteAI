"""The start of a chat: the greeting and the buttons before a description. Program logic, no model."""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime

from app.agent import replies
from app.agent.dependencies import Dependencies, tools_on
from app.agent.render import say
from app.agent.state import ChatContext, SearchState
from app.agent.state_view import criteria_of, kind_of
from app.domain.objective import ConstraintStatus, SearchObjective
from app.services import dialogue


def ask_item_kind(state: SearchState) -> dict:
    """The first message of a chat, before any customer input. The page shows the Banknote / Coin buttons."""
    return {**say(replies.WELCOME), "phase": "choose_kind"}


def set_item_kind(state: SearchState) -> dict:
    """A click on Banknote or Coin: the kind came with the run's input. Next: Modern / Historical / Unknown."""
    return {**say(replies.ASK_ERA.format(kind=kind_of(state))), "phase": "choose_era",
            "method": "description", "objective": SearchObjective().model_dump(mode="json")}


def set_era(state: SearchState) -> dict:
    """A click on Modern / Historical / Unknown at the start: program logic, no LLM. The period counts as asked,
    so the dialogue policy never asks it again; then the photos or the description."""
    era = {"modern": "current", "historical": "old", "old": "old", "unknown": "unknown"}[state["period_choice"] or "unknown"]
    objective = dialogue.ask_record(SearchObjective(), dialogue.Decision("ask_period", ["period"], "start"))
    objective.asked = []
    if era == "unknown":
        objective.statuses["period"] = ConstraintStatus.UNKNOWN
    criteria = criteria_of(state).model_copy(update={"era": era})
    return {"criteria": criteria.model_dump(), "period_choice": None, "phase": "describe", "method": "description",
            "objective": objective.model_dump(mode="json"), "photo_offered": True}


def set_method(state: SearchState) -> dict:
    """A click on "By photo" (after the era, before a description): the upload step. "By description" back from
    it, or in chats saved while the start asked the method first: the description. Program logic, no LLM."""
    kind = kind_of(state)
    update: dict[str, Any] = {"method_choice": None, "photo_offered": False, "photo_readings": None}
    if state.get("phase") == "choose_method":
        update["objective"] = SearchObjective().model_dump(mode="json")
    if state.get("method_choice") == "photo":
        return {**say(replies.ASK_PHOTOS.format(kind=kind)), **update, "phase": "await_photos", "method": "photo"}
    return {**say(replies.ASK_DESCRIPTION.format(kind=kind)), **update, "phase": "describe",
            "method": "description"}


def ask_description(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """What to send: photos, words or both; words only where this deployment reads no photos."""
    photos = "analyze_photo" in tools_on(deps, runtime)
    return say((replies.ASK_PHOTOS_OR_DESCRIPTION if photos else replies.ASK_DESCRIPTION).format(
        kind=kind_of(state)))
