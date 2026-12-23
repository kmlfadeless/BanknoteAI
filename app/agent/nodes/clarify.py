"""Asking for what is still missing, and saying honestly when a search could not start. The policy chooses the question
(app/services/dialogue.py); our model writes one only when no fixed question fits."""

from __future__ import annotations

from collections.abc import Collection

from langgraph.runtime import Runtime

from app.agent import countries, prompts, replies
from app.agent.dependencies import Dependencies, tools_on
from app.agent.render import say
from app.agent.state import MAX_RESULTS_SHOWN, ChatContext, SearchState
from app.agent.state_view import catalog_listed, criteria_of, decision_of, kind_of, next_step
from app.domain.objective import ConstraintStatus
from app.services import dialogue, search_flow
from app.services.dialogue import objective_of


def ask_period(state: SearchState) -> dict:
    """Chosen by the clarification policy when the period is the most useful open question: buttons Modern /
    Old / I don't know (the customer may also type the years)."""
    objective = dialogue.ask_record(objective_of(state), dialogue.Decision("ask_period", ["period"],
                                                                           decision_of(state).code))
    return {**say(replies.ASK_PERIOD.format(kind=kind_of(state))), "phase": "choose_period",
            "period_asked": True, "objective": objective.model_dump(mode="json"),
            "clarification_rounds": state.get("clarification_rounds", 0) + 1}


def set_period(state: SearchState) -> dict:
    """A click on Modern / Old / I don't know: program logic, no LLM."""
    era = {"modern": "current", "historical": "old", "old": "old", "unknown": "unknown"}[state["period_choice"] or "unknown"]
    criteria = criteria_of(state).model_copy(update={"era": era})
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
    return say(replies.ASK_YEARS)


def _question_for_details(deps: Dependencies, state: SearchState, reason: str, settled: Collection[str] = ()) -> str:
    """Our model's question; a fixed one when it could not write one."""
    kind, criteria = kind_of(state), criteria_of(state)
    return deps.brain.clarification_question(kind, criteria, reason, settled) \
        or replies.more_details(kind, criteria.missing(settled))


def ask_more_details(deps: Dependencies, state: SearchState) -> dict:
    return say(_question_for_details(deps, state, prompts.REASON_REJECTED))


def ask_clarification(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """ONE question. Chosen by the clarification policy (a fixed, field-specific question: no LLM call), or by the
    search step's own decision (its question), or after a list too long to show (the LLM writes it)."""
    objective = objective_of(state)
    decision = decision_of(state)
    rounds = state.get("clarification_rounds", 0) + 1
    agent = state.get("agent_question")  # already checked against earlier questions (search_flow.may_ask)
    if agent:
        field_name = agent.get("field") or "other"
        objective = dialogue.ask_record(objective, dialogue.Decision("ask", [field_name], "search_step_asked"))
        return {**say(agent["question"]), "objective": objective.model_dump(mode="json"),
                "clarification_rounds": rounds, "agent_question": None}
    if question := search_flow.issuer_question(deps, state, criteria_of(state), objective,
                                               tools_on(deps, runtime)):  # sourced note
        objective = dialogue.ask_record(objective, dialogue.Decision("ask", ["country"], "ambiguous_issuer"))
        return {**say(question), "objective": objective.model_dump(mode="json"), "clarification_rounds": rounds}
    if decision.action == "ask" and decision.fields and not catalog_listed(state) \
            and not len(state.get("catalog_hits") or []) > MAX_RESULTS_SHOWN:
        objective = dialogue.ask_record(objective, decision)
        return {**say(replies.question_for(decision.fields[0], objective.mode, kind_of(state))),
                "objective": objective.model_dump(mode="json"), "clarification_rounds": rounds}
    too_many = len(state.get("catalog_hits", [])) > MAX_RESULTS_SHOWN
    reason = prompts.REASON_TOO_MANY if too_many else prompts.REASON_TOO_BROAD
    return {**say(_question_for_details(deps, state, reason, dialogue.settled_fields(objective))),
            "clarification_rounds": rounds}


def acknowledge(state: SearchState) -> dict:
    """The message changed nothing that a new search could use ("any" after a list): no request."""
    objective = objective_of(state)
    return say(replies.ACKNOWLEDGE.format(objective=replies.describe_objective(
        objective, criteria_of(state), kind_of(state), countries.name_of)))


def explain_insufficient(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """Nothing a search could start from, and nothing left worth asking: say so honestly (no request)."""
    objective, criteria = objective_of(state), criteria_of(state)
    notes = search_flow.knowledge_notes(deps, criteria, objective, tools_on(deps, runtime))
    text = replies.INSUFFICIENT.format(kind=kind_of(state))
    if notes:
        text += "\n\n" + "\n".join([replies.LOCAL_ONLY_NOTES, *search_flow.notes_text(notes)])
    return say(text)
