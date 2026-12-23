"""Beyond the search: the customer's goals (history, where to buy: goals agent) and their questions (question agent).
Both work with the same tools, on our own facts of the listed items."""

from __future__ import annotations

import json
import logging
import uuid

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime

from app.agent import goal_agent, render, replies
from app.agent.dependencies import Dependencies, tools_on
from app.agent.llm import NoAnswer
from app.agent.middleware import QAContext
from app.agent.render import say
from app.agent.state import ChatContext, SearchState
from app.agent.state_view import AFTER_RESULTS, analysis_of, on_screen, shown
from app.services import budget, evaluation, failures, offers
from app.tools.registry import ToolContext

log = logging.getLogger(__name__)


def _goal_job(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext], event: dict) -> goal_agent.GoalJob:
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


def _goal_update(state: SearchState, job: goal_agent.GoalJob) -> dict:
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


def _qa_facts(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """Our own facts per listed number, for get_identification (QA and goals agents)."""
    return {n: {"certainty": evaluation.certainty(r), "catalog_record": bool(r.numista_id), "found_by": r.found_by, "confidence": r.confidence,
                "verification": r.verification, "verification_means": evaluation.VERIFICATION_MEANS,
                "theme_status": r.theme_status,
                "our_identification": evaluation.stated_identification(
                    r, deps.memory.get(runtime.context.chat_id, r.catalog_key) if r.catalog_key else None),
                "provenance": "our sourced reference notes" if r.identification and
                r.identification.source == "reference" else "our model's hypothesis, not verified by the "
                                                            "catalog"}
            for n, r in on_screen(state).items()}


def pursue_goals(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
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
    job = _goal_job(deps, state, runtime, event)
    clear = {"goal_request": None, "goal_event": None}
    if deps.search_model is None:
        return {**clear, "goals": {"outcome": "no_model", "event": event["type"]}}
    context = ToolContext(user_id=runtime.context.user_id, chat_id=runtime.context.chat_id,
                          phase=state.get("phase") or "results", enabled=tools_on(deps, runtime),
                          revision=state.get("published_revision") or 0,
                          services={"facts": _qa_facts(deps, state, runtime)})
    turn = budget.current()
    if turn is not None:  # its own bounded share of the message's budget, once per message
        turn.grant("model_calls", goal_agent.MAX_ROUNDS + goal_agent.MAX_SHOP_REQUESTS,
                   "customer_goals_model_calls")
        turn.grant("tool_calls", goal_agent.MAX_ROUNDS * 2, "customer_goals_tool_calls")
    result = goal_agent.run(deps.search_model, deps.registry, context, job)
    update = _goal_update(state, job)
    if request and not update["messages"]:  # nothing to show: say why, by what happened (never a guess)
        update["messages"] = say(_goal_not_done(job, request))["messages"]
    return {**update, **clear, "goals": result.to_dict() | {"event": event["type"]}}


def _goal_not_done(job: goal_agent.GoalJob, request: dict) -> str:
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


def _goal_note(job: goal_agent.GoalJob) -> str:
    """The customer's goals and profile country for the QA agent's instructions (trusted, our own data)."""
    goals = [g for g in ("history", "buy") if job.wants.get(g)]
    return (f"The customer's goals in this chat: {', '.join(goals) or 'none ticked'}. Their profile country for "
            f"shop searches: {offers.COUNTRIES[job.country].name}.")


def answer_question(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """The question-answering agent gets only our own data: list numbers and our LLM identification (on demand,
    through its tools), never the N# or a record link (D27)."""
    screen = on_screen(state)
    analysis = analysis_of(state)
    focus = () if analysis.refers_to_all else tuple(n for n in analysis.selected_numbers if n in screen)
    selected = set(state.get("selected_item_ids", []))
    job = _goal_job(deps, state, runtime, {"type": "conversation"})
    context = QAContext(
        kind=state["item_kind"],
        numbers=tuple(screen),
        selected_numbers=tuple(n for n, r in screen.items() if r.id in selected),
        facts=_qa_facts(deps, state, runtime),
        focus_numbers=focus,
        question=state.get("pending_question"),
        general=not screen and state.get("phase") not in AFTER_RESULTS,  # asked before any list
        user_id=runtime.context.user_id, chat_id=runtime.context.chat_id,
        phase=state.get("phase") or "results", enabled_tools=tools_on(deps, runtime),
        goals=job if screen else None, goal_note=_goal_note(job) if screen else "",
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
    update = _goal_update(state, job) if screen else {"messages": []}
    return {**update, "messages": [*say(text)["messages"], *update["messages"]],
            **({} if failed else {"pending_question": None})}  # kept for the next try
