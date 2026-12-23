"""The list the customer sees, what they do with it (mine, not mine, check in the catalog, show the others), and the
replies when there is no list."""

from __future__ import annotations

from langgraph.runtime import Runtime

from app.agent import countries, render, replies
from app.agent.catalog import record_url
from app.agent.dependencies import Dependencies, has_goals, tools_on
from app.agent.render import say
from app.agent.schemas import ResultRef
from app.agent.state import MAX_RESULTS_SHOWN, ChatContext, SearchState
from app.agent.state_view import (
    AFTER_RESULTS,
    PUBLISHED,
    analysis_of,
    criteria_of,
    drafted,
    kind_of,
    on_screen,
    plans_left,
    shown,
)
from app.domain.denomination import written_unit
from app.domain.objective import SearchMode
from app.services import search_flow, search_results, selection
from app.services.dialogue import objective_of


def _save_results(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext], refs: list[ResultRef],
                  visible: bool = True) -> None:
    """A list shown: saved (our own data only). visible: in the customer's Found list now."""
    deps.store.add(runtime.context.chat_id, runtime.context.user_id, kind_of(state), refs, visible=visible)


def present_results(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """The list with honest statuses. Identification: saved in Found as the chat's outcome ("This is mine"
    narrows it). Thematic search: a bounded list of candidates, saved only when the customer saves one."""
    objective, view = objective_of(state), drafted(state)
    listed = [ResultRef(**r) for r in view.get("results", [])]
    refs, rest = listed[:MAX_RESULTS_SHOWN], [r for r in listed[MAX_RESULTS_SHOWN:] if r.catalog_key]
    # What fits but has no room in the list comes first in "show the others".
    considered = [{"id": r.catalog_key, "found_by": r.found_by, "ref": r.model_dump()} for r in rest]
    considered += [c for c in view.get("considered") or [] if c["id"] not in {r.catalog_key for r in rest}]
    thematic = objective.mode == SearchMode.THEMATIC_SEARCH
    # A record that contradicts the customer (their own catalogue number gives another item than they described) is
    # shown for what it is, and saved in Found only when they save it.
    unfit = [r for r in refs if r.verification == "contradicted"]
    _save_results(deps, state, runtime, [r for r in refs if r not in unfit], visible=not thematic)
    if unfit:
        _save_results(deps, state, runtime, unfit, visible=False)
    choose = thematic or bool(unfit)
    text = replies.results_texts(refs, view, objective, countries.name_of,
                                 search_results.unchecked_hypotheses(view), plans_left(view), len(rest))
    message = render.results_message(refs, kind_of(state), intro=text["intro"], footer=text["footer"],
                                     revision=view.get("result_revision", 0), more_search=plans_left(view),
                                     mine_label=replies.SAVE_LABEL if choose else None)
    return PUBLISHED | {"messages": [message], "results": [r.model_dump() for r in refs], "overview": False,
                        "considered": considered, "selected_item_ids": [],
                        "published_revision": view.get("result_revision", 0)}


def show_considered(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """"Show the others": the records of the last page that were ranked but not shown (no new request): first those that
    fit but had no room in the list, with what is known about them, then the rest."""
    chat_id = runtime.context.chat_id
    rejected = search_flow.still_rejected(state, criteria_of(state), lambda i: deps.memory.get(chat_id, i))
    considered = [c for c in state.get("considered") or [] if deps.memory.get(chat_id, c["id"])
                  and c["id"] not in rejected]
    fitting = [c for c in considered if c.get("ref")]
    page = (fitting or considered)[:MAX_RESULTS_SHOWN]
    left = [c for c in considered if c not in page]
    revision = state.get("result_revision", 0) + 1
    refs: list[ResultRef] = []
    for c in page:
        number = len(refs) + 1
        if fitting:
            refs.append(ResultRef(**c["ref"] | {"number": number, "revision": revision}))
            continue
        item = deps.memory.get(chat_id, c["id"])
        if item is None:  # expired a moment ago
            continue
        numista_id = item.catalog_ids.numista or item.id
        refs.append(ResultRef(id=item.id, number=number, kind=item.kind, numista_id=numista_id,
                              url=record_url(item), found_by=c.get("found_by", ""),
                              confidence="weak", conflicts=c.get("conflicts", []),
                              verification="contradicted" if c.get("conflicts") else "unverified",
                              theme_status="unverified" if objective_of(state).required_themes() else "",
                              revision=revision))
    if not refs:
        return say(replies.NOTHING_ELSE_ON_PAGE)
    message = render.results_message(refs, kind_of(state),
                                     intro=replies.MORE_FITTING_INTRO if fitting else replies.CONSIDERED_INTRO,
                                     footer=replies.CONSIDERED_FOOTER, revision=revision,
                                     mine_label=replies.SAVE_LABEL)
    _save_results(deps, state, runtime, refs, visible=False)
    return PUBLISHED | {"messages": [message], "results": [r.model_dump() for r in refs], "result_revision": revision,
                        "published_revision": revision, "considered": left, "overview": False}


def verify_candidate(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """"Check in catalog" under an AI suggestion: ONE targeted lookup for that suggestion only (none when the
    same request's page is still in short-term memory). The suggestion keeps its id and number; it gets the
    catalog record it matches (N#, link, what is confirmed or contradicted) or "not found". The list is
    published again with that one card updated; no other result changes."""
    update = search_flow.verify_candidate(deps, state, runtime.context.chat_id, state["verify_number"] or 0,
                                          tools_on(deps, runtime))
    refs = [ResultRef(**r) for r in update.get("results", state.get("results", []))]
    if update.get("results"):
        checked = next(r for r in refs if r.number == state["verify_number"])
        deps.store.update(runtime.context.chat_id, checked)
        published = {**state, **update}
        objective = objective_of(state)
        text = replies.results_texts(refs, published, objective, countries.name_of,
                                     search_results.unchecked_hypotheses(published), plans_left(published))
        thematic = objective.mode == SearchMode.THEMATIC_SEARCH
        message = render.results_message(refs, kind_of(state), intro=update["verify"]["text"],
                                         model_intro=update["verify"].get("model_text"),
                                         footer=text["footer"], revision=update["result_revision"],
                                         mine_label=replies.SAVE_LABEL if thematic else None)
        return {**update, "messages": [message], "published_revision": update["result_revision"],
                "pictures_revision": update["result_revision"], "verify_number": None}
    return {**say(update["verify"]["text"], update["verify"].get("model_text")),
            **{k: v for k, v in update.items() if k != "verify"},
            "verify_number": None}


def _facts(state: SearchState, fields: list[str]) -> str:
    """These details in the customer's own values: "1000 yen, 2004"."""
    criteria = criteria_of(state)
    years = "-".join(str(y) for y in dict.fromkeys((criteria.year_from, criteria.year_to)) if y)
    values = {"denomination": criteria.denomination, "currency": criteria.currency, "period": years,
              "country": ", ".join(countries.name_of(c) for c in criteria.countries)}
    return ", ".join(v for name, v in values.items() if name in fields and v)


def _which(state: SearchState, choice: selection.Choice | None, listed: dict[int, ResultRef]) -> dict:
    """No single item is meant for sure: ask, about the items in question only. Nothing chosen before changes."""
    out: dict = {"mine_number": None}
    if choice and choice.disputed:
        out["dialogue"] = {**(state.get("dialogue") or {}), "pick_conflict": [*choice.stated, *choice.disputed]}
        text = replies.pick_conflict(choice.latest, _facts(state, choice.stated), _facts(state, choice.disputed),
                                     choice.earlier)
    elif choice and len(choice.numbers) == 1:
        text = replies.MAY_BE_THIS.format(number=choice.numbers[0], what=_facts(state, choice.stated))
    elif choice and 1 < len(choice.numbers) < len(listed):
        text = replies.WHICH_OF_THESE.format(count=len(choice.numbers), what=_facts(state, choice.stated),
                                             numbers=replies.listed_numbers(choice.numbers))
    else:
        text = replies.WHICH_IS_YOURS.format(numbers=", ".join(map(str, listed)))
    return {**say(text), **out}


def mark_mine(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """"This is mine" (identification) or "Save" (thematic): a button (program logic, no LLM) or a message.
    An item picked by its details ("the 1000 yen one") is the one that fits them and everything said before; of several,
    only those are asked about, and one that contradicts an earlier detail is asked about, never chosen.
    Identification: Found keeps only those items. Thematic: each saved item is added to Found."""
    listed = shown(state)
    numbers = [state["mine_number"]] if state.get("mine_number") else analysis_of(state).selected_numbers
    mine = [listed[n] for n in dict.fromkeys(numbers) if n in listed]
    if not mine:
        choice = selection.on_the_list(deps, state, runtime.context.chat_id)
        if choice is None and len(listed) == 1 and not numbers:
            mine = list(listed.values())  # "this is it" about the only item
        elif choice and len(choice.numbers) == 1 and choice.certain:
            mine = [listed[choice.numbers[0]]]
        else:
            return _which(state, choice, listed)
    thematic = objective_of(state).mode == SearchMode.THEMATIC_SEARCH
    chosen = [ref.id for ref in mine]
    if thematic:  # added to what was saved before (also from earlier lists)
        deps.store.save(runtime.context.chat_id, chosen)
        chosen = list(dict.fromkeys([*state.get("selected_item_ids", []), *chosen]))
    else:
        deps.store.choose(runtime.context.chat_id, chosen)
    names = ", ".join(render.own_name(ref) for ref in mine)
    model_names = ", ".join(render.own_name(ref, catalog_id=False) for ref in mine)
    goals = has_goals(deps, state)
    reply = replies.SAVED_TO_FOUND if thematic else replies.MINE_SAVED_GOALS if goals else replies.MINE_SAVED
    them = "them" if len(mine) > 1 else "it"
    return {**say(reply.format(names=names, kind=kind_of(state), them=them),
                  model_text=reply.format(names=model_names, kind=kind_of(state), them=them)),
            "mine_number": None,
            "selected_item_ids": chosen, "goal_event": "confirmed" if goals and not thematic else None}


def _rejected(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext], rejected: list[str],
              overview: bool = False) -> dict:
    """Hidden from Found and left out of later searches, each with the facts it was rejected under. A checked AI
    suggestion is rejected with its catalog record: the record may turn up in a later search under its own id."""
    records = {ref.id: ref.catalog_key for ref in shown(state).values() if ref.catalog_key}
    rejected = list(dict.fromkeys(i for item in rejected for i in (item, records.get(item, item))))
    deps.store.hide(runtime.context.chat_id, rejected)
    basis = search_flow.rejection_basis(criteria_of(state))
    if overview:
        # A whole overview rejected: its summaries showed no design. A design clue named later may bring back the
        # one record that shows it (search_flow.reconsidered), never the others.
        basis = {**basis, search_flow.OVERVIEW_DESIGN: search_flow.design_terms(criteria_of(state))}
    return {"rejected_item_ids": list(dict.fromkeys([*state.get("rejected_item_ids", []), *rejected])),
            "rejected_under": {**(state.get("rejected_under") or {}), **{i: basis for i in rejected}},
            "selected_item_ids": []}


def reject_results(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """Leaves out the items named, the ones marked "mine", or the whole list when the customer rejects all of it
    (refers_to_all). A vague "not it" about several items rejects none of them: the new details decide.
    Each rejection keeps the facts it was made under (search_flow.still_rejected: a later correction of one of
    them may justify showing the item again, with a note)."""
    screen = on_screen(state)
    analysis = analysis_of(state)
    named = [screen[n].id for n in analysis.selected_numbers if n in screen]
    alone = [ref.id for ref in screen.values()] if len(screen) == 1 else []  # "not this one": the only result
    everything = [ref.id for ref in screen.values()] if analysis.refers_to_all else []
    rejected = named or everything or list(state.get("selected_item_ids", [])) or alone
    overview = bool(everything) and objective_of(state).mode == SearchMode.CURRENCY_OVERVIEW
    update = analysis.criteria_update
    if alone and rejected == alone and not (update and update.states_something()):
        # "not this one" about the only result: the same as the Not this one button
        return {"not_mine_number": next(iter(screen)), "pending_question": None}
    return {**_rejected(deps, state, runtime, rejected, overview), "pending_question": None}


def not_mine(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """"This is not mine" under the only item of a list (a button: program logic, no LLM): it leaves Found and
    later searches, and the reply says how to search again (what to tell, or One more search)."""
    listed = shown(state)
    ref = listed.get(state["not_mine_number"] or 0)
    update = _rejected(deps, state, runtime, [ref.id]) if ref is not None else {}
    text = replies.NOT_MINE + ("\n\n" + replies.NOT_MINE_MORE if plans_left(state) else "")
    return {**update, **say(text), "not_mine_number": None}


def report_search_error(state: SearchState) -> dict:
    return say(state.get("search_error") or replies.SEARCH_FAILED)


def report_without_catalog(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """The search step (or a rule) decided that a catalog request would not help now: say why, with our sourced
    notes when we have some. No request was sent."""
    objective, criteria = objective_of(state), criteria_of(state)
    reason = (state.get("search_decision") or {}).get("reason") or (state.get("search_decision") or {}).get("code")
    notes = search_flow.knowledge_notes(deps, criteria, objective, tools_on(deps, runtime))
    text = replies.without_catalog(reason, objective, kind_of(state))
    if notes:
        text += "\n\n" + "\n".join([replies.LOCAL_ONLY_NOTES, *search_flow.notes_text(notes)])
    if reason in ("no_plan_left", "equivalent_search_done"):
        text = replies.NO_MORE_SEARCHES.format(kind=kind_of(state))
    return say(text)


def _about_currency(state: SearchState) -> list[str]:
    """Nothing to list: say what became of the currency after a corrected country, or that only the currency the customer
    named keeps our model's own suggestions out."""
    known, criteria = search_results.known_in_other_currency(state), criteria_of(state)
    stated = criteria.currency or written_unit(criteria.denomination)
    doubt = replies.OTHER_CURRENCY.format(kind=kind_of(state), known=known, stated=stated) if known and stated else ""
    return [line for line in (replies.currency_hint(state), doubt) if line]


def report_no_results(state: SearchState) -> dict:
    if state.get("last_search", {}).get("no_plan_left"):
        return say(replies.NO_MORE_SEARCHES.format(kind=kind_of(state)))
    text = "\n\n".join([replies.NO_RESULTS.format(kind=kind_of(state)), *_about_currency(state)])
    if plans_left(state):
        text += "\n\n" + replies.MORE_SEARCH_OFFER
    return {**say(text), "phase": "describe" if state.get("phase") not in AFTER_RESULTS else state["phase"]}


def report_unconfirmed(state: SearchState) -> dict:
    """The lookup returned records, but none could be linked to the description or a hypothesis: not presented
    as matches (they stay available: "show the others", no new request)."""
    objective = objective_of(state)
    considered = state.get("considered") or []
    conflicts = list(dict.fromkeys(name for c in considered for name in c.get("conflicts", []))) \
        if all(c.get("conflicts") for c in considered) else []
    text = replies.unconfirmed(len(considered), replies.describe_objective(objective, criteria_of(state),
                                                                           kind_of(state), countries.name_of),
                               conflicts)
    text = "\n\n".join([text, *_about_currency(state)])
    if plans_left(state):
        text += "\n\n" + replies.MORE_SEARCH_OFFER
    return {**say(text), "phase": "results" if state.get("published_revision") else "describe"}
