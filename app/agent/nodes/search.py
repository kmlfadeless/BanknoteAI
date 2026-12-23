"""From the facts to a ranked list: hypotheses, the catalog lookup (search agent), the review of an unclear outcome
(review agent), names, order (ranking agent) and pictures. The work is in
app/services/search_flow.py and search_results.py."""

from __future__ import annotations

from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from app.agent import evidence, vision
from app.agent.dependencies import Dependencies, tools_on
from app.agent.schemas import CriteriaUpdate, CurrencyOverview, Identification, ResultRef, ai_id
from app.agent.state import MAX_RESULTS_SHOWN, ChatContext, SearchState
from app.agent.state_view import analysis_of, criteria_of, drafted, kind_of, to_draft, typed_answer
from app.services import search_flow, search_results
from app.services.dialogue import objective_of
from app.services.enrichment import attach_pictures

BUTTON_TEXTS = {evidence.PHOTO_RIGHT, evidence.WORDS_RIGHT, "Banknote", "Coin", "By description", "Modern", "Historical", "Old", "Unknown", "I don't know",
                "Modern (still issued)", "Modern (last 25 years)"}  # the older label: chats saved before


def _customer_words(state: SearchState) -> str:
    """The customer's own typed messages (not the button labels), oldest first: the hypotheses see corrections."""
    words = [str(m.content) for m in state["messages"] if isinstance(m, HumanMessage)
             and str(m.content) not in BUTTON_TEXTS
             and not (state.get("photo_left_out") and vision.is_summary(str(m.content))) and not str(m.content).startswith(("Number ", "Check number "))]
    return "\n".join(words[-6:])


def identify_item(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """Hypotheses before the lookup: our LLM's own (no catalog data involved) and our sourced reference notes on
    the required themes. A thematic search asks the LLM for items showing the theme, not for one item."""
    objective, criteria = objective_of(state), criteria_of(state)
    if state.get("photo_hypotheses"):  # read from the customer's photos (read_photos): no identification call
        found = evidence.keep_specific(  # the same item seen before: its more specific hypothesis stays
            [Identification.model_validate(i) for i in state.get("identifications") or []],
            [Identification.model_validate(i) for i in state["photo_hypotheses"] or []])
    else:
        # A currency they are not sure of is no fact to start from; their own words, which the model gets too, still say it.
        facts = criteria.model_copy(update={"currency": None}) if "currency" in objective.soft_fields() else criteria
        read = deps.brain.identify(kind_of(state), facts, objective=objective.summary(),
                                   description=_customer_words(state))
        if read is not None:
            found = read
        else:  # the model failed: the hypotheses made from the same facts stay (a change of the
            # facts has dropped them already: apply_message), and the lookup works without any
            found = [i for i in map(Identification.model_validate, state.get("identifications") or [])
                     if i.source != "reference"]
    found += search_flow.reference_hypotheses(criteria, objective, found, tools_on(deps, runtime))
    return {"identifications": [i.model_dump() for i in found], "photo_hypotheses": None}


def search_catalog(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """At most ONE catalog lookup per turn (app/services/search_flow.py): the search step decides (or a
    documented deterministic rule); asking or stopping without a request are legitimate outcomes."""
    # A new message's search: reviewed once at most (the review step), nothing held from an earlier question.
    return search_flow.run_search(deps, state, runtime.context.user_id, runtime.context.chat_id,
                                  tools_on(deps, runtime), more=False, objective=objective_of(state)) | {
        "follow_up_done": False, "held_hits": None, "held_identifications": None, "review": None, "review_next": None}


def search_more(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """The customer asked for one more search: the next plan not tried yet (one request). Results held while a question
    is open are ranked together with what it finds, so they are neither lost nor shown later instead of its list."""
    held = search_flow.not_rejected(deps, state, runtime.context.chat_id, state.get("held_hits") or [])
    restored = {"identifications": state["held_identifications"]} if held and state.get("held_identifications") else {}
    found = search_flow.run_search(deps, {**state, **restored}, runtime.context.user_id, runtime.context.chat_id,
                                   tools_on(deps, runtime), more=True, objective=objective_of(state))
    if held and not found.get("search_failed"):
        found |= restored | {"catalog_hits": search_flow.merged_hits(found.get("catalog_hits") or [], held),
                             "held_hits": None, "held_identifications": None}
    return found | {"more_search": None, "photo_conflict": None}


def review_search(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """After an unclear automatic search, our model chooses: one more search, one question before showing the
    results, or show them (app/agent/review_agent.py; the server checks and runs the choice)."""
    return search_flow.review(deps, drafted(state), runtime.context.user_id, runtime.context.chat_id, tools_on(deps, runtime),
                              objective_of(state))


def search_follow_up(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """The review step's one more search (the turn's second and last automatic catalog request)."""
    return search_flow.follow_up_search(deps, state, runtime.context.user_id, runtime.context.chat_id,
                                        tools_on(deps, runtime), objective_of(state))


def rerank_held(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """The results kept while the review step's question was open: ranked again with the answer (or shown on
    the skip button), without a new request. The answer, a photo of the other side or the customer's
    typed words, adds what it shows to the hypotheses the results were found with (app/agent/evidence.py: one
    merge for both; another item is searched anew by the router instead). Without what the customer rejected since."""
    held, record = state.get("held_identifications"), None
    if held and state.get("photo_hypotheses"):
        held, record = evidence.merge_photos(held, state["photo_hypotheses"] or [])
    elif held and typed_answer(state):
        held, record = evidence.merge_text(held, analysis_of(state).criteria_update or CriteriaUpdate(), criteria_of(state),
                                           kind_of(state))
    return {**({"clarification": record} if record else {}),
            "catalog_hits": search_flow.not_rejected(deps, state, runtime.context.chat_id, state.get("held_hits") or []),
            "held_hits": None, "show_held": None,
            **({"identifications": held} if held is not None else {}), "held_identifications": None,
            "follow_up_done": True, "agent_question": None, "search_failed": False, "photo_hypotheses": None,
            "review_next": None, "photo_conflict": None}


def compare_results(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """Local ranking by independent evidence and the presentation policy (no LLM call). Its list is a draft: the one on
    screen stays until this one is shown."""
    return to_draft({}, search_results.rank_and_present(deps, state, runtime.context.chat_id, objective_of(state)))


def name_items(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """Every shown item gets a name of our own (saved in Found instead of Numista's title): an item the LLM
    identification does not cover is compared locally with our LLM's list of the currency's notes. The overview
    has that list already; a search asks our LLM for it only if some shown item has no name (no catalog data
    goes to the LLM: only the customer's criteria)."""
    draft = drafted(state)
    refs = [ResultRef(**r) for r in draft.get("results", [])]
    shown_refs = refs if draft.get("overview") else refs[:MAX_RESULTS_SHOWN]
    unnamed = [ref for ref in shown_refs if ref.identification is None]
    if not unnamed:
        return {"naming": {"unnamed": 0}}
    plan = state.get("overview_plan") if draft.get("overview") else None
    known = plan.get("info") if plan else None
    asked_llm = not known
    info = CurrencyOverview(**known) if known else deps.brain.overview(kind_of(state), criteria_of(state))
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
    return to_draft(state, {
        "results": [r.model_dump() for r in refs],
        "naming": {"unnamed": len(unnamed), "named": named, "asked_llm": asked_llm, "llm_notes": len(notes)}})


def rank_results(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """Our model orders the shown catalog results with tools (photo similarity, fit to the description, its own
    free-picture searches): app/agent/ranking_agent.py. Skipped for a currency overview, without a tool-calling
    model, or with fewer than two catalog results."""
    return to_draft(state, search_results.rank_with_agent(
        deps, drafted(state), runtime.context.user_id, runtime.context.chat_id, tools_on(deps, runtime)))


def find_pictures(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """After the Numista lookup (when pictures are not loaded lazily by the page): Commons pictures."""
    return to_draft(state, attach_pictures(deps, drafted(state), runtime.context.chat_id, tools_on(deps, runtime)))
