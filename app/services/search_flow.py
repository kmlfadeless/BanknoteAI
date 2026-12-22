"""One search turn, outside the graph builder: plan, decide (model or documented deterministic rule), look up at
most once, rank locally, choose what to present. The graph nodes call these functions and route on their results.

Decision sources are explicit in `search_decision` (developer log):
- by "model": the tool-calling search step chose (searched / clarify / finished);
- by "deterministic": a documented fast path (no search model; a catalogue number the customer gave; one plan for
  the country the customer named) or the fallback after a model FAILURE (no decision, invalid call, provider error,
  budget) -- and only when the plan follows the customer's own stated constraints (`safe_fallback`).
A model's decision to ask or to stop is never overridden by a search.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json

from app.agent import countries, lookup, replies
from app.agent.catalog import CatalogError, catalog_number, numista_url
from app.agent.schemas import Identification, ItemDetails, ResultRef, SearchCriteria
from app.agent.schemas import ai_id as schemas_ai_id
from app.agent.state import MAX_CLARIFICATION_ROUNDS, MAX_RESULTS_SHOWN
from app.domain.objective import SETTLED, SearchMode, SearchObjective
from app.domain.denomination import face_value, same_unit, unit_of
from app.domain.ranking import Code, shows
from app.knowledge import themes as theme_data
from app.services import budget, dialogue, evaluation, presentation
from app.agent import ranking_agent, review_agent, search_agent
from app.tools.registry import ToolContext, ToolRefused
from app.agent.search_agent import SearchJob

SEARCH_LIMIT = MAX_RESULTS_SHOWN * 3


def unavailable_reply(error: CatalogError) -> str:
    """Our own message for a catalog that cannot be used now (never the raw exception)."""
    reason = getattr(error, "reason", "")
    if reason.startswith("quota_") or reason == "rate_limited":
        return replies.CATALOG_PAUSED
    if reason.startswith("budget_"):
        return replies.CATALOG_BUDGET
    return replies.SEARCH_FAILED


THEME_NOTES, ISSUER_NOTES = "search_theme_knowledge", "search_issuer_knowledge"  # tools that may be off


def ambiguous_issuer(deps, criteria: SearchCriteria, enabled: frozenset[str]) -> str | None:
    """Words that several issuers print ("Banco Nacional") and no country: ask before spending a request (a sourced
    note: only while the issuer knowledge tool is on)."""
    if criteria.countries or criteria.regions or ISSUER_NOTES not in enabled:
        return None
    words = " ".join(v for v in (criteria.place_text, criteria.currency, *criteria.other) if v)
    if not words.strip():
        return None
    top = next(iter(deps.knowledge(words, criteria.year_from, criteria.year_to, 1)), None)
    if top and top.get("kind") == "disambiguation" and "exact" in top.get("matched_by", []):
        return replies.AMBIGUOUS_ISSUER.format(title=top["title"], text=top["text"],
                                               source=top["sources"][0]["title"])
    return None


def knowledge_notes(deps, criteria: SearchCriteria, objective: SearchObjective, enabled: frozenset[str]) -> list[dict]:
    """Our sourced notes for the objective, shown to the customer: motifs of the required themes first, then issuer
    notes. Only notes that fit the customer's place and period and none of their exclusions (an India elephant
    search never answers with a Kenyan note). Each kind of note only while its tool is on."""
    notes = []
    ids = [theme_data.expand(t).theme_id for t in objective.required_themes()]
    if ids and all(ids) and THEME_NOTES in enabled:
        excluded = [i for i in (theme_data.expand(t).theme_id for t in objective.excluded_themes()) if i]
        notes += theme_data.motifs(ids, criteria.countries, criteria.year_from, criteria.year_to, 3,
                                   excluded_places=criteria.excluded_countries, excluded_themes=excluded)
    words = " ".join(v for v in (criteria.place_text, criteria.currency, criteria.denomination, *criteria.other) if v)
    if words.strip() and ISSUER_NOTES in enabled:
        hits = deps.knowledge(words, criteria.year_from, criteria.year_to, 2)
        notes += [n for n in hits
                  if (n.get("kind") not in ("country", "theme") or len(hits) == 1) and _fits(n, criteria)]
    return notes[:4]


def _fits(note: dict, criteria: SearchCriteria) -> bool:
    """A note of another place or period than the customer's (or of an excluded place) is not an answer."""
    places = set(note.get("places") or ())
    if places & set(criteria.excluded_countries):
        return False
    if places and criteria.countries and not places & {*criteria.countries, *criteria.related_countries}:
        return False
    low, high = (list(note.get("years") or ()) + [None, None])[:2]
    return theme_data.fits_years(low, high, criteria.year_from, criteria.year_to)


def notes_text(notes: list[dict]) -> list[str]:
    return [f"- **{n['title']}**: {n['text']} (Source: {n['sources'][0]['title']})" if n.get("sources")
            else f"- **{n['title']}**: {n['text']}" for n in notes]


def local_only_reply(deps, criteria: SearchCriteria, objective: SearchObjective, enabled: frozenset[str]) -> str:
    notes = knowledge_notes(deps, criteria, objective, enabled)
    if not notes:
        return f"{replies.LOCAL_ONLY} {replies.LOCAL_ONLY_NOTHING}"
    return "\n".join([replies.LOCAL_ONLY, "", replies.LOCAL_ONLY_NOTES, *notes_text(notes), "",
                      replies.LOCAL_ONLY_NOTHING])


def reference_hypotheses(criteria: SearchCriteria, objective: SearchObjective, known: list[Identification],
                         enabled: frozenset[str]) -> list[Identification]:
    """Sourced reference notes of items showing the required themes, as hypotheses with source "reference" (only
    those that fit the customer's place and years; not already proposed by our model)."""
    ids = [theme_data.expand(t).theme_id for t in objective.required_themes()]
    if not ids or not all(ids) or THEME_NOTES not in enabled:
        return []
    out = []
    excluded = [i for i in (theme_data.expand(t).theme_id for t in objective.excluded_themes()) if i]
    for note in theme_data.motifs(ids, criteria.countries, criteria.year_from, criteria.year_to, 4,
                                  excluded_places=criteria.excluded_countries, excluded_themes=excluded):
        country = countries.name_of(note["places"][0]) if note["places"] else ""
        year_from, year_to = note["years"]
        if any(evaluation.face_value(k.denomination) == evaluation.face_value(note["denomination"])
               and countries.find_places(k.country).countries == note["places"] for k in known):
            continue
        out.append(Identification(title=note["title"].split(":")[0], country=country,
                                  denomination=note["denomination"], currency=note["currency"], year_from=year_from,
                                  year_to=year_to, description=note["text"], obverse=", ".join(note["themes"]),
                                  source="reference"))
    return out


def safe_fallback(plans: list[lookup.Plan], criteria: SearchCriteria, candidates: list[Identification]) -> str | None:
    """Documented safe cases for a deterministic search after a model failure: the customer's own catalogue number,
    or one page of the country the CUSTOMER named, covering our hypotheses."""
    if not plans:
        return None
    first = plans[0]
    if first.method == lookup.BY_NUMBER and first.source == "customer":
        return "customer_number"
    if first.method == lookup.BY_COUNTRY and candidates:
        named_codes = criteria.countries and first.codes and set(first.codes) <= set(
            [*criteria.countries, *criteria.related_countries])
        named_text = not first.codes and criteria.place_text and \
            first.country.strip().casefold() == criteria.place_text.strip().casefold()
        if named_codes or named_text:
            return "customer_country_page"
    return None


def _fast_path(plans: list[lookup.Plan], criteria: SearchCriteria, objective: SearchObjective) -> str | None:
    """No model call needed: the deterministic choice is the only sensible one."""
    if plans and plans[0].method == lookup.BY_NUMBER and plans[0].source == "customer":
        return "customer_number"
    real = [p for p in plans if p.method != lookup.BY_DESCRIPTION]
    if objective.mode == SearchMode.IDENTIFICATION and len(real) == 1 and criteria.countries and real[0].codes \
            and set(real[0].codes) <= {*criteria.countries, *criteria.related_countries}:
        return "single_plan_for_customer_country"
    return None


def may_ask(state: dict, objective: SearchObjective, field_name: str) -> bool:
    """A question is allowed while rounds are left and this field was not asked before in this mode."""
    return state.get("clarification_rounds", 0) < MAX_CLARIFICATION_ROUNDS \
        and not objective.was_asked(field_name, objective.mode)


def issuer_question(deps, state: dict, criteria: SearchCriteria, objective: SearchObjective,
                    enabled: frozenset[str]) -> str | None:
    """The informative "which issuer?" question, once per mode (then the customer's answer, or "no idea", stands)."""
    if not may_ask(state, objective, "country") or objective.explicit("country") in SETTLED:
        return None
    return ambiguous_issuer(deps, criteria, enabled)


# --- Rejected results ------------------------------------------------------------------------------------------
def rejection_basis(criteria: SearchCriteria) -> dict[str, list[str]]:
    """The facts a rejection was made under (field -> its values, our own data), to tell later whether one was
    corrected."""
    def atoms(value) -> list[str]:
        if isinstance(value, tuple):
            return [a for v in value for a in atoms(v)]
        return [] if value in (None, "") else [str(value).casefold()]

    return {name: found for name, value in dialogue.values_of(criteria).items() if (found := atoms(value))}


# Kept with a rejection of a whole currency overview ("none of these"): the design words known then. Its summaries
# showed no design, so the customer could not have rejected a design they had not seen yet.
OVERVIEW_DESIGN = "design"


def design_terms(criteria: SearchCriteria) -> list[str]:
    """What the customer said is shown or printed on the item (our own data, for the rejection basis)."""
    return sorted({" ".join(t.casefold().split()) for s in criteria.sides for t in (*s.features, *s.inscriptions)
                   if t.strip()})


def _shows_any(item: ItemDetails, terms: list[str]) -> bool:
    """Does the record itself (title, sides) show one of these terms? Read here, in memory only."""
    words = theme_data.stems(f"{item.title} {item.obverse or ''} {item.reverse or ''}")
    return any(shows(t, words) for t in evaluation.theme_alternatives(terms))


def reconsidered(state: dict, criteria: SearchCriteria, item_of=None) -> dict[str, list[str]]:
    """Rejected items that may be shown again: a fact the rejection was made under has since been corrected, i.e.
    replaced by another value (meaningful new evidence). Item id -> the corrected fields. More details alone never
    undo a rejection ("not this one" stays true), and neither does a relaxed or withdrawn value. One exception: an
    item of a whole overview the customer rejected before naming any design comes back when its own record shows a
    design clue named since ("Mine has Mount Fuji"). item_of: item id -> the record in memory, or None."""
    now = rejection_basis(criteria)
    design = design_terms(criteria)
    basis = state.get("rejected_under") or {}
    out = {}
    for item_id in state.get("rejected_item_ids") or []:
        made_under = basis.get(item_id) or {}
        changed = [f for f, values in made_under.items()
                   if f != OVERVIEW_DESIGN and f in now and not set(values) <= set(now[f])]
        new = [t for t in design if t not in made_under.get(OVERVIEW_DESIGN, [])]
        if OVERVIEW_DESIGN in made_under and new and item_of is not None:
            item = item_of(item_id)
            if item is not None and _shows_any(item, new):
                changed.append(OVERVIEW_DESIGN)
        if changed:
            out[item_id] = changed
    return out


def still_rejected(state: dict, criteria: SearchCriteria, item_of=None) -> set[str]:
    """The rejected items left out of this search (all of them, except those `reconsidered`)."""
    return set(state.get("rejected_item_ids") or []) - set(reconsidered(state, criteria, item_of))


def run_search(deps, state: dict, user_id: str, chat_id: str, enabled: frozenset[str], more: bool,
               objective: SearchObjective, plan_index: int | None = None, plan_words: str = "") -> dict:
    """plan_index: the plan the review step chose (`follow_up_search`): run as the turn's automatic follow-up;
    plan_words: its title words for a text search (checked by the review step against our evidence)."""
    criteria = SearchCriteria(**state.get("criteria", {}))
    if "search_catalog" not in enabled:  # local-only mode: no catalog request at all
        return {"search_failed": True, "search_error": local_only_reply(deps, criteria, objective, enabled),
                "catalog_hits": [], "search_decision": {"by": "deterministic", "outcome": "finished",
                                                        "code": "catalog_switched_off"},
                "last_search": {"skipped": "catalog switched off (local-only mode)", "requests": 0}}
    if not more and (question := issuer_question(deps, state, criteria, objective, enabled)):  # no request
        asked = dialogue.ask_record(objective, dialogue.Decision("ask", ["country"], "ambiguous_issuer"))
        return {"search_failed": True, "search_error": question, "catalog_hits": [],
                "objective": asked.model_dump(mode="json"),
                "clarification_rounds": state.get("clarification_rounds", 0) + 1,
                "search_decision": {"by": "deterministic", "outcome": "clarify", "code": "ambiguous_issuer"},
                "last_search": {"skipped": "ambiguous issuer: asked first", "requests": 0}}
    candidates = [Identification(**i) for i in state.get("identifications", [])]
    place_from = "customer"
    planning = criteria
    if "period" in objective.soft_fields():  # an uncertain period never rules a hypothesis out
        planning = criteria.model_copy(update={"year_from": None, "year_to": None, "era": None})
    if not criteria.has_place():  # for the description search: the countries our hypotheses expect
        named = " ; ".join(c.country for c in candidates)
        places = deps.tools["find_country"].invoke({"text": named, "year_from": criteria.year_from,
                                                    "year_to": criteria.year_to}) if named else None
        if places and places["countries"]:
            planning = criteria.with_place(places["countries"][:3], [], [], None)
            place_from = "hypotheses"
    trace: list[dict] = []
    last_search = {"mode": str(objective.mode), "candidates": len(candidates),
                   "candidate_sources": sorted({c.source for c in candidates}),
                   "place_from": place_from if planning.has_place() else "none", "countries": planning.countries,
                   "related_countries": planning.related_countries, "regions": planning.regions,
                   "place_text": planning.place_text, "era": planning.era, "queries": trace}
    searched_keys = [tuple(k) for k in state.get("searched_keys") or []]
    if more:
        plans = [lookup.Plan(**p) for p in state.get("search_plans", [])]
        done = list(state.get("plans_done") or [])
        if plan_words and plan_index is not None and plan_index < len(plans) and plan_index not in done \
                and plans[plan_index].method == lookup.BY_DESCRIPTION:
            plans[plan_index] = dataclasses.replace(plans[plan_index], words=plan_words)
    else:
        def resolve(text, year_from, year_to):
            return deps.tools["find_country"].invoke({"text": text, "year_from": year_from,
                                                      "year_to": year_to})["countries"]

        plans = lookup.plan_searches(state["item_kind"], candidates, planning, resolve, trace)
        if objective.mode == SearchMode.THEMATIC_SEARCH:
            plans = [p for p in plans if p.method != lookup.BY_DESCRIPTION]  # a title search cannot see a design
            if not candidates and dialogue.scope_open(objective, criteria) and may_ask(state, objective, "country"):
                # No example to show: narrowing the place is now the useful question (no request).
                question = {"field": "country", "question": replies.question_for("country", objective.mode,
                                                                                 state["item_kind"])}
                return {"search_plans": [], "plans_done": [], "search_failed": False, "catalog_hits": [],
                        "agent_question": question, "last_search": last_search | {"requests": 0},
                        "search_decision": {"by": "deterministic", "outcome": "clarify", "code": "thematic_scope"}}
            if not candidates:  # nothing we could check a page against: a request would list unrelated items
                return {"search_plans": [], "plans_done": [], "search_failed": False, "catalog_hits": [],
                        "search_decision": {"by": "deterministic", "outcome": "finished", "code": "thematic_ready",
                                            "reason": "no_plausible_candidates"},
                        "last_search": last_search | {"requests": 0}}
        done = []
    if "search_by_catalog_number" not in enabled:  # switched off: no number plans either
        plans = [p for p in plans if p.method != lookup.BY_NUMBER]
    # Never pay twice for the same request in this chat: an equivalent plan already executed is skipped.
    repeated = [i for i, p in enumerate(plans) if i not in done and _key(p, planning) in searched_keys]
    done = list(dict.fromkeys([*done, *repeated]))
    left = [i for i in range(len(plans)) if i not in done]
    base = {"search_plans": [p.to_dict() for p in plans], "plans_done": done}
    if not left:
        reused = _reuse(deps, state, chat_id, criteria, [_key(plans[i], planning) for i in repeated])
        if reused:  # the same request was made before and its page is still in short-term memory: rank it again
            return base | {"search_failed": False, "catalog_hits": reused, "search_error": None,
                           "search_decision": {"by": "deterministic", "outcome": "searched",
                                               "code": "reused_equivalent_search"},
                           "last_search": last_search | {"requests": 0, "plans": len(plans),
                                                         "reused_hits": len(reused)}}
        code = "equivalent_search_done" if repeated else "no_plan_left"
        return base | {"search_failed": False, "catalog_hits": [],
                       "search_decision": {"by": "deterministic", "outcome": "finished", "code": code},
                       "last_search": last_search | {"requests": 0, "plans": len(plans), "no_plan_left": True,
                                                     "skipped_equivalent": len(repeated)}}
    ordered = [plans[i] for i in left]
    job = SearchJob(deps.catalog, deps.comparator, state["item_kind"], candidates, planning, ordered, trace,
                    SEARCH_LIMIT, objective=objective.summary(), already_searched=set(searched_keys),
                    observed_countries={*criteria.countries, *criteria.related_countries},
                    automatic=not more or plan_index is not None)
    decision = {"by": "deterministic", "outcome": "", "code": ""}
    fast = None if more else _fast_path(ordered, criteria, objective)
    if plan_index is not None:  # chosen by the review step; refused when it became an equivalent of a done one
        decision = {"by": "model", "outcome": "searched", "code": "review_search_again"}
        if plan_index not in left:
            return base | {"search_failed": False, "catalog_hits": [], "search_decision": decision | {
                "outcome": "finished", "code": "review_plan_not_left"}, "last_search": last_search | {"requests": 0}}
        try:
            job.run_option(left.index(plan_index))
        except ToolRefused:
            pass
    elif more:
        decision["code"] = "customer_asked_one_more_search"
    elif deps.search_model is not None and fast is None:
        context = ToolContext(user_id=user_id, chat_id=chat_id, phase=state.get("phase") or "describe",
                              enabled=enabled, revision=state.get("result_revision", 0),
                              services={"knowledge": deps.knowledge})
        agent_run = search_agent.run(deps.search_model, deps.registry, context, job)
        last_search["agent"] = agent_run.to_dict() | {"tool_calls": context.calls}
        decision = {"by": "model", "outcome": agent_run.outcome, "code": agent_run.outcome}
        if agent_run.outcome == "clarify" and not may_ask(state, objective, job.decision.get("field") or "other"):
            decision |= {"outcome": "clarify_refused", "code": "question_already_asked_or_no_rounds_left"}
            job.decision = None  # a repeated question is not a decision: treated like a failure below
        if agent_run.outcome == "clarify" and job.decision is not None:
            return base | {"search_failed": False, "catalog_hits": [], "search_decision": decision,
                           "agent_question": job.decision, "last_search": last_search | {"requests": 0}}
        if agent_run.outcome in ("finished", "catalog_off"):
            decision["reason"] = (job.decision or {}).get("reason", "catalog_off")
            return base | {"search_failed": False, "catalog_hits": [], "search_decision": decision,
                           "last_search": last_search | {"requests": 0}}
        if agent_run.outcome in search_agent.FAILURES or decision["outcome"] == "clarify_refused":
            rule = safe_fallback(ordered, criteria, candidates)
            if rule is None:  # no safe deterministic choice: no request
                decision |= {"outcome": "finished", "reason": "no_safe_fallback", "fallback": False}
                return base | {"search_failed": False, "catalog_hits": [], "search_decision": decision,
                               "last_search": last_search | {"requests": 0}}
            decision |= {"fallback": True, "fallback_rule": rule}
    else:
        decision["code"] = fast or "no_search_model"
        if objective.mode == SearchMode.THEMATIC_SEARCH and not candidates:
            return base | {"search_failed": False, "catalog_hits": [],
                           "search_decision": decision | {"outcome": "finished", "reason": "no_plausible_candidates"},
                           "last_search": last_search | {"requests": 0}}
    if not job.searched and plan_index is None:
        try:
            job.run_option(job.first_option())
        except ToolRefused:
            pass
        decision["outcome"] = decision.get("outcome") or "searched"
        if decision["by"] == "model":
            decision["outcome"] = "searched"
    for i, index in enumerate(left):  # a text search the agent gave title words: kept with them (another key)
        plans[index] = job.plans[i]
    executed = [left[i] for i in job.done if i < len(left)]
    extra = [p for p in job.plans[len(ordered):]]  # a number lookup the model added
    plans_all = plans + extra
    executed += [len(plans) + i for i in range(len(extra)) if (len(ordered) + i) in job.done]
    if job.error is not None:  # a failed request is not done: it may be repeated later
        return {"search_plans": [p.to_dict() for p in plans_all], "plans_done": done, "search_decision": decision,
                "search_failed": True, "search_error": unavailable_reply(job.error), "catalog_hits": [],
                "last_search": last_search | {"error": getattr(job.error, "reason", "unavailable")}}
    done = done + executed
    keys = [*searched_keys, *(_key(plans_all[i], planning) for i in executed)]
    base = {"search_plans": [p.to_dict() for p in plans_all], "plans_done": done,
            "searched_keys": [list(k) for k in keys], "search_decision": decision}
    rejected = still_rejected(state, criteria, {h.item.id: h.item for h in job.hits}.get)
    excluded = set(criteria.excluded_countries)
    kept = [h for h in job.hits if h.item.id not in rejected
            and countries.identify_issuer(h.item.country) not in excluded]
    deps.memory.put(chat_id, [h.item for h in kept])
    found_by: dict[str, int] = {}
    for hit in kept:
        found_by[hit.found_by] = found_by.get(hit.found_by, 0) + 1
    coverage = next((q.get("coverage") for q in trace if "hits" in q), "unknown")
    hits = [{"id": h.item.id, "found_by": h.found_by, "identification": h.identification,
             "customer_number": plans_all[executed[-1]].source == "customer" if executed else False} for h in kept]
    pages = dict(state.get("searched_pages") or {})
    for i in executed:  # ids only (our own references), to rank the same page again without a new request
        pages["|".join(_key(plans_all[i], planning))] = [{"id": h.item.id, "found_by": h.found_by} for h in job.hits]
    return base | {"catalog_hits": hits, "searched_pages": trim_pages(pages),
                   "search_error": None, "search_failed": False,
                   "last_search": last_search | {"requests": len([q for q in trace if "hits" in q]),
                                                 "plans": len(plans_all), "plan": done[-1] if done else None,
                                                 "found_by": found_by, "left_out": len(job.hits) - len(kept),
                                                 "page_coverage": coverage}}


# --- The review step: after an automatic search that was not clear, our model chooses the next step ----------------
def should_review(deps, state: dict, objective: SearchObjective) -> bool:
    """Once per message, after its automatic search only (not "One more search", not the follow-up), when the
    identification is not clear: app/agent/review_agent.py."""
    code = (state.get("search_decision") or {}).get("code")
    return (deps.search_model is not None and not state.get("follow_up_done")
            and code not in ("customer_asked_one_more_search", "review_search_again")
            and objective.mode != SearchMode.THEMATIC_SEARCH and not state.get("overview")
            and state.get("search_outcome") in review_agent.REVIEWED_OUTCOMES)


def _review_results(state: dict) -> list[dict]:
    """The listed results for the review model: list number, our own name and numbers, our labels (D27)."""
    if state.get("search_outcome") in ("empty", "unconfirmed"):
        return []  # nothing presented: the list on screen (if any) is an earlier one
    out = []
    for r in (ResultRef(**r) for r in state.get("results") or []):
        known = r.identification
        out.append({k: v for k, v in {
            "number": r.number, "our_name": known.title if known else "a catalog item no hypothesis named",
            "pick": known.pick if known else None, "km": known.km if known else None,
            "our_suggestion_only": r.ai_only, "confidence": r.confidence, "verification": r.verification,
            "checked": r.checked, "does_not_fit": r.conflicts,
            "same_hypothesis_as_others": r.shared_hypothesis > 1}.items() if v not in (None, [], "")})
    return out


def review(deps, state: dict, user_id: str, chat_id: str, enabled: frozenset[str],
           objective: SearchObjective) -> dict:
    """The review step's decision as a state update. search: the plan to run (`follow_up_search`); ask: the
    question (results held when there are any); show (or any failure): nothing changes."""
    criteria = SearchCriteria(**state.get("criteria", {}))
    plans = [lookup.Plan(**p) for p in state.get("search_plans") or []]
    done = set(state.get("plans_done") or [])
    left = [i for i in range(len(plans)) if i not in done]
    candidates = [Identification(**i) for i in state.get("identifications", [])]
    options_job = SearchJob(deps.catalog, deps.comparator, state["item_kind"], candidates, criteria,
                            [plans[i] for i in left], [], objective=objective.summary(),
                            observed_countries={*criteria.countries, *criteria.related_countries})
    options = options_job.options() if "search_catalog" in enabled else []
    ours = {"denomination": "value", "period": "years", "colors": "colours", "catalog_number": "catalogue_number",
            "country": "country"}  # the dialogue's field names -> the review's
    asked = {ours[f] for a in objective.history for f in a.fields if f in ours}
    asked |= set(state.get("review_asked") or [])
    job = review_agent.ReviewJob(
        kind=state["item_kind"], outcome=state.get("search_outcome", ""), objective=objective.summary(),
        customer_said=review_agent.customer_said(criteria), sides_known=review_agent.sides_known(criteria),
        results=_review_results(state), options=options, asked_fields=asked,
        photos="analyze_photo" in enabled, goals=state.get("wants") or {},
        evidence=lookup.evidence_words([Identification(**i) for i in state.get("identifications") or []], criteria))
    context = ToolContext(user_id=user_id, chat_id=chat_id, phase=state.get("phase") or "describe", enabled=enabled,
                          revision=state.get("result_revision", 0), services={})
    run = review_agent.run(deps.search_model, deps.registry, context, job)
    decision = dict(job.decision or {"action": "show"})
    if decision["action"] == "search":
        decision["plan"] = left[decision["option"]]
    update = {"follow_up_done": True, "review": run.to_dict() | {"decision": {k: v for k, v in decision.items()
                                                                              if k != "question"}},
              "review_next": decision["action"] if decision["action"] in ("search", "ask") else None}
    if decision["action"] == "ask":
        dialogue_field = {v: k for k, v in ours.items()}.get(decision["field"], "other")  # the analyzer's names
        update |= {"agent_question": {"field": dialogue_field, "question": decision["question"]},
                   "review_asked": sorted({*asked, decision["field"]} - {None})}
        if state.get("catalog_hits") and state.get("search_outcome") not in ("empty",):
            # ranked again with the answer, against the same hypotheses (new details clear them): no new request
            update |= {"held_hits": list(state["catalog_hits"]),
                       "held_identifications": list(state.get("identifications") or [])}
        if decision["field"] == "other_side" and job.photos and state.get("method") == "photo":
            update["phase"] = "await_photos"  # the upload step for the other side (or "Describe instead")
    return update


def follow_up_search(deps, state: dict, user_id: str, chat_id: str, enabled: frozenset[str],
                     objective: SearchObjective) -> dict:
    """The review step's search: the turn gets ONE more catalog search for it (at most two automatic requests per
    message). What the first search found stays in the ranking with the new records."""
    turn = budget.current()
    if turn is not None:
        turn.grant("catalog_search", 1, "review_search_again")
    chosen = (state.get("review") or {}).get("decision") or {}
    result = run_search(deps, state, user_id, chat_id, enabled, more=True, objective=objective,
                        plan_index=chosen.get("plan"), plan_words=chosen.get("words") or "")
    first = [h for h in state.get("catalog_hits") or [] if deps.memory.get(chat_id, h["id"]) is not None]
    new = result.get("catalog_hits") or []
    seen = {h["id"] for h in new}
    merged = new + [h for h in first if h["id"] not in seen]
    if result.get("search_failed"):  # the follow-up failed: the first search's records are still shown
        result = {k: v for k, v in result.items() if k not in ("search_failed", "search_error")}
    return result | {"catalog_hits": merged, "search_failed": False, "follow_up_done": True, "review_next": None}


KEPT_PAGES = 6  # pages with records kept by id for re-ranking; empty pages are kept too (they cost nothing)


def page_update(state: dict, key: tuple, items: list[ItemDetails], found_by: str) -> dict:
    """The state update after a successful request: its key (never paid again in this chat) and its page by id.
    An empty page is a result too: it is remembered, so an equivalent request is never sent again."""
    searched = [tuple(k) for k in state.get("searched_keys") or []]
    pages = dict(state.get("searched_pages") or {})
    pages.pop("|".join(key), None)
    pages["|".join(key)] = [{"id": i.id, "found_by": found_by} for i in items]
    return {"searched_keys": [list(k) for k in dict.fromkeys([*searched, tuple(key)])],
            "searched_pages": trim_pages(pages)}


def trim_pages(pages: dict) -> dict:
    full = [k for k, v in pages.items() if v][-KEPT_PAGES:]
    return {k: v for k, v in pages.items() if not v or k in full}


def cached_page(deps, state: dict, chat_id: str, key: tuple) -> list[ItemDetails] | None:
    """The page of an equivalent request made earlier in this chat: [] when it was empty, the records while short-term
    memory has all of them, None when it was never made or has expired (then it may be requested again)."""
    hits = (state.get("searched_pages") or {}).get("|".join(key))
    if hits is None:
        return None
    items = [deps.memory.get(chat_id, h["id"]) for h in hits]
    return None if any(i is None for i in items) else items


def _reuse(deps, state: dict, chat_id: str, criteria: SearchCriteria, keys: list[tuple]) -> list[dict]:
    """The hits of an equivalent earlier request, while short-term memory still has them (no new request)."""
    pages = state.get("searched_pages") or {}
    rejected = still_rejected(state, criteria, lambda item_id: deps.memory.get(chat_id, item_id))
    excluded = set(criteria.excluded_countries)
    out, seen = [], set()
    for key in keys:
        for hit in pages.get("|".join(key), []):
            item = deps.memory.get(chat_id, hit["id"])
            if item is None or hit["id"] in seen or hit["id"] in rejected \
                    or countries.identify_issuer(item.country) in excluded:
                continue
            seen.add(hit["id"])
            out.append({"id": hit["id"], "found_by": hit["found_by"], "identification": None,
                        "customer_number": False})
    return out


def _key(plan: lookup.Plan, criteria: SearchCriteria) -> tuple:
    """What makes two requests equivalent. A text search sends the customer's words, so they are part of its key."""
    key = tuple(str(v) for v in plan.key())
    if plan.method == lookup.BY_DESCRIPTION:
        words = criteria.model_dump(exclude={"observations"}, mode="json")
        key += (hashlib.sha256(json.dumps(words, sort_keys=True).encode()).hexdigest()[:16],)
    return key


def rank_and_present(deps, state: dict, chat_id: str, objective: SearchObjective) -> dict:
    """Local ranking by independent evidence (no model call), then the presentation policy. The evidence stays with
    the record in short-term memory; the state gets coarse statuses only."""
    candidates = [Identification(**i) for i in state.get("identifications", [])]
    criteria = SearchCriteria(**state.get("criteria", {}))
    entries, links, found = [], {}, {}
    keep_all = False
    for position, hit in enumerate(state.get("catalog_hits", [])):
        item = deps.memory.get(chat_id, hit["id"])
        if item is None:
            continue
        keep_all = keep_all or bool(hit.get("customer_number"))
        index = hit["identification"]
        pool = [candidates[index]] if index is not None and index < len(candidates) else candidates
        [comparison] = deps.comparator.compare(pool, [item]) if pool else [None]
        linked = None
        if comparison is not None and comparison.identification is not None:
            linked = index if index is not None else comparison.identification
        links[item.id], found[item.id] = linked, hit["found_by"]
        prior = linked if linked is not None else len(candidates) + position
        entries.append((item, linked, prior))
    own_query = {h["id"] for h in state.get("catalog_hits", []) if h.get("found_by") == lookup.BY_DESCRIPTION}
    found_links = dict(links)

    def rank(entries):
        chosen = dict(found_links)  # select() records each presented item's hypothesis here
        ranked, outcome = evaluation.evaluate(entries, criteria, candidates, state["item_kind"],
                                              objective.required_themes(), objective.excluded_themes(),
                                              objective.soft_fields(), objective.preferred_themes())
        return ranked, outcome, presentation.select(ranked, chosen, objective.mode, keep_all, SEARCH_LIMIT,
                                                    own_query), chosen

    ranked, outcome, selection, links = rank(entries)
    best = ranked[0].item_id if ranked and ranked[0].item_id in {r.item_id for r in selection.presented} else None
    full = preload(deps, chat_id, entries, best, outcome)
    if full is not None:  # rank again with the full record: what is presented reflects it, never the summary
        entries = [(full if item.id == full.id else item, linked, prior) for item, linked, prior in entries]
        ranked, outcome, selection, links = rank(entries)
    items = {item.id: item for item, _, _ in entries}
    revision = state.get("result_revision", 0) + 1
    again = reconsidered(state, criteria, items.get)
    refs = []
    for number, r in enumerate(selection.presented, 1):
        item = items[r.item_id]
        deps.memory.put(chat_id, [item.model_copy(update={"match": evaluation.match_info(r)})])
        numista_id = item.catalog_ids.numista or item.id
        linked = links.get(item.id)
        theme_status = r.theme_status
        if theme_status == "hypothesis" and linked is not None and linked < len(candidates) \
                and candidates[linked].source == "reference":
            theme_status = "reference"
        checked, conflicts = evaluation.claim_check(r)
        refs.append(ResultRef(
            id=item.id, number=number, kind=item.kind, numista_id=numista_id, url=numista_url(numista_id, item.kind),
            identification=candidates[linked] if linked is not None and linked < len(candidates) else None,
            found_by=found[item.id], confidence=r.confidence, verification=r.verification, theme_status=theme_status,
            shared_hypothesis=selection.shared.get(linked, 0) if linked is not None else 0, revision=revision,
            reconsidered=again.get(item.id, []), checked=checked, conflicts=conflicts))
    considered = [{"id": r.item_id, "found_by": found.get(r.item_id, "")} for r in selection.considered]
    # Our hypotheses no presented record covers are results in their own right: in a discovery search they fill the
    # list up to its size; when identifying one item they are shown only when the catalog confirmed nothing.
    thematic = objective.mode == SearchMode.THEMATIC_SEARCH
    room = max(0, presentation.THEMATIC_MAX - len(refs)) if thematic else (0 if refs else MAX_RESULTS_SHOWN)
    # Covered: a hypothesis a presented record is linked to, or the very same claim (country, value, unit, years,
    # numbers and title). A shared title alone never hides a different item.
    used = {schemas_ai_id(ref.identification) for ref in refs if ref.identification}
    covered = {i for i in (links.get(r.item_id) for r in selection.presented) if i is not None}
    covered |= {i for i, c in enumerate(candidates) if schemas_ai_id(c) in used}
    suggestions = ai_suggestions(candidates, covered, criteria, objective, state, room, revision)
    if suggestions:
        order = {ref.id: links.get(ref.id) for ref in refs} | {ref.id: index for index, ref in suggestions}
        refs = refs + [ref for _, ref in suggestions]
        if thematic:  # the model's order of relevance; catalog records no hypothesis named come after
            refs.sort(key=lambda ref: order[ref.id] if order.get(ref.id) is not None else float("inf"))
        for number, ref in enumerate(refs, 1):
            ref.number = number
    if not refs:  # nothing to present: the list on screen (if any) stays the current one, with its numbers
        return {"search_outcome": "unconfirmed" if ranked else "empty", "considered": considered,
                "presentation": selection.to_dict()}
    if all(ref.ai_only for ref in refs):
        outcome = "ai_only"  # nothing in the catalog confirmed: our suggestions, clearly unverified
    if outcome == "strong" and len({schemas_ai_id(r.identification) if r.identification else r.id
                                    for r in refs}) < len(refs):
        outcome = "ambiguous"  # several records for one hypothesis: not one clear answer
    return {"results": [r.model_dump() for r in refs], "results_saved": False,
            "overview": False, "search_outcome": outcome, "result_revision": revision,
            "considered": considered, "presentation": selection.to_dict() | {"ai_suggestions": len(suggestions)}}


# --- The ranking step: our model orders the shown results with tools ------------------------------------------------
def rank_with_agent(deps, state: dict, user_id: str, chat_id: str, enabled: frozenset[str]) -> dict:
    """app/agent/ranking_agent.py. The model only orders the shown catalog results (nobody is dropped; AI suggestions
    stay after them) and gives checked reasons; pictures its searches found go on the cards. Without a tool-calling
    model, for a currency overview or with fewer than two catalog results: nothing (the local order stays)."""
    if deps.search_model is None or state.get("overview"):
        return {}
    refs = [ResultRef(**r) for r in state.get("results", [])]
    shown = refs[:MAX_RESULTS_SHOWN]
    items = {}
    for ref in shown:
        item = deps.memory.get(chat_id, ref.catalog_key) if not ref.ai_only else None
        if item is not None:
            items[ref.number] = item
    if len(items) < 2:
        return {"ranking": {"skipped": "fewer than two catalog results"}}
    from app.agent import picture_check
    from app.agent.schemas import Picture

    photos = deps.customer_photos(chat_id) if deps.customer_photos is not None else []
    # Whether the photo tool is offered, and why not (a reason code for the developer log; no photo data).
    comparison = ("no_customer_photo" if not photos else "off" if deps.picture_similarity is None
                  else "unavailable" if not picture_check.available() else "available")
    tools = getattr(deps, "tools", {}) or {}
    pictures_on = "find_pictures" in enabled and "find_pictures" in tools
    job = ranking_agent.RankJob(
        kind=state["item_kind"], chat_id=chat_id, refs=[r for r in shown if r.number in items], items=items,
        criteria=SearchCriteria(**state.get("criteria", {})),
        candidates=[Identification(**i) for i in state.get("identifications", [])],
        objective=dialogue.objective_of(state),
        photos=(lambda: picture_check.photo_designs(photos)) if comparison == "available" else None,
        photo_kept=bool(photos), picture_score=deps.picture_similarity,
        find_pictures=(lambda queries, prefixes: [Picture(**p) for p in tools["find_pictures"].invoke(
            {"queries": queries, "prefixes": prefixes})])
        if pictures_on else None,
        pictures_check=deps.pictures_check, photo_check=deps.photo_check,
        photo_identification=bool(photos) and len(state.get("identifications") or []) <= 1
        and dialogue.objective_of(state).mode != SearchMode.THEMATIC_SEARCH,
        identifying=dialogue.objective_of(state).mode != SearchMode.THEMATIC_SEARCH)
    context = ToolContext(user_id=user_id, chat_id=chat_id, phase=state.get("phase") or "describe", enabled=enabled,
                          revision=state.get("result_revision", 0))
    run = ranking_agent.run(deps.search_model, deps.registry, context, job)
    # Refused for the whole run (for example photo_unreadable): the log says why, not "available".
    comparison = next((s["reason"] for s in run.steps if s["tool"] == "compare_with_photo"
                       and s["outcome"] == "refused" and s.get("by") == "program"), comparison)
    by_number = {ref.number: ref for ref in shown}
    for number, found in job.found_pictures.items():
        by_number[number].pictures = found
    report = run.to_dict() | {"tool_calls": context.calls,
                              "photo_checks": {n: _photo_check_log(s) for n, s in job.photo_scores.items()},
                              "pictures_found": {n: len(p) for n, p in job.found_pictures.items()},
                              "photo_comparison": comparison, "photos_kept": len(photos)}
    if job.order is not None:
        for number, reasons in job.reasons.items():
            by_number[number].ai_reasons = reasons
        ordered = [by_number[n] for n in job.order] + [r for r in shown if r.number not in items]
        refs = ordered + refs[len(shown):]
        report |= {"order": list(job.order), "reasons": {n: r for n, r in job.reasons.items() if r}}
    refs, moved = _by_photo_design(refs, shown, job)
    out = {}
    if moved:
        report["photo_other_design"] = len(moved)
        out["considered"] = [{"id": r.catalog_key, "found_by": r.found_by} for r in moved] \
            + list(state.get("considered") or [])
    if job.order is not None or moved:
        for number, ref in enumerate(refs, 1):
            ref.number = number
    return out | {"results": [r.model_dump() for r in refs], "ranking": report}


def _by_photo_design(refs: list, shown: list, job) -> tuple[list, list]:
    """Identifying ONE item by photo: our local picture comparison is evidence, not only an order. Beside a result
    of the photo's design, results of another design (a reliable verdict: a large enough catalog picture, few
    matched points) are not presented as possible matches: they go to "Show the others" and are not saved in Found.
    Inconclusive or uncompared results stay. Without a same-design result, results of another design make room for
    the results not compared yet (beyond the shown ones), which might be the customer's (the right item can be
    the 9th hit when the 8 shown are all another design). Thematic and discovery lists: unchanged."""
    from app.agent import picture_check

    if not (job.identifying and job.photo_scores):
        return refs, []
    old = {id(r): n for n, r in ((r.number, r) for r in shown)}
    verdict = {id(r): ranking_agent._verdict(job.photo_scores[old[id(r)]]) for r in refs
               if old.get(id(r)) in job.photo_scores}
    other = [r for r in refs if verdict.get(id(r)) == picture_check.DIFFERENT]
    if not other:
        return refs, []
    rest = [r for r in refs if r not in other]
    if any(v == picture_check.SAME for v in verdict.values()):
        titles = [r.identification.title for r in rest if r.identification]
        for r in rest:
            if r.identification:
                count = titles.count(r.identification.title)
                r.shared_hypothesis = count if count > 1 else 0
        return rest, other
    if len(refs) > len(shown):  # nothing of the photo's design: the unchecked ones first
        return rest + other, []
    return refs, []


def _photo_check_log(result: dict) -> dict:
    """One photo comparison for the developer log: numbers and the verdict only (no picture, no catalog content)."""
    keys = ("verdict", "points", "references", "photo_keypoints", "why")
    return {k: result[k] for k in keys if result.get(k) is not None}


# --- AI suggestions: our hypotheses as results ----------------------------------------------------------------------
AI_FOUND_BY = "AI suggestion"


def allowed_issuers(criteria: SearchCriteria) -> set[str]:
    """The issuers an item may have under the customer's place: the ones they named, and the predecessors of a
    current country they named (a "Russian" note may be Soviet). Never the successor or a sibling of a historical
    issuer they named: an East German note is not a modern German one."""
    allowed = set(criteria.countries)
    for code in criteria.countries:
        entry = countries.country(code)
        if entry is not None and entry.status == "current":
            allowed |= set(entry.related)
    return allowed


def candidate_conflicts(candidate: Identification, criteria: SearchCriteria, objective: SearchObjective,
                        kind: str = "banknote") -> list[str]:
    """What an AI suggestion claims against the customer's own facts: issuer (a ruled-out one, another one, a
    successor of a historical one, outside the regions), face value and unit, currency, period, catalogue number
    and ruled-out designs. A field the customer is unsure of, only prefers or does not mind is never a
    contradiction, and missing evidence (no value, no years) is none either. Coarse names; empty: nothing
    contradicts it."""
    relaxed = set(objective.soft_fields()) | {f for f, s in objective.statuses.items() if s in SETTLED}
    out = []
    found = countries.find_places(candidate.country, candidate.year_from, candidate.year_to)
    own = set(found.countries)
    if own and own & set(criteria.excluded_countries):
        out.append("a country you ruled out")
    elif own and "country" not in relaxed:
        if criteria.countries and not own & allowed_issuers(criteria):
            out.append("country")
        elif criteria.regions and not criteria.countries and not any(
                countries.in_regions(c, criteria.regions) for c in own):
            out.append("region")
    claimed_unit = candidate.unit or unit_of(candidate.denomination) or candidate.currency
    if "denomination" not in relaxed and criteria.denomination:
        ours, theirs = face_value(criteria.denomination), face_value(candidate.denomination)
        unit = same_unit(unit_of(criteria.denomination), claimed_unit, candidate.unit_aliases)
        if ours is not None and theirs is not None and ours != theirs:
            out.append("face value")
        elif unit is False:
            out.append("currency")
    if "currency" not in relaxed and criteria.currency and "currency" not in out \
            and same_unit(criteria.currency, claimed_unit, candidate.unit_aliases) is False:
        out.append("currency")
    if "period" not in relaxed and not lookup.fits_period(candidate, criteria):
        out.append("years")
    wanted = catalog_number(criteria.catalog_number)
    claimed = catalog_number(candidate.pick if kind == "banknote" else candidate.km)
    if wanted and claimed and wanted != claimed:
        out.append("catalogue number")
    depicts = evaluation.hypothesis_from(candidate, kind).depicts
    if any(shows(t, depicts) for t in evaluation.theme_alternatives(objective.excluded_themes())):
        out.append("a design you ruled out")
    return out


def ai_suggestions(candidates: list[Identification], covered: set[int], criteria: SearchCriteria,
                   objective: SearchObjective, state: dict, room: int, revision: int) -> list[tuple[int, ResultRef]]:
    """(hypothesis index, reference) for up to `room` hypotheses no presented catalog record covers: not rejected,
    not contradicted by the customer's facts, each once (stable id), in the model's order. In a discovery search a
    suggestion must claim the theme asked for. Nothing here is verified: no N#, no link, status "unverified"."""
    if room <= 0:
        return []
    rejected = still_rejected(state, criteria)
    themes = evaluation.theme_alternatives(objective.required_themes())
    seen: set[str] = set()
    out = []
    for index, candidate in enumerate(candidates):
        identity = schemas_ai_id(candidate)  # the whole claim: equal titles of different items stay apart
        if index in covered or identity in rejected or identity in seen:
            continue
        if candidate_conflicts(candidate, criteria, objective, state["item_kind"]):
            continue  # contradicted by what the customer said: not offered
        depicts = evaluation.hypothesis_from(candidate, "banknote").depicts
        claims_theme = all(shows(t, depicts) for t in themes)
        if themes and objective.mode == SearchMode.THEMATIC_SEARCH and not claims_theme:
            continue  # not relevant to what was asked for
        seen.add(identity)
        theme_status = ("reference" if candidate.source == "reference" else "hypothesis") if themes and claims_theme \
            else ("unverified" if themes else "")
        out.append((index, ResultRef(
            id=identity, number=0, kind=state["item_kind"], source="ai", identification=candidate,
            found_by="our sourced notes" if candidate.source == "reference" else AI_FOUND_BY,
            confidence="weak", verification="unverified", theme_status=theme_status, revision=revision)))
        if len(out) >= room:
            break
    return out


_DISAGREES = {Code.VALUE_CONFLICT: "the face value", Code.YEARS_CONFLICT: "the years",
              Code.COUNTRY_CONFLICT: "the country", Code.COUNTRY_EXCLUDED: "a country you ruled out",
              Code.THEME_EXCLUDED: "a design you ruled out", Code.SIDE_MISMATCH: "the side you named",
              Code.HYPOTHESIS_VALUE_CONFLICT: "the face value our AI expected",
              Code.NUMBER_CONFLICT: "the catalogue number our AI expected"}


def recheck(item: ItemDetails, ref: ResultRef, state: dict) -> tuple[ItemDetails, str]:
    """"More details": the record is evaluated again with the same ranking (the customer's criteria and themes, the
    hypothesis the item was linked to). Only the transient match in short-term memory changes: the published list,
    its numbers and its revision stay; no search, no model call. Returns the item and, when the check changed
    something meaningful, a note in our own words (no catalog text)."""
    objective = dialogue.objective_of(state)
    hypotheses = [ref.identification] if ref.identification else []
    criteria = SearchCriteria(**state.get("criteria", {}))
    [ranked], _ = evaluation.evaluate([(item, 0 if hypotheses else None, 0)], criteria, hypotheses, item.kind,
                                      objective.required_themes(), objective.excluded_themes(),
                                      objective.soft_fields())
    item = item.model_copy(update={"match": evaluation.match_info(ranked)})
    themes = " and ".join(objective.required_themes())
    disagrees = [_DISAGREES[c] for c in ranked.evidence if c in _DISAGREES]
    if disagrees:
        note = "The full catalog record does not fit " + ", ".join(dict.fromkeys(disagrees)) + "."
    elif item.record != "full":
        note = f"Only the catalog summary is available: {themes or 'the design'} is not checked." if themes else ""
    elif ranked.theme_status == "verified" and ref.theme_status != "verified":
        note = f"The full catalog description shows {themes}: checked."
    elif ranked.theme_status == "not_found":
        note = (f"The full catalog description does not mention {themes}. That does not rule it out (descriptions "
                "are often short), but it is not confirmed.")
    elif Code.NUMBER_VERIFIED in ranked.evidence:
        note = "Its catalogue number matches our AI's hypothesis."
    else:
        note = ""
    return item, note


def preload(deps, chat_id: str, entries: list, item_id: str | None, outcome: str) -> ItemDetails | None:
    """The one confident match (item_id: the best of a "strong" ranking, about to be shown), known only from a
    summary: its full record (one details request, within the turn budget), kept in the chat's short-term memory.
    The caller ranks again with it before anything is shown. Any failure: None, and the summary stays."""
    if outcome != "strong" or item_id is None or deps.catalog is None:
        return None
    summary = next((item for item, _, _ in entries if item.id == item_id), None)
    if summary is None or summary.record == "full" or deps.memory.is_absent(chat_id, item_id):
        return None
    try:
        full = deps.catalog.get(item_id)
    except (CatalogError, budget.BudgetExhausted, budget.NoActiveBudget):
        return None
    if full is None:  # a successful answer without a record: not asked again in this chat
        deps.memory.mark_absent(chat_id, item_id)
        return None
    if full.id != item_id:
        return None
    full = full.model_copy(update={"record": "full"})
    deps.memory.put(chat_id, [full])
    return full


def unchecked_hypotheses(state: dict) -> list[Identification]:
    """Our hypotheses the executed lookup did not cover (for an honest coverage note)."""
    candidates = [Identification(**i) for i in state.get("identifications", [])]
    plans = state.get("search_plans") or []
    done = state.get("plans_done") or []
    covered = {m for i in done if i < len(plans) for m in plans[i].get("members", [])}
    linked = {r["identification"] for r in state.get("catalog_hits", []) if r.get("identification") is not None}
    listed = {r["id"] for r in state.get("results", []) if r.get("source") == "ai"}  # already a card
    return [c for i, c in enumerate(candidates) if i not in covered and i not in linked
            and schemas_ai_id(c) not in listed]


# --- The customer's explicit check of one AI suggestion -------------------------------------------------------------
def verify_candidate(deps, state: dict, chat_id: str, number: int, enabled: frozenset[str]) -> dict:
    """ONE targeted lookup for the AI suggestion listed as `number`: its catalogue number if our model gave one,
    else its country's page for its years (never a text search: it cannot check this suggestion). An equivalent
    request made earlier in the chat is not paid again while its page is in short-term memory. The suggestion keeps
    its id and number: it gets the catalog record it agrees with (N#, link, confirmed and contradicted attributes)
    or "not found in the catalog". Every other result stays as it was. Returns a state update with `verify`: the
    reply text and the outcome code (developer log)."""
    refs = [ResultRef(**r) for r in state.get("results", [])]
    ref = next((r for r in refs if r.number == number), None)
    if ref is None or ref.identification is None or not ref.ai_only:
        return {"verify": {"code": "not_an_ai_suggestion", "text": replies.VERIFY_NOT_AI}}
    if "search_catalog" not in enabled:
        return {"verify": {"code": "catalog_off", "text": replies.LOCAL_ONLY}}
    candidate, kind = ref.identification, state["item_kind"]
    criteria = SearchCriteria(**state.get("criteria", {}))
    trace: list[dict] = []

    def resolve(text, year_from, year_to):
        found = deps.tools["find_country"].invoke({"text": text, "year_from": year_from, "year_to": year_to})
        return found["countries"]

    plans = [p for p in lookup.plan_searches(kind, [candidate], criteria, resolve, trace)
             if p.method != lookup.BY_DESCRIPTION and p.source == "hypothesis"]
    plans.sort(key=lambda p: p.method != lookup.BY_NUMBER)  # the suggestion's own number is the most precise
    if not plans:
        ref.catalog_check = "not_found"
        return _verified(refs, state, ref, None, {"code": "nothing_to_look_up", "requests": 0},
                         replies.VERIFY_NOTHING.format(number=number))
    plan = plans[0]
    key = _key(plan, criteria)
    page = cached_page(deps, state, chat_id, key)  # [] (an empty page) is reused like any other
    if page is None and plan.value:  # the search's page of this country and years, not narrowed to one face value
        page = cached_page(deps, state, chat_id, _key(dataclasses.replace(plan, value=None), criteria))
    reused = page is not None
    items = page or []
    log = {"plan": plan.to_dict(), "reused": reused, "queries": trace}
    update: dict = {}
    if not reused:
        try:
            hits = lookup.execute(plan, deps.catalog, deps.comparator, kind, [candidate], criteria, trace)
        except (CatalogError, budget.BudgetExhausted, budget.NoActiveBudget) as error:
            return {"verify": {"code": "catalog_unavailable", "text": unavailable_reply(error)
                               if isinstance(error, CatalogError) else replies.CATALOG_BUDGET},
                    "last_verify": log | {"error": type(error).__name__}}
        items = [h.item for h in hits]
        deps.memory.put(chat_id, items)
        update = page_update(state, key, items, plan.method)
    log["requests"] = 0 if reused else len([q for q in trace if "hits" in q])
    agreeing = [item for item in items if deps.comparator.compare([candidate], [item])[0].identification is not None]
    if not agreeing:
        ref.catalog_check = "not_found"
        return update | _verified(refs, state, ref, None, log | {"code": "not_found"},
                                  replies.VERIFY_NOT_FOUND.format(number=number))
    objective = dialogue.objective_of(state)
    ranked, _ = evaluation.evaluate([(item, 0, i) for i, item in enumerate(agreeing)], criteria, [candidate], kind,
                                    objective.required_themes(), objective.excluded_themes(),
                                    objective.soft_fields(), objective.preferred_themes())
    best = ranked[0]
    item = next(i for i in agreeing if i.id == best.item_id)
    listed = next((r for r in refs if r.catalog_key == item.id), None)
    if listed is not None:  # the record is already in the list: no second card for it
        return update | _verified(refs, state, ref, None, log | {"code": "already_listed"},
                                  replies.VERIFY_ALREADY_LISTED.format(number=number, other=listed.number))
    deps.memory.put(chat_id, [item.model_copy(update={"match": evaluation.match_info(best)})])
    numista_id = item.catalog_ids.numista or item.id
    checked, conflicts = evaluation.claim_check(best)
    ref = ref.model_copy(update={
        "catalog_item": item.id, "numista_id": numista_id, "url": numista_url(numista_id, item.kind),
        "catalog_check": "matched", "verification": best.verification, "confidence": best.confidence,
        "theme_status": best.theme_status if ref.theme_status else "", "checked": checked, "conflicts": conflicts})
    text = replies.VERIFY_MATCHED.format(number=number, numista_id=numista_id)
    if checked:
        text += f" The catalog record confirms: {', '.join(checked)}."
    if conflicts:
        text += f" It does **not** fit: {', '.join(conflicts)}, so it may not be your item."
    elif not checked:
        text += " It agrees with the suggestion's name, but nothing more could be confirmed from the summary."
    model_text = text.replace(f"**Numista · {numista_id}**", "a catalog record")  # no N# for the model (D27)
    return update | _verified(refs, state, ref, item, log | {"code": "matched"}, text, model_text)


def _verified(refs: list[ResultRef], state: dict, checked: ResultRef, item: ItemDetails | None, log: dict,
              text: str, model_text: str | None = None) -> dict:
    """The list again, the checked suggestion replaced in place (same id, same number), a new revision."""
    revision = state.get("result_revision", 0) + 1
    updated = [(checked if r.id == checked.id else r).model_copy(update={"revision": revision}) for r in refs]
    return {"results": [r.model_dump() for r in updated], "result_revision": revision, "results_saved": True,
            "verify": {"code": log.get("code"), "text": text, "model_text": model_text or text}, "last_verify": log}
