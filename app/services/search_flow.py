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

import hashlib
import json

from app.agent import countries, lookup, prompts
from app.agent.catalog import CatalogError, numista_url
from app.agent.schemas import Identification, ItemDetails, ResultRef, SearchCriteria
from app.agent.state import MAX_CLARIFICATION_ROUNDS, MAX_RESULTS_SHOWN
from app.domain.objective import SETTLED, SearchMode, SearchObjective
from app.domain.ranking import Code
from app.knowledge import themes as theme_data
from app.services import budget, dialogue, evaluation, presentation
from app.tools import search_agent
from app.tools.registry import ToolContext, ToolRefused
from app.tools.search_agent import SearchJob

SEARCH_LIMIT = MAX_RESULTS_SHOWN * 3


def unavailable_reply(error: CatalogError) -> str:
    """Our own message for a catalog that cannot be used now (never the raw exception)."""
    reason = getattr(error, "reason", "")
    if reason.startswith("quota_") or reason == "rate_limited":
        return prompts.CATALOG_PAUSED
    if reason.startswith("budget_"):
        return prompts.CATALOG_BUDGET
    return prompts.SEARCH_FAILED


THEME_NOTES, ISSUER_NOTES = "search_theme_knowledge", "search_issuer_knowledge"  # the customer's switches


def ambiguous_issuer(deps, criteria: SearchCriteria, enabled: frozenset[str]) -> str | None:
    """Words that several issuers print ("Banco Nacional") and no country: ask before spending a request (a sourced
    note: only while the customer's issuer knowledge is on)."""
    if criteria.countries or criteria.regions or ISSUER_NOTES not in enabled:
        return None
    words = " ".join(v for v in (criteria.place_text, criteria.currency, *criteria.other) if v)
    if not words.strip():
        return None
    top = next(iter(deps.knowledge(words, criteria.year_from, criteria.year_to, 1)), None)
    if top and top.get("kind") == "disambiguation" and "exact" in top.get("matched_by", []):
        return prompts.AMBIGUOUS_ISSUER.format(title=top["title"], text=top["text"],
                                               source=top["sources"][0]["title"])
    return None


def knowledge_notes(deps, criteria: SearchCriteria, objective: SearchObjective, enabled: frozenset[str]) -> list[dict]:
    """Our sourced notes for the objective, shown to the customer: motifs of the required themes first, then issuer
    notes. Only notes that fit the customer's place and period and none of their exclusions (an India elephant
    search never answers with a Kenyan note). Each kind of note only while the customer's tool for it is on."""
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
        return f"{prompts.LOCAL_ONLY} {prompts.LOCAL_ONLY_NOTHING}"
    return "\n".join([prompts.LOCAL_ONLY, "", prompts.LOCAL_ONLY_NOTES, *notes_text(notes), "",
                      prompts.LOCAL_ONLY_NOTHING])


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


def reconsidered(state: dict, criteria: SearchCriteria) -> dict[str, list[str]]:
    """Rejected items that may be shown again: a fact the rejection was made under has since been corrected, i.e.
    replaced by another value (meaningful new evidence). Item id -> the corrected fields. More details alone never
    undo a rejection ("not this one" stays true), and neither does a relaxed or withdrawn value."""
    now = rejection_basis(criteria)
    basis = state.get("rejected_under") or {}
    out = {}
    for item_id in state.get("rejected_item_ids") or []:
        changed = [f for f, values in (basis.get(item_id) or {}).items()
                   if f in now and not set(values) <= set(now[f])]
        if changed:
            out[item_id] = changed
    return out


def still_rejected(state: dict, criteria: SearchCriteria) -> set[str]:
    """The rejected items left out of this search (all of them, except those `reconsidered`)."""
    return set(state.get("rejected_item_ids") or []) - set(reconsidered(state, criteria))


def run_search(deps, state: dict, user_id: str, chat_id: str, enabled: frozenset[str], more: bool,
               objective: SearchObjective) -> dict:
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
    else:
        def resolve(text, year_from, year_to):
            return deps.tools["find_country"].invoke({"text": text, "year_from": year_from,
                                                      "year_to": year_to})["countries"]

        plans = lookup.plan_searches(state["item_kind"], candidates, planning, resolve, trace)
        if objective.mode == SearchMode.THEMATIC_SEARCH:
            plans = [p for p in plans if p.method != lookup.BY_DESCRIPTION]  # a title search cannot see a design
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
                    SEARCH_LIMIT, objective=objective.summary(), already_searched=set(searched_keys))
    decision = {"by": "deterministic", "outcome": "", "code": ""}
    fast = None if more else _fast_path(ordered, criteria, objective)
    if more:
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
    if not job.searched:
        try:
            job.run_option(0)
        except ToolRefused:
            pass
        decision["outcome"] = decision.get("outcome") or "searched"
        if decision["by"] == "model":
            decision["outcome"] = "searched"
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
    rejected = still_rejected(state, criteria)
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
    return base | {"catalog_hits": hits, "searched_pages": dict(list(pages.items())[-6:]),
                   "search_error": None, "search_failed": False,
                   "last_search": last_search | {"requests": len([q for q in trace if "hits" in q]),
                                                 "plans": len(plans_all), "plan": done[-1] if done else None,
                                                 "found_by": found_by, "left_out": len(job.hits) - len(kept),
                                                 "page_coverage": coverage}}


def _reuse(deps, state: dict, chat_id: str, criteria: SearchCriteria, keys: list[tuple]) -> list[dict]:
    """The hits of an equivalent earlier request, while short-term memory still has them (no new request)."""
    pages = state.get("searched_pages") or {}
    rejected = still_rejected(state, criteria)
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
                                              objective.soft_fields())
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
    again = reconsidered(state, criteria)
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
        refs.append(ResultRef(
            id=item.id, number=number, kind=item.kind, numista_id=numista_id, url=numista_url(numista_id, item.kind),
            identification=candidates[linked] if linked is not None and linked < len(candidates) else None,
            found_by=found[item.id], confidence=r.confidence, verification=r.verification, theme_status=theme_status,
            shared_hypothesis=selection.shared.get(linked, 0) if linked is not None else 0, revision=revision,
            reconsidered=again.get(item.id, [])))
    considered = [{"id": r.item_id, "found_by": found.get(r.item_id, "")} for r in selection.considered]
    if not refs:  # nothing to present: the list on screen (if any) stays the current one, with its numbers
        return {"search_outcome": "unconfirmed" if ranked else "empty", "considered": considered,
                "presentation": selection.to_dict()}
    if outcome == "strong" and len({r.identification.title if r.identification else r.id for r in refs}) < len(refs):
        outcome = "ambiguous"  # several records for one hypothesis: not one clear answer
    return {"results": [r.model_dump() for r in refs], "results_saved": False,
            "overview": False, "search_outcome": outcome, "result_revision": revision,
            "considered": considered, "presentation": selection.to_dict()}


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
    if summary is None or summary.record == "full":
        return None
    try:
        full = deps.catalog.get(item_id)
    except (CatalogError, budget.BudgetExhausted, budget.NoActiveBudget):
        return None
    if full is None or full.id != item_id:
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
    return [c for i, c in enumerate(candidates) if i not in covered and i not in linked]
