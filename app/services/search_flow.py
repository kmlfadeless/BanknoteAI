"""One search turn, outside the graph builder: plan, decide (model or documented deterministic rule), look up at
most once, remember what was asked and found. The graph nodes call these functions and route on their results; what
becomes of the records (ranking, the list) is in search_results.py.

Decision sources are explicit in `search_decision` (developer log):
- by "model": the tool-calling search step chose (searched / clarify / finished);
- by "deterministic": a documented fast path (no search model; a catalogue number the customer gave; one plan for
  the country the customer named) or the fallback after a model FAILURE (no decision, invalid call, provider error,
  budget) -- and only when the plan follows the customer's own stated constraints (`safe_fallback`).
A model's decision to ask or to stop is never overridden by a search.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from collections import Counter
from collections.abc import Callable
from typing import Any

from app.agent import countries, lookup, replies
from app.agent.catalog import CatalogError, base_number, catalog_number, issuer_codes, record_url
from app.agent.periods import search_years
from app.agent.schemas import Identification, ItemDetails, ItemKind, ResultRef, SearchCriteria
from app.agent.state import MAX_CLARIFICATION_ROUNDS, MAX_RESULTS_SHOWN, ReadState
from app.domain.denomination import names_meet, same_unit, stated_value, unit_of
from app.domain.objective import SETTLED, SearchMode, SearchObjective
from app.domain.ranking import shows
from app.knowledge import themes as theme_data
from app.services import budget, dialogue, evaluation
from app.agent import review_agent, search_agent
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
    known = [i for i in ids if i]
    if known and len(known) == len(ids) and THEME_NOTES in enabled:
        excluded = [i for i in (theme_data.expand(t).theme_id for t in objective.excluded_themes()) if i]
        notes += theme_data.motifs(known, criteria.countries, criteria.year_from, criteria.year_to, 3,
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
    wanted = [i for i in ids if i]
    if not wanted or len(wanted) != len(ids) or THEME_NOTES not in enabled:
        return []
    out = []
    excluded = [i for i in (theme_data.expand(t).theme_id for t in objective.excluded_themes()) if i]
    for note in theme_data.motifs(wanted, criteria.countries, criteria.year_from, criteria.year_to, 4,
                                  excluded_places=criteria.excluded_countries, excluded_themes=excluded):
        country = countries.name_of(note["places"][0]) if note["places"] else ""
        year_from, year_to = note["years"]
        if any(stated_value(k.denomination) == stated_value(note["denomination"])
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
        named_codes = criteria.countries and first.codes and set(first.codes) <= {
            *criteria.countries, *criteria.related_countries}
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


def may_ask(state: ReadState, objective: SearchObjective, field_name: str) -> bool:
    """A question is allowed while rounds are left and this field was not asked before in this mode."""
    return state.get("clarification_rounds", 0) < MAX_CLARIFICATION_ROUNDS \
        and not objective.was_asked(field_name, objective.mode)


def issuer_question(deps, state: ReadState, criteria: SearchCriteria, objective: SearchObjective,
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

    found = {name: values for name, value in dialogue.values_of(criteria).items() if (values := atoms(value))}
    years = [str(y) for y in search_years(criteria.year_from, criteria.year_to, criteria.era) if y]
    return found | ({YEARS: years} if years else {})


# Kept with a rejection of a whole currency overview ("none of these"): the design words known then. Its summaries
# showed no design, so the customer could not have rejected a design they had not seen yet.
OVERVIEW_DESIGN = "design"
YEARS = "years"  # kept next to "period": the years it stands for ("until 1996", "Modern")


def design_terms(criteria: SearchCriteria) -> list[str]:
    """What the customer said is shown or printed on the item (our own data, for the rejection basis)."""
    return sorted({" ".join(t.casefold().split()) for s in criteria.sides for t in (*s.features, *s.inscriptions)
                   if t.strip()})


def _shows_any(item: ItemDetails, terms: list[str]) -> bool:
    """Does the record itself (title, sides) show one of these terms? Read here, in memory only."""
    words = theme_data.stems(f"{item.title} {item.obverse or ''} {item.reverse or ''}")
    return any(shows(t, words) for t in evaluation.theme_alternatives(terms))


def _replaced(name: str, was: list[str], now: list[str]) -> bool:
    """Is the new value another one, and not the same one said more (or less) precisely? "100" -> "100 mark",
    "the 1920s" -> "1923" and "Europe" -> "Germany" describe the same item; "100" -> "50" does not."""
    if set(was) <= set(now) or set(now) <= set(was):
        return False
    if name == "period":
        ours, theirs = _span(was), _span(now)
        return ours is not None and theirs is not None and not (ours[0] <= theirs[0] and theirs[1] <= ours[1]) \
            and not (theirs[0] <= ours[0] and ours[1] <= theirs[1])
    if name == "denomination":
        amounts, unit, other = [stated_value(v[0]) for v in (was, now)], unit_of(was[0]), unit_of(now[0])
        if None not in amounts:
            same = same_unit(unit, other)
            return amounts[0] != amounts[1] or same is False or bool(
                unit and other and same is None and not names_meet([unit], [other]))
    if name == "country":
        return not (all(countries.in_regions(c, was) for c in now) or all(countries.in_regions(c, now) for c in was))
    if name == "catalog_number":
        return base_number(catalog_number(was[0]) or "") != base_number(catalog_number(now[0]) or "")
    words, others = (set(" ".join(v).split()) for v in (was, now))
    return not (words <= others or others <= words)


def _span(period: list[str]) -> tuple[int, int] | None:
    """The years of a period as `rejection_basis` keeps it: years, else an era ("current", "old"); None: unknown."""
    years = [int(v) for v in period if v.isdecimal()]
    if not years:
        years = [y for era in period for y in search_years(None, None, era) if y]
    return (min(years), max(years)) if years else None


def reconsidered(state: ReadState, criteria: SearchCriteria, item_of=None) -> dict[str, list[str]]:
    """Rejected items that may be shown again: a fact the rejection was made under has since been corrected, i.e.
    replaced by another value (meaningful new evidence). Item id -> the corrected fields. More details alone never
    undo a rejection ("not this one" stays true), and neither does a relaxed or withdrawn value. One exception: an
    item of a whole overview the customer rejected before naming any design comes back when its own record shows a
    design clue named since ("Mine has Mount Fuji"). item_of: item id -> the record in memory, or None."""
    now = rejection_basis(criteria)
    design = design_terms(criteria)
    basis = state.get("rejected_under") or {}
    years = [str(y) for y in search_years(criteria.year_from, criteria.year_to, criteria.era) if y]
    out = {}
    for item_id in state.get("rejected_item_ids") or []:
        made_under = basis.get(item_id) or {}
        changed = [f for f, values in made_under.items()
                   if f not in (OVERVIEW_DESIGN, YEARS) and f in now
                   and _replaced(f, made_under.get(YEARS, values) if f == "period" else values,
                                 years if f == "period" else now[f])]
        new = [t for t in design if t not in made_under.get(OVERVIEW_DESIGN, [])]
        if OVERVIEW_DESIGN in made_under and new and item_of is not None:
            item = item_of(item_id)
            if item is not None and _shows_any(item, new):
                changed.append(OVERVIEW_DESIGN)
        if changed:
            out[item_id] = changed
    return out


def still_rejected(state: ReadState, criteria: SearchCriteria, item_of=None) -> set[str]:
    """The rejected items left out of this search (all of them, except those `reconsidered`)."""
    return set(state.get("rejected_item_ids") or []) - set(reconsidered(state, criteria, item_of))


# --- One search turn --------------------------------------------------------------------------------------------------
def _nothing_to_search(deps, state: ReadState, criteria: SearchCriteria, objective: SearchObjective,
                       enabled: frozenset[str], more: bool) -> dict | None:
    """The answer when no search can start: the catalog is switched off, or the issuer has to be asked first."""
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
    return None


def planning_criteria(deps, criteria: SearchCriteria, candidates: list[Identification],
                      objective: SearchObjective) -> tuple[SearchCriteria, str]:
    """(what the plans are made from, where its place came from): the customer's facts; without a place, the countries
    our hypotheses expect."""
    if "period" in objective.soft_fields():  # an uncertain period never rules a hypothesis or its country out
        criteria = criteria.model_copy(update={"year_from": None, "year_to": None, "era": None})
    if not criteria.has_place():
        named = " ; ".join(c.country for c in candidates)
        places = deps.tools["find_country"].invoke({"text": named, "year_from": criteria.year_from,
                                                    "year_to": criteria.year_to}) if named else None
        if places and places["countries"]:
            return criteria.with_place(places["countries"][:3], [], [], None), "hypotheses"
    return criteria, "customer"


def new_plans(deps, kind: ItemKind, candidates: list[Identification], planning: SearchCriteria, objective: SearchObjective,
              trace: list[dict]) -> list[lookup.Plan]:
    """The possible requests of a new message, best first (app/agent/lookup.py)."""
    def resolve(text, year_from, year_to):
        return deps.tools["find_country"].invoke({"text": text, "year_from": year_from,
                                                  "year_to": year_to})["countries"]

    plans = lookup.plan_searches(kind, candidates, planning, resolve, trace)
    if objective.mode == SearchMode.THEMATIC_SEARCH:
        return [p for p in plans if p.method != lookup.BY_DESCRIPTION]  # a title search cannot see a design
    return plans


def _earlier_plans(state: ReadState, plan_index: int | None, plan_words: str) -> tuple[list[lookup.Plan], list[int]]:
    """(the plans of the last search, those done), the chosen text search with the review step's title words."""
    plans = [lookup.Plan(**p) for p in state.get("search_plans", [])]
    done = list(state.get("plans_done") or [])
    if plan_words and plan_index is not None and plan_index < len(plans) and plan_index not in done \
            and plans[plan_index].method == lookup.BY_DESCRIPTION:
        plans[plan_index] = dataclasses.replace(plans[plan_index], words=plan_words)
    return plans, done


def _no_example(state: ReadState, criteria: SearchCriteria, objective: SearchObjective, last_search: dict) -> dict:
    """A thematic search without a hypothesis: nothing we could check a page against, so a request would list
    unrelated items. Narrowing the place is the useful question, while it is open."""
    update = {"search_plans": [], "plans_done": [], "search_failed": False, "catalog_hits": [],
              "last_search": last_search | {"requests": 0}}
    if dialogue.scope_open(objective, criteria) and may_ask(state, objective, "country"):
        question = replies.question_for("country", objective.mode, state["item_kind"])
        return update | {"agent_question": {"field": "country", "question": question},
                         "search_decision": {"by": "deterministic", "outcome": "clarify", "code": "thematic_scope"}}
    return update | {"search_decision": {"by": "deterministic", "outcome": "finished", "code": "thematic_ready",
                                         "reason": "no_plausible_candidates"}}


def _reused_search(hits: list[dict], decision: dict, last_search: dict) -> dict:
    """The records of an earlier request instead of a new one."""
    return {"search_failed": False, "catalog_hits": hits, "search_error": None,
            "search_decision": decision | {"outcome": "searched", "code": "reused_equivalent_search"},
            "last_search": last_search | {"requests": 0, "reused_hits": len(hits)}}


def _no_plan_left(reuse: Callable[[list[lookup.Plan]], list[dict]], repeated: list[lookup.Plan],
                  last_search: dict) -> dict:
    """Every plan was run. repeated: this message's plans that were paid for earlier in the chat; their pages are
    ranked again while short-term memory has them (`_reuse`, no request)."""
    if reused := reuse(repeated):
        return _reused_search(reused, {"by": "deterministic"}, last_search)
    code = "equivalent_search_done" if repeated else "no_plan_left"
    return {"search_failed": False, "catalog_hits": [],
            "search_decision": {"by": "deterministic", "outcome": "finished", "code": code},
            "last_search": last_search | {"requests": 0, "no_plan_left": True, "skipped_equivalent": len(repeated)}}


def _agent_decision(deps, state: ReadState, criteria: SearchCriteria, objective: SearchObjective, job: SearchJob,
                    context: ToolContext, last_search: dict) -> tuple[dict, bool]:
    """The search agent's choice: (the decision, whether to go on). Its question or its stop is final; only after a
    failure, or a question it may not ask, does a safe deterministic search replace it (`safe_fallback`)."""
    run = search_agent.run(deps.search_model, deps.registry, context, job)
    last_search["agent"] = run.to_dict() | {"tool_calls": context.calls}
    decision: dict[str, Any] = {"by": "model", "outcome": run.outcome, "code": run.outcome}
    if run.outcome == "clarify":
        if may_ask(state, objective, (job.decision or {}).get("field") or "other"):
            return decision, False
        decision |= {"outcome": "clarify_refused", "code": "question_already_asked_or_no_rounds_left"}
        job.decision = None  # a repeated question is not a decision: treated like a failure below
    if run.outcome in ("finished", "catalog_off"):
        return decision | {"reason": (job.decision or {}).get("reason", "catalog_off")}, False
    if run.outcome in search_agent.FAILURES or decision["outcome"] == "clarify_refused":
        rule = safe_fallback(job.plans, criteria, job.candidates)
        if rule is None:  # no safe deterministic choice: no request
            return decision | {"outcome": "finished", "reason": "no_safe_fallback", "fallback": False}, False
        decision |= {"fallback": True, "fallback_rule": rule}
    return decision, True


def _remember_page(deps, state: ReadState, chat_id: str, executed: list[lookup.Plan], planning: SearchCriteria,
                   hits: list[lookup.Hit], kept: list[lookup.Hit]) -> dict:
    """The request that ran (at most one) and its page, so that it is never paid again. The whole page goes to
    short-term memory, also what is left out of the results (not in `kept`): with a record missing it would look
    expired. A left-out record already there stays as it is: it may be on a card, with its details and scores."""
    items = [h.item for h in hits]
    shown = {h.item.id for h in kept}
    deps.memory.put(chat_id, [i for i in items if i.id in shown or deps.memory.get(chat_id, i.id) is None])
    return page_update(deps, state, chat_id, lookup.request_key(executed[-1], planning), items, executed[-1].method) \
        if executed else {}


def _kept_hits(state: ReadState, criteria: SearchCriteria, hits: list[lookup.Hit]) -> list[lookup.Hit]:
    """Without the records the customer rejected and those of a country they ruled out."""
    rejected = still_rejected(state, criteria, {h.item.id: h.item for h in hits}.get)
    excluded = set(criteria.excluded_countries)
    return [h for h in hits if h.item.id not in rejected
            and not issuer_codes(h.item) & excluded]


def run_search(deps, state: ReadState, user_id: str, chat_id: str, enabled: frozenset[str], more: bool,
               objective: SearchObjective, plan_index: int | None = None, plan_words: str = "") -> dict:
    """One search turn as a state update: plan, choose, at most one request, remember it. more: the next plan of the
    last search. plan_index: the plan the review step chose (`follow_up_search`): run as the turn's automatic
    follow-up; plan_words: its title words for a text search (checked by the review step against our evidence)."""
    criteria = SearchCriteria(**state.get("criteria", {}))
    if not_yet := _nothing_to_search(deps, state, criteria, objective, enabled, more):
        return not_yet

    # Plan.
    candidates = [Identification(**i) for i in state.get("identifications", [])]
    planning, place_from = planning_criteria(deps, criteria, candidates, objective)
    trace: list[dict] = []
    last_search = {"mode": str(objective.mode), "candidates": len(candidates),
                   "candidate_sources": sorted({c.source for c in candidates}),
                   "place_from": place_from if planning.has_place() else "none", "countries": planning.countries,
                   "related_countries": planning.related_countries, "regions": planning.regions,
                   "place_text": planning.place_text, "era": planning.era, "queries": trace}
    if more:
        plans, done = _earlier_plans(state, plan_index, plan_words)
    else:
        plans, done = new_plans(deps, state["item_kind"], candidates, planning, objective, trace), []
        if objective.mode == SearchMode.THEMATIC_SEARCH and not candidates:
            return _no_example(state, criteria, objective, last_search)
    if "search_by_catalog_number" not in enabled:  # switched off: no number plans either
        plans = [p for p in plans if p.method != lookup.BY_NUMBER]
    # Never pay twice for the same request while its page is in short-term memory: an equivalent plan is skipped. When
    # the page has expired, asking for it again is a new request, with the usual quota and budget.
    known = {key for k in state.get("searched_keys") or []
             if cached_page(deps, state, chat_id, key := tuple(k)) is not None}
    repeated = [i for i, p in enumerate(plans) if i not in done and lookup.request_key(p, planning) in known]
    done = list(dict.fromkeys([*done, *repeated]))
    left = [i for i in range(len(plans)) if i not in done]
    planned = {"search_plans": [p.to_dict() for p in plans], "plans_done": done}
    reuse = functools.partial(_reuse, deps, state, chat_id, criteria, planning)
    if not left:
        return planned | _no_plan_left(reuse, [plans[i] for i in repeated], last_search | {"plans": len(plans)})
    if plan_index in repeated and (hits := reuse([plans[plan_index]])):  # the review step chose an earlier request
        return planned | _reused_search(hits, {"by": "model"}, last_search | {"plans": len(plans)})

    # Choose: the review step, the customer, a rule, or the search agent.
    job = SearchJob(deps.catalog, deps.comparator, state["item_kind"], candidates, planning, [plans[i] for i in left],
                    trace, SEARCH_LIMIT, objective=objective.summary(), already_searched=known,
                    earlier_hits=lambda plan: reuse([plan]),
                    observed_countries={*criteria.countries, *criteria.related_countries},
                    automatic=not more or plan_index is not None)
    fast = None if more else _fast_path(job.plans, criteria, objective)
    go_on = True
    if plan_index is not None:  # refused when it became an equivalent of a done one
        go_on = plan_index in left
        decision = {"by": "model", "outcome": "searched", "code": "review_search_again"} | (
            {} if go_on else {"outcome": "finished", "code": "review_plan_not_left"})
    elif more:
        decision = {"by": "deterministic", "outcome": "", "code": "customer_asked_one_more_search"}
    elif deps.search_model is not None and fast is None:
        context = ToolContext(user_id=user_id, chat_id=chat_id, phase=state.get("phase") or "describe",
                              enabled=enabled, revision=state.get("result_revision", 0),
                              services={"knowledge": deps.knowledge})
        decision, go_on = _agent_decision(deps, state, criteria, objective, job, context, last_search)
    else:
        decision = {"by": "deterministic", "outcome": "", "code": fast or "no_search_model"}
    if not go_on:
        question = {"agent_question": job.decision} if decision["outcome"] == "clarify" else {}
        return planned | question | {"search_failed": False, "catalog_hits": [], "search_decision": decision,
                                     "last_search": last_search | {"requests": 0}}

    if job.reused:  # the agent asked for something already looked up in this chat
        return planned | _reused_search(job.reused, decision, last_search | {"plans": len(plans)})

    # Look up, unless the agent did.
    if not job.searched:
        with contextlib.suppress(ToolRefused):
            job.run_option(job.first_option() if plan_index is None else left.index(plan_index))
        decision["outcome"] = "searched"
    for i, index in enumerate(left):  # a text search the agent gave title words: kept with them (another key)
        plans[index] = job.plans[i]
    if job.error is not None:  # a failed request is not done: it may be repeated later
        return {"search_plans": [p.to_dict() for p in plans], "plans_done": done, "search_decision": decision,
                "search_failed": True, "search_error": unavailable_reply(job.error), "catalog_hits": [],
                "last_search": last_search | {"error": getattr(job.error, "reason", "unavailable")}}

    # Remember, also a number lookup the agent added to the plans (`SearchJob.run_number`).
    added = job.plans[len(left):]
    left += range(len(plans), len(plans) + len(added))
    plans += added
    executed = [left[i] for i in job.done]
    kept = _kept_hits(state, criteria, job.hits)
    by_customer = any(lookup.from_customer(plans[i], criteria) for i in executed)
    done = done + executed
    requests = [q for q in trace if "hits" in q]
    return {"search_plans": [p.to_dict() for p in plans], "plans_done": done,
            **_remember_page(deps, state, chat_id, [plans[i] for i in executed], planning, job.hits, kept),
            "search_decision": decision, "search_error": None, "search_failed": False,
            "catalog_hits": [{"id": h.item.id, "found_by": h.found_by, "identification": h.identification,
                              "customer_number": by_customer} for h in kept],
            "last_search": last_search | {"requests": len(requests), "plans": len(plans),
                                          "plan": done[-1] if done else None,
                                          "found_by": dict(Counter(h.found_by for h in kept)),
                                          "left_out": len(job.hits) - len(kept),
                                          "page_coverage": next((q.get("coverage") for q in requests), "unknown")}}


# --- The review step: after an automatic search that was not clear, our model chooses the next step ----------------
def should_review(deps, state: ReadState, objective: SearchObjective) -> bool:
    """Once per message, after its automatic search only (not "One more search", not the follow-up), when the
    identification is not clear: app/agent/review_agent.py."""
    code = (state.get("search_decision") or {}).get("code")
    return (deps.search_model is not None and not state.get("follow_up_done")
            and code not in ("customer_asked_one_more_search", "review_search_again")
            and objective.mode != SearchMode.THEMATIC_SEARCH and not state.get("overview")
            and state.get("search_outcome") in review_agent.REVIEWED_OUTCOMES)


REVIEWED_NEAR_MISSES = 3


def _review_results(state: ReadState) -> list[dict]:
    """The listed results for the review model: list number, our own name and numbers, our labels (D27). After them the
    near misses that are not listed (they contradict what the customer said): only what does not fit."""
    near = [{"near_miss_not_listed": True, "does_not_fit": c["conflicts"]}
            for c in state.get("considered") or [] if c.get("conflicts")][:REVIEWED_NEAR_MISSES]
    if state.get("search_outcome") == "empty":
        return []
    if state.get("search_outcome") == "unconfirmed":
        return near  # nothing presented: the list on screen (if any) is an earlier one
    out = []
    for r in (ResultRef(**r) for r in state.get("results") or []):
        known = r.identification
        out.append({k: v for k, v in {
            "number": r.number, "our_name": known.title if known else "a catalog item no hypothesis named",
            "pick": known.pick if known else None, "km": known.km if known else None,
            "our_suggestion_only": r.ai_only, "confidence": r.confidence, "verification": r.verification,
            "checked": r.checked, "does_not_fit": r.conflicts,
            "same_hypothesis_as_others": r.shared_hypothesis > 1}.items() if v not in (None, [], "")})
    return out + near


def review(deps, state: ReadState, user_id: str, chat_id: str, enabled: frozenset[str],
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
            update["phase"] = "await_photos"  # asked for a photo of the other side (words do too)
    return update


def follow_up_search(deps, state: ReadState, user_id: str, chat_id: str, enabled: frozenset[str],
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
    merged = merged_hits(new, first)
    if result.get("search_failed"):  # the follow-up failed: the first search's records are still shown
        result = {k: v for k, v in result.items() if k not in ("search_failed", "search_error")}
    return result | {"catalog_hits": merged, "search_failed": False, "follow_up_done": True, "review_next": None}


def merged_hits(new: list[dict], earlier: list[dict]) -> list[dict]:
    """The hits of two searches for one message, each record once (`earlier` were found first)."""
    seen = {h["id"] for h in new}
    asked_for = {h["id"] for h in earlier if h.get("customer_number")}  # found again: still the customer's number
    return [h | {"customer_number": True} if h["id"] in asked_for else h for h in new] \
        + [h for h in earlier if h["id"] not in seen]


def not_rejected(deps, state: ReadState, chat_id: str, hits: list[dict]) -> list[dict]:
    """Hits kept from an earlier message, without what the customer rejected or ruled out since."""
    criteria = SearchCriteria(**state.get("criteria", {}))
    rejected = still_rejected(state, criteria, lambda item_id: deps.memory.get(chat_id, item_id))
    excluded = set(criteria.excluded_countries)

    def ruled_out(hit):
        item = deps.memory.get(chat_id, hit["id"])
        return item is not None and bool(issuer_codes(item) & excluded)
    return [h for h in hits if h["id"] not in rejected and not ruled_out(h)]


KEPT_PAGES = 6  # pages with records kept by id for re-ranking; empty pages are kept too (they cost nothing)


def _page_name(key: tuple) -> str:
    return "page:" + "|".join(key)


def page_update(deps, state: ReadState, chat_id: str, key: tuple, items: list[ItemDetails], found_by: str) -> dict:
    """The state update after a successful request: its key and its page by id. An empty page is a result too: short-term
    memory remembers it like the records of another, so an equivalent request is not sent again until it expires."""
    if not items:
        deps.memory.mark_absent(chat_id, _page_name(key))
    searched = [tuple(k) for k in state.get("searched_keys") or []]
    pages = dict(state.get("searched_pages") or {})
    pages.pop("|".join(key), None)
    pages["|".join(key)] = [{"id": i.id, "found_by": found_by} for i in items]
    return {"searched_keys": [list(k) for k in dict.fromkeys([*searched, tuple(key)])],
            "searched_pages": trim_pages(pages)}


def trim_pages(pages: dict) -> dict:
    full = [k for k, v in pages.items() if v][-KEPT_PAGES:]
    return {k: v for k, v in pages.items() if not v or k in full}


def cached_page(deps, state: ReadState, chat_id: str, key: tuple) -> list[ItemDetails] | None:
    """The page of an equivalent request made earlier in this chat, while short-term memory has all of it ([]: it was
    empty); None when it was never made or has expired (then it may be requested again)."""
    hits = (state.get("searched_pages") or {}).get("|".join(key))
    if hits is None or (not hits and not deps.memory.is_absent(chat_id, _page_name(key))):
        return None
    items = [deps.memory.get(chat_id, h["id"]) for h in hits]
    return None if any(i is None for i in items) else items


def _reuse(deps, state: ReadState, chat_id: str, criteria: SearchCriteria, planning: SearchCriteria,
           plans: list[lookup.Plan]) -> list[dict]:
    """The hits of equivalent earlier requests, while short-term memory still has them (no new request). Whether a
    record answers the customer's own catalogue number depends on what they say now, not on who asked for it then."""
    pages = state.get("searched_pages") or {}
    rejected = still_rejected(state, criteria, lambda item_id: deps.memory.get(chat_id, item_id))
    excluded = set(criteria.excluded_countries)
    out: dict[str, dict] = {}
    for plan in plans:
        by_customer = lookup.from_customer(plan, criteria)
        for hit in pages.get("|".join(lookup.request_key(plan, planning)), []):
            item = deps.memory.get(chat_id, hit["id"])
            if item is None or hit["id"] in rejected or issuer_codes(item) & excluded:
                continue
            known = out.setdefault(hit["id"], {"id": hit["id"], "found_by": hit["found_by"], "identification": None,
                                               "customer_number": False})
            known["customer_number"] |= by_customer
    return list(out.values())


# --- The customer's explicit check of one AI suggestion -------------------------------------------------------------
def verify_candidate(deps, state: ReadState, chat_id: str, number: int, enabled: frozenset[str]) -> dict:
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
    key = lookup.request_key(plan, criteria)
    page = cached_page(deps, state, chat_id, key)  # [] (an empty page) is reused like any other
    if page is None and plan.value:  # the search's page of this country and years, not narrowed to one face value
        page = cached_page(deps, state, chat_id, lookup.request_key(dataclasses.replace(plan, value=None), criteria))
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
        update = page_update(deps, state, chat_id, key, items, plan.method)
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
    checked, conflicts = evaluation.claim_check(best)
    if best.conflicts:  # the nearest record is another item: it never becomes the suggestion's catalog match
        ref.catalog_check = "not_found"
        return update | _verified(refs, state, ref, None, log | {"code": "contradicted"},
                                  replies.VERIFY_CONTRADICTED.format(number=number, conflicts=", ".join(conflicts)))
    listed = next((r for r in refs if r.catalog_key == item.id), None)
    if listed is not None:  # the record is already in the list: no second card for it
        return update | _verified(refs, state, ref, None, log | {"code": "already_listed"},
                                  replies.VERIFY_ALREADY_LISTED.format(number=number, other=listed.number))
    deps.memory.put(chat_id, [item.model_copy(update={"match": evaluation.match_info(best)})])
    numista_id = item.catalog_ids.numista or item.id
    ref = ref.model_copy(update={
        "catalog_item": item.id, "numista_id": numista_id, "url": record_url(item),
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


def _verified(refs: list[ResultRef], state: ReadState, checked: ResultRef, item: ItemDetails | None, log: dict,
              text: str, model_text: str | None = None) -> dict:
    """The list again, the checked suggestion replaced in place (same id, same number), a new revision."""
    revision = state.get("result_revision", 0) + 1
    updated = [(checked if r.id == checked.id else r).model_copy(update={"revision": revision}) for r in refs]
    return {"results": [r.model_dump() for r in updated], "result_revision": revision, "results_saved": True,
            "verify": {"code": log.get("code"), "text": text, "model_text": model_text or text}, "last_verify": log}
