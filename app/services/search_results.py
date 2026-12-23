"""From the records a search found to the list the customer sees: rank them locally by evidence, choose what to present,
add our own suggestions, let our model order the list. The search itself is in search_flow.py. No catalog request here
except the one full record of a clear match (`preload`).

Catalog records are read in this process only: the state gets references (`ResultRef`) with coarse statuses, and our
model gets what app/agent/ranking_agent.py allows.
"""

from __future__ import annotations

from app.agent import countries, lookup, picture_check, ranking_agent
from app.agent.catalog import CatalogError, catalog_number, record_url
from app.agent.schemas import Identification, ItemDetails, ItemKind, Picture, ResultRef, SearchCriteria, ai_id
from app.agent.state import MAX_RESULTS_SHOWN, ReadState
from app.domain.denomination import same_unit, stated_value, unit_of, written_unit
from app.domain.objective import SETTLED, SearchMode, SearchObjective
from app.domain.ranking import Code, Ranked, shows
from app.services import budget, dialogue, evaluation, presentation
from app.services.search_flow import SEARCH_LIMIT, reconsidered, still_rejected
from app.tools.registry import ToolContext


def linked_records(deps, state: ReadState, chat_id: str,
                   candidates: list[Identification]) -> list[tuple[ItemDetails, int | None, int]]:
    """The hits still in short-term memory: (record, the hypothesis it is linked to, its place in the model's order).
    A hit found for one hypothesis is compared with that one only."""
    entries = []
    for position, hit in enumerate(state.get("catalog_hits", [])):
        item = deps.memory.get(chat_id, hit["id"])
        if item is None:
            continue
        index = hit["identification"]
        pool = [candidates[index]] if index is not None and index < len(candidates) else candidates
        [comparison] = deps.comparator.compare(pool, [item]) if pool else [None]
        linked = None
        if comparison is not None and comparison.identification is not None:
            linked = index if index is not None else comparison.identification
        entries.append((item, linked, linked if linked is not None else len(candidates) + position))
    return entries


def record_ref(ranked: Ranked, item: ItemDetails, hypothesis: Identification | None, **fields) -> ResultRef:
    """A ranked record as the state keeps it: references and coarse statuses. fields: its place in the list."""
    numista_id = item.catalog_ids.numista or item.id
    noted = ranked.theme_status == "hypothesis" and hypothesis is not None and hypothesis.source == "reference"
    checked, conflicts = evaluation.claim_check(ranked)
    return ResultRef(id=item.id, kind=item.kind, numista_id=numista_id, url=record_url(item),
                     identification=hypothesis, confidence=ranked.confidence, verification=ranked.verification,
                     theme_status="reference" if noted else ranked.theme_status, checked=checked, conflicts=conflicts,
                     **fields)


def with_suggestions(refs: list[ResultRef], links: dict[str, int | None], candidates: list[Identification],
                     criteria: SearchCriteria, objective: SearchObjective, state: ReadState,
                     revision: int) -> tuple[list[ResultRef], int]:
    """(the list with our uncovered hypotheses, how many were added). Hypotheses no presented record covers are
    results in their own right: in a discovery search they fill the list up to its size; when identifying one item
    they are shown only when the catalog confirmed nothing."""
    thematic = objective.mode == SearchMode.THEMATIC_SEARCH
    room = max(0, presentation.THEMATIC_MAX - len(refs)) if thematic else (0 if refs else MAX_RESULTS_SHOWN)
    # Covered: a hypothesis a presented record is linked to, or the very same claim (country, value, unit, years,
    # numbers and title). A shared title alone never hides a different item.
    used = {ai_id(ref.identification) for ref in refs if ref.identification}
    covered = {linked for ref in refs if (linked := links.get(ref.id)) is not None}
    covered |= {i for i, c in enumerate(candidates) if ai_id(c) in used}
    suggestions = ai_suggestions(candidates, covered, criteria, objective, state, room, revision)
    if suggestions:
        order = {ref.id: links.get(ref.id) for ref in refs} | {ref.id: index for index, ref in suggestions}
        refs = refs + [ref for _, ref in suggestions]
        if thematic:  # the model's order of relevance; catalog records no hypothesis named come after
            refs.sort(key=lambda ref: place if (place := order.get(ref.id)) is not None else float("inf"))
        _number(refs)
    return refs, len(suggestions)


def _number(refs: list[ResultRef]) -> None:
    for number, ref in enumerate(refs, 1):
        ref.number = number


def list_outcome(refs: list[ResultRef], outcome: str) -> str:
    """The ranking's outcome, corrected by what the list really shows."""
    if all(ref.ai_only for ref in refs):
        return "ai_only"  # nothing in the catalog confirmed: our suggestions, clearly unverified
    if outcome == "strong" and len({ai_id(r.identification) if r.identification else r.id for r in refs}) < len(refs):
        return "ambiguous"  # several records for one hypothesis: not one clear answer
    return outcome


def rank_and_present(deps, state: ReadState, chat_id: str, objective: SearchObjective) -> dict:
    """Local ranking by independent evidence (no model call), then the presentation policy. The evidence stays with
    the record in short-term memory; the state gets coarse statuses only. "results" is the new list, which the graph keeps
    as a draft until it is shown; empty: nothing to present."""
    candidates = [Identification(**i) for i in state.get("identifications", [])]
    criteria = SearchCriteria(**state.get("criteria", {}))
    hits = state.get("catalog_hits", [])
    entries = linked_records(deps, state, chat_id, candidates)
    found_links = {item.id: linked for item, linked, _ in entries}
    own_number = {h["id"] for h in hits if h.get("customer_number")}
    own_query = {h["id"] for h in hits if h.get("found_by") == lookup.BY_DESCRIPTION}

    def rank(entries):
        links = dict(found_links)  # select() records each presented item's hypothesis here
        ranked, outcome = evaluation.evaluate(entries, criteria, candidates, state["item_kind"],
                                              objective.required_themes(), objective.excluded_themes(),
                                              objective.soft_fields(), objective.preferred_themes())
        return ranked, outcome, presentation.select(ranked, links, objective.mode, own_number, SEARCH_LIMIT,
                                                    own_query), links

    ranked, outcome, selection, links = rank(entries)
    best = ranked[0].item_id if ranked and ranked[0].item_id in {r.item_id for r in selection.presented} else None
    full = preload(deps, chat_id, entries, best, outcome)
    if full is not None:  # rank again with the full record: what is presented reflects it, never the summary
        entries = [(full if item.id == full.id else item, linked, prior) for item, linked, prior in entries]
        ranked, outcome, selection, links = rank(entries)

    items = {item.id: item for item, _, _ in entries}
    found_by = {h["id"]: h["found_by"] for h in hits if h["id"] in items}
    revision = state.get("result_revision", 0) + 1
    again = reconsidered(state, criteria, items.get)
    refs = []
    for number, r in enumerate(selection.presented, 1):
        item, linked = items[r.item_id], links.get(r.item_id)
        deps.memory.put(chat_id, [item.model_copy(update={"match": evaluation.match_info(r)})])
        refs.append(record_ref(
            r, item, candidates[linked] if linked is not None and linked < len(candidates) else None, number=number,
            found_by=found_by[item.id], revision=revision, reconsidered=again.get(item.id, []),
            shared_hypothesis=selection.shared.get(linked, 0) if linked is not None else 0))
    refs, suggested = with_suggestions(refs, links, candidates, criteria, objective, state, revision)
    contradicted = {r.item_id: evaluation.claim_check(r)[1] for r in ranked if r.conflicts}
    considered = [{"id": r.item_id, "found_by": found_by.get(r.item_id, "")}
                  | ({"conflicts": contradicted[r.item_id]} if r.item_id in contradicted else {})
                  for r in selection.considered]
    if not refs:
        return {"search_outcome": "unconfirmed" if ranked else "empty", "considered": considered, "results": [],
                "overview": False, "presentation": selection.to_dict()}
    return {"results": [r.model_dump() for r in refs], "results_saved": False,
            "overview": False, "search_outcome": list_outcome(refs, outcome), "result_revision": revision,
            "considered": considered, "presentation": selection.to_dict() | {"ai_suggestions": suggested}}


# --- The ranking step: our model orders the shown results with tools ------------------------------------------------
def photo_comparison(deps, photos: list) -> str:
    """Whether the ranking agent gets the photo tool, and why not (a reason code for the developer log)."""
    if not photos:
        return "no_customer_photo"
    if deps.picture_similarity is None:
        return "off"
    return "available" if picture_check.available() else "unavailable"


def _rank_job(deps, state: ReadState, chat_id: str, enabled: frozenset[str], shown: list[ResultRef],
              items: dict[int, ItemDetails], photos: list, comparison: str) -> ranking_agent.RankJob:
    """What the agent's tools may work with."""
    tools = getattr(deps, "tools", {}) or {}
    objective = dialogue.objective_of(state)
    identifying = objective.mode != SearchMode.THEMATIC_SEARCH
    candidates = [Identification(**i) for i in state.get("identifications", [])]

    def find_pictures(queries, prefixes):
        return [Picture(**p) for p in tools["find_pictures"].invoke({"queries": queries, "prefixes": prefixes})]

    return ranking_agent.RankJob(
        kind=state["item_kind"], chat_id=chat_id, refs=[r for r in shown if r.number in items], items=items,
        criteria=SearchCriteria(**state.get("criteria", {})), candidates=candidates, objective=objective,
        photos=(lambda: picture_check.photo_designs(photos)) if comparison == "available" else None,
        photo_kept=bool(photos), picture_score=deps.picture_similarity,
        find_pictures=find_pictures if "find_pictures" in enabled and "find_pictures" in tools else None,
        pictures_check=deps.pictures_check, photo_check=deps.photo_check,
        photo_identification=bool(photos) and len(candidates) <= 1 and identifying, identifying=identifying)


def _rank_report(run, job: ranking_agent.RankJob, context: ToolContext, comparison: str, photos: list) -> dict:
    """For the developer log: codes and numbers only (no picture, no catalog content)."""
    # Refused for the whole run (for example photo_unreadable): the log says why, not "available".
    comparison = next((s["reason"] for s in run.steps if s["tool"] == "compare_with_photo"
                       and s["outcome"] == "refused" and s.get("by") == "program"), comparison)
    report = run.to_dict() | {"tool_calls": context.calls,
                              "photo_checks": {n: _photo_check_log(s) for n, s in job.photo_scores.items()},
                              "pictures_found": {n: len(p) for n, p in job.found_pictures.items()},
                              "photo_comparison": comparison, "photos_kept": len(photos)}
    if job.order is not None:
        report |= {"order": list(job.order), "reasons": {n: r for n, r in job.reasons.items() if r}}
    return report


def rank_with_agent(deps, state: ReadState, user_id: str, chat_id: str, enabled: frozenset[str]) -> dict:
    """app/agent/ranking_agent.py. The model only orders the shown catalog results (nobody is dropped; AI suggestions
    stay after them) and gives checked reasons; pictures its searches found go on the cards. Without a tool-calling
    model, for a currency overview or with fewer than two catalog results: nothing (the local order stays)."""
    if deps.search_model is None or state.get("overview"):
        return {}
    refs = [ResultRef(**r) for r in state.get("results", [])]
    shown = refs[:MAX_RESULTS_SHOWN]
    records = {ref.number: deps.memory.get(chat_id, ref.catalog_key) for ref in shown if not ref.ai_only}
    items = {number: item for number, item in records.items() if item is not None}
    if len(items) < 2:
        return {"ranking": {"skipped": "fewer than two catalog results"}}
    photos = deps.customer_photos(chat_id) if deps.customer_photos is not None and not state.get("photo_left_out") else []
    comparison = photo_comparison(deps, photos)
    job = _rank_job(deps, state, chat_id, enabled, shown, items, photos, comparison)
    context = ToolContext(user_id=user_id, chat_id=chat_id, phase=state.get("phase") or "describe", enabled=enabled,
                          revision=state.get("result_revision", 0))
    run = ranking_agent.run(deps.search_model, deps.registry, context, job)
    report = _rank_report(run, job, context, comparison, photos)

    by_number = {ref.number: ref for ref in shown}
    for number, found in job.found_pictures.items():
        by_number[number].pictures = found
    if job.order is not None:
        for number, reasons in job.reasons.items():
            by_number[number].ai_reasons = reasons
        refs = [by_number[n] for n in job.order] + [r for r in shown if r.number not in items] + refs[len(shown):]
    refs, moved = _by_photo_design(refs, shown, job)
    out = {}
    if moved:
        report["photo_other_design"] = len(moved)
        out["considered"] = [{"id": r.catalog_key, "found_by": r.found_by} for r in moved] \
            + list(state.get("considered") or [])
    if job.order is not None or moved:
        _number(refs)
    return out | {"results": [r.model_dump() for r in refs], "ranking": report}


def _by_photo_design(refs: list, shown: list, job) -> tuple[list, list]:
    """Identifying ONE item by photo: our local picture comparison is evidence, not only an order. Beside a result
    of the photo's design, results of another design (a reliable verdict: a large enough catalog picture, few
    matched points) are not presented as possible matches: they go to "Show the others" and are not saved in Found.
    Inconclusive or uncompared results stay. Without a same-design result, results of another design make room for
    the results not compared yet (beyond the shown ones), which might be the customer's (the right item can be
    the 9th hit when the 8 shown are all another design). Thematic and discovery lists: unchanged."""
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
                        kind: ItemKind = "banknote") -> list[str]:
    """What an AI suggestion claims against the customer's own facts: issuer (a ruled-out one, another one, a
    successor of a historical one, outside the regions), face value and unit, currency, period, catalogue number
    and ruled-out designs. A field the customer is unsure of, only prefers or does not mind is never a
    contradiction, and missing evidence (no value, no years) is none either. Coarse names; empty: nothing
    contradicts it."""
    relaxed = set(objective.soft_fields()) | {f for f, s in objective.statuses.items() if s in SETTLED}
    out = []
    found = countries.find_places(candidate.country, candidate.year_from, candidate.year_to)
    own = set(found.countries)
    souvenir = countries.ZERO_EURO in criteria.countries and lookup.is_zero_euro_claim(candidate)
    if souvenir:  # our model names the souvenir notes or the country the note is about: compared as that country
        own -= {countries.ZERO_EURO}
    named = set(criteria.countries) - ({countries.ZERO_EURO} if souvenir else set())
    if own and own & set(criteria.excluded_countries):
        out.append("a country you ruled out")
    elif own and "country" not in relaxed:
        if named and not own & allowed_issuers(criteria) and not countries.may_be_one_place(own, named):
            out.append("country")
        elif criteria.regions and not criteria.countries and not any(
                countries.in_regions(c, criteria.regions) for c in own):
            out.append("region")
    claimed_unit = candidate.unit or unit_of(candidate.denomination) or candidate.currency
    if "denomination" not in relaxed and criteria.denomination:
        ours, theirs = stated_value(criteria.denomination), stated_value(candidate.denomination)
        unit = same_unit(unit_of(criteria.denomination), claimed_unit, candidate.unit_aliases)
        if ours is not None and theirs is not None and ours != theirs:
            out.append("face value")
        elif unit is False and "currency" not in relaxed:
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


def known_in_other_currency(state: ReadState) -> str | None:
    """Every hypothesis of our model fits the customer's facts but the currency ("100 Mark" from Austria): the currency it
    knows instead. None when one fits, or something else differs too."""
    objective, criteria = dialogue.objective_of(state), SearchCriteria(**state.get("criteria", {}))
    candidates = [Identification(**i) for i in state.get("identifications") or []]
    if not candidates or any(candidate_conflicts(c, criteria, objective, state["item_kind"]) != ["currency"]
                             for c in candidates):
        return None
    return candidates[0].currency or written_unit(candidates[0].denomination)


def ai_suggestions(candidates: list[Identification], covered: set[int], criteria: SearchCriteria,
                   objective: SearchObjective, state: ReadState, room: int, revision: int) -> list[tuple[int, ResultRef]]:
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
        identity = ai_id(candidate)  # the whole claim: equal titles of different items stay apart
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


_DISAGREES = {Code.VALUE_CONFLICT: "the face value", Code.UNIT_CONFLICT: "the currency", Code.YEARS_CONFLICT: "the years",
              Code.COUNTRY_CONFLICT: "the country", Code.COUNTRY_EXCLUDED: "a country you ruled out",
              Code.THEME_EXCLUDED: "a design you ruled out", Code.SIDE_MISMATCH: "the side you named",
              Code.HYPOTHESIS_VALUE_CONFLICT: "the face value our AI expected",
              Code.NUMBER_CONFLICT: "the catalogue number our AI expected"}


def recheck(item: ItemDetails, ref: ResultRef, state: ReadState) -> tuple[ItemDetails, str]:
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


def unchecked_hypotheses(state: ReadState) -> list[Identification]:
    """Our hypotheses the executed lookup did not cover (for an honest coverage note)."""
    candidates = [Identification(**i) for i in state.get("identifications", [])]
    plans = state.get("search_plans") or []
    done = state.get("plans_done") or []
    covered = {m for i in done if i < len(plans) for m in plans[i].get("members", [])}
    linked = {r["identification"] for r in state.get("catalog_hits", []) if r.get("identification") is not None}
    listed = {r["id"] for r in state.get("results", []) if r.get("source") == "ai"}  # already a card
    return [c for i, c in enumerate(candidates) if i not in covered and i not in linked
            and ai_id(c) not in listed]
