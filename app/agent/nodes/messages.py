"""Reading what the customer sent, words or photos, and applying it to the search: one model call reads a message
(`analyze_input`); local code validates it and changes the criteria and the objective (`apply_message`)."""

from __future__ import annotations

import re

from langgraph.runtime import Runtime

from app.agent import countries, evidence, render, replies, vision
from app.agent.dependencies import Dependencies
from app.agent.llm import criteria_facts
from app.agent.periods import valid_years
from app.agent.render import say
from app.agent.schemas import CriteriaUpdate, Identification, InputAnalysis, SearchCriteria
from app.agent.state import ChatContext, SearchState
from app.agent.state_view import AFTER_RESULTS, analysis_of, criteria_of, last_customer_text, next_step, on_screen
from app.domain.denomination import stated_value
from app.domain.objective import SearchMode
from app.services import dialogue, selection
from app.services.dialogue import objective_of

# A turn's changes (dialogue.TurnResult) after which hypotheses made from the earlier facts are stale.
FACTS_CHANGED = ("added", "removed", "relaxed", "unknown", "withdrawn", "softened", "themes_added", "themes_removed",
                 "themes_excluded")


def reply_not_english(state: SearchState) -> dict:
    return say(replies.NOT_ENGLISH)


def analyze_input(deps: Dependencies, state: SearchState) -> dict:
    items = "; ".join(
        f"{n}: {r.identification.title if r.identification else 'a catalog item (no name of ours)'}"
        for n, r in on_screen(state).items()
    )
    # The analyzer sees what we know so far (our own data: the objective, the criteria, the fields we asked):
    # one structured call reads the message in that context; local code below validates and applies it.
    known = objective_of(state).summary() | {"details": criteria_facts(criteria_of(state))}
    history = [render.for_model(m) for m in state["messages"]]  # without N# and record links (D27)
    analysis = deps.brain.analyze(history, state["phase"], state.get("item_kind"), items,
                                  objective=known)
    if analysis is None:  # the model failed: the search, an open question and kept results stay as they are
        return {**say(replies.ANALYSIS_FAILED), "analysis": None}
    return {"analysis": analysis.model_dump(), "search_failed": False, "agent_question": None,
            "search_decision": None, "photo_offered": False}


def defect_notice(state: SearchState) -> dict:
    analysis = analysis_of(state).model_copy(update={"mentions_defect": False})
    return {**say(replies.DEFECT_NOTICE), "analysis": analysis.model_dump()}


def reply_off_topic(state: SearchState) -> dict:
    return say(replies.OFF_TOPIC.format(target=state["item_kind"]))


def suggest_new_chat(state: SearchState) -> dict:
    return say(replies.NEW_CHAT.format(kind=state["item_kind"]))


def finish(state: SearchState) -> dict:
    return say(replies.FINISH)


def _find_places(deps: Dependencies, text: str, criteria: SearchCriteria) -> dict:
    return deps.tools["find_country"].invoke(
        {"text": text, "year_from": criteria.year_from, "year_to": criteria.year_to})


def _fuzzy_place(text: str, criteria: SearchCriteria) -> dict | None:
    """A misspelt country name ("Ukrane"): one clear close match among single-word country names (local)."""
    code = countries.fuzzy_country(text)
    if code is None:
        return None
    return {"countries": [code], "regions": [],
            "related_countries": countries.related_for([code], criteria.year_from, criteria.year_to)}


def _place_codes(text: str) -> list[str]:
    return countries.find_places(text).countries


def _zero_euro_scope(criteria: SearchCriteria) -> bool:
    """Is the search about zero euro souvenir notes (their issuer, or a face value of 0 euro)?"""
    money = f"{criteria.currency or ''} {criteria.denomination or ''}".lower()
    return countries.ZERO_EURO in criteria.countries or (stated_value(criteria.denomination) == 0 and "euro" in money)


def with_period(before: SearchCriteria, criteria: SearchCriteria, update: CriteriaUpdate) -> SearchCriteria:
    """A new period replaces the earlier one. Impossible years are never searched: the earlier period stays."""
    if not (update.year_from or update.year_to or update.era):
        return criteria
    year_from, year_to = valid_years(update.year_from, update.year_to)
    if year_from or year_to or update.era:
        return criteria.with_period(year_from, year_to, update.era,
                                    bool(year_from and year_to and year_to - year_from > 1))
    return criteria.model_copy(update={"year_from": before.year_from, "year_to": before.year_to})


def named_places(deps: Dependencies, criteria: SearchCriteria, update: CriteriaUpdate, said: str | None) -> dict:
    """Where the item is from, by our country finder: the issuer as the analyzer read it, or as a safeguard a country
    in the customer's own words (said) that the reading left out. A misspelling is corrected when nothing is found, in a
    whole message only where a place is said ("from Ukrane"): any other word may just look like a country."""
    words = update.place
    if not words and said is not None and not (update.bought_in or update.not_place):
        words = said
    if words is None or words == "":
        return {"countries": [], "related_countries": [], "regions": []}
    places = _find_places(deps, words, criteria)
    if not (places["countries"] or places["regions"]):
        spelt = words if words == update.place or len(words.split()) == 1 \
            else " ".join(re.findall(r"\bfrom\s+(?:the\s+)?([^\W\d_]+)", words, re.IGNORECASE))
        places = _fuzzy_place(spelt, criteria) or places  # "Ukrane"
    return places


def with_places(before: SearchCriteria, criteria: SearchCriteria, places: dict, place: str | None) -> SearchCriteria:
    """The place of issue after this message. place: the issuer in the customer's words, if the message names one."""
    if places["countries"] or places["regions"]:
        codes, related, regions = places["countries"], places["related_countries"], places["regions"]
        words = place or (criteria.place_words if codes == criteria.countries else None)
        if not codes and criteria.countries and all(countries.in_regions(c, regions) for c in criteria.countries):
            # "used in Europe" after "German": a geographic restriction next to the issuer, not a new place.
            codes, related = criteria.countries, criteria.related_countries
            words = "; ".join(w for w in dict.fromkeys((criteria.place_words, place)) if w) or None
        if codes and countries.ZERO_EURO not in codes and _zero_euro_scope(before):
            # "Only Germany" about zero euro notes: the souvenir notes stay the issuer (the catalog lists them
            # all under it); the country narrows them (browse_currency keeps the notes that name it).
            codes, related = [countries.ZERO_EURO, *codes], []
        return criteria.with_place(codes, related, regions, None, words)
    if place:  # not a place we know (a fantasy name, a typo): kept as the customer said it
        return criteria.with_place([], [], [], place)
    if criteria.countries:  # no new place: the related countries may change with new years
        related = countries.related_for(criteria.countries, criteria.year_from, criteria.year_to)
        return criteria.model_copy(update={"related_countries": related})
    return criteria


def with_zero_euro_issuer(criteria: SearchCriteria) -> SearchCriteria:
    """A face value of 0 euro: the souvenir notes are the issuer, never the Eurozone ("euro banknote" names it); a
    country the customer named narrows them (browse_currency keeps the notes that name it)."""
    if not _zero_euro_scope(criteria) or (countries.ZERO_EURO in criteria.countries and "eu" not in criteria.countries):
        return criteria
    kept = [c for c in criteria.countries if c not in (countries.ZERO_EURO, "eu")]
    return criteria.model_copy(update={"countries": [countries.ZERO_EURO, *kept], "related_countries": [
        c for c in criteria.related_countries if c != "eu"]})


def merged_facts(deps: Dependencies, before: SearchCriteria, update: CriteriaUpdate, correction: bool,
                 said: str | None) -> SearchCriteria:
    """The criteria with this message's facts, validated by local code: countries come from our country finder, years
    are checked. The period comes before the places: which related countries fit depends on the years."""
    criteria = with_period(before, before.merged(update, correction=correction), update)
    excluded = _find_places(deps, update.not_place, criteria)["countries"] if update.not_place else []
    places = named_places(deps, criteria, update, said)
    places = {**places, "countries": [c for c in places["countries"] if c not in excluded],
              "related_countries": [c for c in places["related_countries"] if c not in excluded]}
    kept_out = [c for c in dict.fromkeys([*criteria.excluded_countries, *excluded]) if c not in places["countries"]]
    criteria = criteria.model_copy(update={"excluded_countries": kept_out})
    return with_zero_euro_issuer(with_places(before, criteria, places, update.place))


def apply_message(deps: Dependencies, state: SearchState, scan_text: bool = True) -> tuple[dict, dialogue.TurnResult]:
    """Applies the analyzer's typed reading of the message: its facts (`merged_facts`), then the search objective
    (app/services/dialogue.py), then the next step. scan_text: a place the reading left out may be taken from the
    customer's words (not for a question or a selection: a country they ask about is not a fact they state)."""
    analysis = analysis_of(state)
    update = analysis.criteria_update or CriteriaUpdate()
    before, text = criteria_of(state), last_customer_text(state)
    criteria = merged_facts(deps, before, update, analysis.intent == "correct", text if scan_text else None)
    proposed = SearchMode(analysis.search_mode) if analysis.search_mode else (
        SearchMode.CURRENCY_OVERVIEW if analysis.intent == "overview" else None)
    turn = dialogue.apply_turn(objective_of(state), before, criteria, update, text, proposed, _place_codes,
                               analysis.intent)
    objective, criteria = turn.objective, turn.criteria
    # A rejection changes what may be shown, so a list follows even without new details.
    decision = next_step(state, objective, criteria, material=turn.material or analysis.intent == "reject")
    result = {"criteria": criteria.model_dump(), "objective": objective.model_dump(mode="json"),
              "dialogue": {"intent": analysis.intent, "proposed_mode": str(proposed) if proposed else None,
                           "turn": turn.changes, "decision": decision.to_dict(),
                           "statuses": dialogue.statuses(objective, criteria)}}
    if any(turn.changes.get(k) for k in FACTS_CHANGED):
        result["identifications"] = []  # hypotheses from the facts before a change never outlive them
    return result, turn


def merge_criteria(deps: Dependencies, state: SearchState) -> dict:
    """The message describes, refines or corrects the search: apply it, then the policy's next step."""
    result, _ = apply_message(deps, state)
    if state["phase"] in ("choose_period", "choose_era"):  # typed instead of clicking
        result["phase"] = "describe"
    if state["phase"] in AFTER_RESULTS and result["dialogue"]["decision"]["action"] != "acknowledge":
        result |= {"selected_item_ids": [], "pending_question": None}  # a fresh list follows
    return result


def note_details(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """A message after a list that selects, asks, compares or asks for more AND states details ("number 2 is
    close, but mine is 50"): the details are kept (they are never lost to the routing), then the message's own
    intent is handled. A new search follows only "more results" with a material change, and an item picked by details
    that none on the list has ("the 5000 yen one"). A detail repeated after we asked which of two is right
    (`replies.pick_conflict`) answers that: the other one is withdrawn."""
    result, turn = apply_message(deps, state, scan_text=False)
    analysis = analysis_of(state)
    research = analysis.intent == "request_more_results" and turn.material
    if analysis.intent == "select" and not set(analysis.selected_numbers) & set(on_screen(state)):
        criteria = selection.one_currency(turn.criteria, analysis.criteria_update)
        result["criteria"] = criteria.model_dump()
        conflict = (state.get("dialogue") or {}).get("pick_conflict") or []
        if wrong := selection.overruled(conflict, analysis.criteria_update, turn.changes.get("added", [])):
            changes: dict = {"withdrawn": [], "unknown": []}
            criteria = dialogue.withdraw_fields(turn.objective, criteria, wrong, changes)
            result |= {"criteria": criteria.model_dump(), "objective": turn.objective.model_dump(mode="json"),
                       "identifications": []}
            result["dialogue"] |= {"turn": {**turn.changes, "withdrawn": changes["withdrawn"]},
                                   "statuses": dialogue.statuses(turn.objective, criteria)}
        choice = selection.on_the_list(deps, {**state, **result}, runtime.context.chat_id) if turn.material else None
        research = choice is not None and choice.none_fits
    result["dialogue"] |= {"kept_for": analysis_of(state).intent, "search_again": research}
    if research:
        result |= {"selected_item_ids": [], "pending_question": None}
    return result


def read_photos(deps: Dependencies, state: SearchState) -> dict:
    """The photos' readings (app/agent/vision.py; read by the service before this run) as a description: the
    facts they show are applied like the customer's words, and each item on them is a hypothesis for the
    search (no further LLM call). Nothing usable: say why and wait for other photos."""
    kind = state["item_kind"]
    readings = [vision.PhotoReading.model_validate(r) for r in state.get("photo_readings") or []]
    found = vision.groups(readings, kind)
    # Why a photo of this message was not read (a code per failed call, for the developer log; no retry).
    failed = {"photo_failures": [r.failure for r in readings if r.failure] or None}
    if not found:
        reasons = "; ".join(dict.fromkeys(r.why_not(kind) for r in readings)) or "nothing could be read"
        return {**say(replies.PHOTOS_UNREADABLE.format(reasons=reasons, kind=kind)), "photo_readings": None,
                **failed}
    analysis = InputAnalysis(intent="describe", criteria_update=vision.criteria_update(found))
    result, _ = apply_message(deps, {**state, "analysis": analysis.model_dump(), "phase": "describe"}, scan_text=False)
    hypotheses = [i.model_dump() for i in (vision.identification(g) for g in found) if i]
    if "identifications" in result:  # the photo's facts changed the criteria: stale hypotheses go, except the
        # earlier ones this photo continues (another side of the same item: identify_item keeps the more
        # specific one, completed). Another face value, country or period: dropped as before.
        result["identifications"] = [i.model_dump() for i in evidence.still_held(
            [Identification.model_validate(i) for i in state.get("identifications") or []],
            [Identification.model_validate(h) for h in hypotheses])]
    return {**result, "analysis": analysis.model_dump(), "phase": "describe", "photo_readings": None, **failed,
            "photo_offered": False, "photo_hypotheses": hypotheses, "search_failed": False,
            "agent_question": None, "search_decision": None}
