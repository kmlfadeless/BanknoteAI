"""Reading what the customer sent, words or photos, and applying it to the search: one model call reads a message
(`analyze_input`); local code validates it and changes the criteria and the objective (`apply_message`)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, NamedTuple

from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from app.agent import countries, evidence, render, replies, vision
from app.agent.dependencies import Dependencies
from app.agent.llm import criteria_facts
from app.agent.periods import valid_years
from app.agent.render import say
from app.agent.schemas import CriteriaUpdate, Identification, InputAnalysis, SearchCriteria
from app.agent.state import ChatContext, SearchState
from app.agent.state_view import (
    AFTER_RESULTS,
    BEFORE_RESULTS,
    analysis_of,
    criteria_of,
    kind_of,
    last_customer_text,
    next_step,
    on_screen,
)
from app.domain.denomination import amount_only, stated_value
from app.domain.objective import SOFT, ConstraintStatus, SearchMode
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
    said = state["messages"]
    if with_photos := bool(state.get("photo_readings")):  # what the photos show is not what the customer says
        said = [*said[:-2], said[-1]]
    history = [render.for_model(m) for m in said]  # without N# and record links (D27)
    phase = "describe" if state["phase"] in BEFORE_RESULTS else state["phase"]
    analysis = deps.brain.analyze(history, phase, state.get("item_kind"), items, objective=known)
    if analysis is None and with_photos:
        return {"analysis": None}  # read_photos goes on with the photos and says so
    if analysis is None:  # the model failed: the search, an open question and kept results stay as they are
        return {**say(replies.ANALYSIS_FAILED), "analysis": None}
    return {"analysis": analysis.model_dump(), "search_failed": False, "agent_question": None,
            "search_decision": None, "photo_offered": False}


def defect_notice(state: SearchState) -> dict:
    analysis = analysis_of(state).model_copy(update={"mentions_defect": False})
    return {**say(replies.DEFECT_NOTICE), "analysis": analysis.model_dump()}


def reply_off_topic(state: SearchState) -> dict:
    return say(replies.OFF_TOPIC.format(target=kind_of(state)))


def suggest_new_chat(state: SearchState) -> dict:
    return say(replies.NEW_CHAT.format(kind=kind_of(state)))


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
    result: dict[str, Any] = {"criteria": criteria.model_dump(), "objective": objective.model_dump(mode="json"),
              "dialogue": {"intent": analysis.intent, "proposed_mode": str(proposed) if proposed else None,
                           "turn": turn.changes, "decision": decision.to_dict(),
                           "statuses": dialogue.statuses(objective, criteria)}}
    if any(turn.changes.get(k) for k in FACTS_CHANGED):
        result["identifications"] = []  # hypotheses from the facts before a change never outlive them
    return result, turn


def merge_criteria(deps: Dependencies, state: SearchState) -> dict:
    """The message describes, refines or corrects the search: apply it, then the policy's next step."""
    result, _ = apply_message(deps, state)
    if state["phase"] not in AFTER_RESULTS:  # typed instead of a click or a photo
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


def _words_with_photos(state: SearchState) -> tuple[InputAnalysis | None, bool]:
    """The reading of what the customer wrote with the photos, when it describes the item; and whether the words had to
    be left out (another language, off topic, not read). "What is this?" adds nothing, but is no misunderstanding."""
    if not state.get("photo_text"):
        return None, False
    analysis = analysis_of(state) if state.get("analysis") else None
    if analysis is None or analysis.intent in ("not_english", "off_topic"):
        return None, True
    stated = analysis.criteria_update is not None and analysis.criteria_update.states_something()
    return (analysis if stated or analysis.search_mode else None), False


def _said_before(state: SearchState) -> CriteriaUpdate:
    """What the customer has written about the item so far, for a photo that follows. Nothing once a photo was used: then
    the facts known are no longer only their words, and a new photo is the newest input."""
    if state.get("method") == "photo":
        return CriteriaUpdate()
    criteria, statuses = criteria_of(state), objective_of(state).statuses
    unsure = [f for f in evidence.DISPUTABLE if statuses.get(f) in (*SOFT, ConstraintStatus.UNKNOWN)]
    return CriteriaUpdate(place=" or ".join(map(countries.name_of, criteria.countries)) or criteria.place_text,
                          denomination=criteria.denomination, currency=criteria.currency,
                          year_from=criteria.year_from, year_to=criteria.year_to, uncertain_fields=unsure)


class _Words(NamedTuple):
    """The customer's words that go with the photos: over several messages while it is open which of the two is right."""

    said: CriteriaUpdate = CriteriaUpdate()
    text: str = ""
    mode: str | None = None
    correct: bool = False
    settled: frozenset[str] = frozenset()  # the disputed fields the customer has decided so far: never asked again


def _open_words(state: SearchState) -> _Words:
    """The words of the open question (`photo_conflict`), else what was said before."""
    if not (conflict := state.get("photo_conflict")):
        return _Words(_said_before(state))
    return _Words(CriteriaUpdate(**conflict["said"]), conflict["text"], conflict["mode"], conflict["correct"],
                  frozenset(conflict.get("settled") or ()))


def _with_answer(words: _Words, analysis: InputAnalysis, text: str) -> _Words:
    update = analysis.criteria_update or CriteriaUpdate()
    if "country" not in update.uncertain_fields and dialogue.hedges_place(text, update.place):
        update = update.model_copy(update={"uncertain_fields": [*update.uncertain_fields, "country"]})
    return _Words(evidence.later(words.said, update), "\n".join(t for t in (words.text, text) if t),
                  analysis.search_mode or words.mode, words.correct or analysis.intent == "correct", words.settled)


def _sort_photos(found: list[list[vision.PhotoReading]], said: CriteriaUpdate, settled: frozenset[str]) \
        -> tuple[list[list[vision.PhotoReading]], list[tuple[CriteriaUpdate, list[str]]], list[str]]:
    """The items on the photos beside the customer's words: those that fit; those only the customer can decide about, with
    the disputed fields; and what to say about the rest. settled: fields the customer has decided. Their words count
    there. A photo read with low confidence is asked about too: the model says "low" for a whole photo, also when only the
    year is missing on a clearly readable front."""
    fitting, open_, notes = [], [], []
    seen = [(group, vision.criteria_update([group])) for group in found]
    wrong = [evidence.disputes(said, one) for _, one in seen]
    one_fits = any(not fields for fields in wrong)  # two items, and the words say which
    for (group, one), fields in zip(seen, wrong):
        if not fields:
            fitting.append(group)
            continue
        other_item = evidence.OTHER_ITEM & set(fields)
        unsettled = [f for f in fields if f not in settled]
        if unsettled and not one_fits and not other_item & settled:
            open_.append((one, unsettled))
        elif other_item or one_fits:
            notes.append(replies.PHOTO_LEFT_OUT.format(seen=vision.name_of(group)))
        else:
            notes.append(replies.PHOTO_YEARS_LEFT_OUT.format(seen=_span(one)))
            fitting.append(group)
    return fitting, open_, notes


def _ask_which_is_right(state: SearchState, found: list[list[vision.PhotoReading]], words: _Words,
                        open_: list[tuple[CriteriaUpdate, list[str]]], notes: list[str]) -> dict:
    """The photo and the words contradict each other and the customer is not unsure: no search until the customer has decided
    (`settle_photos`). Both are kept; nothing of them is applied yet."""
    fields = [f for f in evidence.DISPUTABLE if any(f in disputed for _, disputed in open_)]
    asked = {f: [one for one, disputed in open_ if f in disputed] for f in fields}
    if "denomination" in asked and "currency" in asked:  # one line: "20 dollars" and "50 hryvnia"
        del asked["currency"]
        asked["denomination"] = [one for one, disputed in open_ if {"denomination", "currency"} & set(disputed)]
    question = replies.photo_conflict([(f, *_both_sides(f, words.said, seen)) for f, seen in asked.items()])
    objective = dialogue.ask_record(objective_of(state), dialogue.Decision("ask", fields, "photo_conflict"))
    return {**say("\n\n".join([*notes, question])), "phase": "describe", "photo_offered": False,
            "objective": objective.model_dump(mode="json"), "photo_hypotheses": None, "agent_question": None,
            "photo_conflict": {"readings": [r.model_dump() for group in found for r in group], "fields": fields,
                               "said": words.said.model_dump(), "text": words.text, "mode": words.mode,
                               "correct": words.correct, "settled": sorted(words.settled)}}


def _span(facts: CriteriaUpdate) -> str:
    return "–".join(str(y) for y in dict.fromkeys((facts.year_from, facts.year_to)) if y)


def _both_sides(field: str, said: CriteriaUpdate, seen: list[CriteriaUpdate]) -> tuple[str, str]:
    """(what the photos show, what the customer wrote) about a disputed field."""
    def value(facts: CriteriaUpdate) -> str:
        return {"country": facts.place or f"not {facts.not_place}", "period": _span(facts),
                "currency": evidence.currency_name(facts) or "",
                "denomination": evidence.with_currency(facts.denomination, facts.currency) or ""}[field]
    return " / ".join(dict.fromkeys(map(value, seen))), value(said)


def _use_photos(deps: Dependencies, state: SearchState, found: list[list[vision.PhotoReading]], words: _Words,
                notes: Sequence[str] = ()) -> dict:
    """The photos' readings and the customer's words as one description: the facts are applied like a message, and each
    item on the photos is a hypothesis for the search (no further model call). Asks when the two contradict."""
    fitting, open_, left_out = _sort_photos(found, words.said, words.settled)
    if open_:
        return _ask_which_is_right(state, found, words, open_, [*notes, *left_out])
    seen = vision.criteria_update(fitting) if fitting else CriteriaUpdate()
    update = evidence.with_photo(words.said, seen)
    analysis = InputAnalysis(intent="correct" if words.correct else "describe", criteria_update=update,
                             search_mode=words.mode)
    # Read with the customer's own words; without any, with the photos' reading (the message before words left out).
    text = words.text or next(str(m.content) for m in reversed(state["messages"]) if vision.is_summary(str(m.content)))
    known = criteria_of(state)
    if (money := evidence.currency_name(update)) and money != known.currency:  # settled here: no earlier one beside it
        known = known.model_copy(update={"currency": None, "denomination": amount_only(known.denomination)})
    result, _ = apply_message(deps, {**state, "criteria": known.model_dump(), "messages": [HumanMessage(text)],
                                     "phase": "describe", "analysis": analysis.model_dump()}, scan_text=bool(words.text))
    kind = kind_of(state)
    hypotheses = [i.model_dump() for i in map(vision.identification, fitting) if i and evidence.stands(words.said, i)]
    if hypotheses:  # the customer's certain facts count in our hypotheses too
        hypotheses, _ = evidence.merge_text(hypotheses, words.said, SearchCriteria(**result["criteria"]), kind)
    if "identifications" in result:  # the photo's facts changed the criteria: stale hypotheses go, except the
        # earlier ones this photo continues (another side of the same item: identify_item keeps the more
        # specific one, completed). Another face value, country or period: dropped as before.
        result["identifications"] = [i.model_dump() for i in evidence.still_held(
            [Identification.model_validate(i) for i in state.get("identifications") or []],
            [Identification.model_validate(h) for h in hypotheses])]
    notes = list(dict.fromkeys([*notes, *left_out]))
    return {**(say("\n\n".join(notes)) if notes else {}), **result, "analysis": analysis.model_dump(),
            "phase": "describe", "photo_offered": False, "photo_hypotheses": hypotheses, "photo_conflict": None,
            "search_failed": False, "agent_question": None, "search_decision": None,
            "photo_left_out": bool(found) and not fitting, **({"method": "photo"} if fitting else {})}


def read_photos(deps: Dependencies, state: SearchState) -> dict:
    """The photos' readings (app/agent/vision.py; read by the service before this run), together with the words sent with
    them (read by analyze_input) or written before (`_use_photos`). Nothing usable at all: say why and wait for other
    photos or words."""
    kind = kind_of(state)
    readings = [vision.PhotoReading.model_validate(r) for r in state.get("photo_readings") or []]
    found = vision.groups(readings, kind)
    typed, left_out = _words_with_photos(state)
    # Why a photo of this message was not read (a code per failed call, for the developer log; no retry).
    done = {"photo_failures": [r.failure for r in readings if r.failure] or None, "photo_readings": None,
            "photo_text": None}
    reasons = "; ".join(dict.fromkeys(r.why_not(kind) for r in readings)) or "nothing could be read"
    if not found and typed is None:
        return {**say(replies.PHOTOS_UNREADABLE.format(reasons=reasons, kind=kind)), **done, "phase": "await_photos"}
    words = _open_words(state)
    if typed:
        if state.get("photo_conflict"):  # words with a better photo, while it is open which is right: an answer
            words = words._replace(settled=words.settled | evidence.stated(typed.criteria_update or CriteriaUpdate()))
        words = _with_answer(words, typed, last_customer_text(state))
    notes = [replies.TEXT_LEFT_OUT] if left_out else []
    if not found:
        notes.append(replies.PHOTOS_LEFT_OUT.format(reasons=reasons))
        found = _photos_in_question(state)
    return {**_use_photos(deps, state, found, words, notes), **done}


def _photos_in_question(state: SearchState) -> list[list[vision.PhotoReading]]:
    readings = (state.get("photo_conflict") or {}).get("readings") or []
    return vision.groups([vision.PhotoReading.model_validate(r) for r in readings], kind_of(state))


def settle_photos(deps: Dependencies, state: SearchState) -> dict:
    """The answer to "which is right, the photo or your description?": one of the two (no model call), the details
    themselves, or "I don't know", and then the photo counts. A detail that answers nothing is kept and the question
    asked again; what an earlier answer decided stays decided."""
    words, text = _open_words(state), last_customer_text(state)
    fields = set((state["photo_conflict"] or {})["fields"])
    settled: set[str] = fields
    source = evidence.chosen_source(text)
    if source == "photo" or dialogue.bare_reply(text):
        words = words._replace(said=evidence.without(words.said, fields))
    elif source != "words":
        analysis = analysis_of(state)
        update = analysis.criteria_update or CriteriaUpdate()
        words, settled = _with_answer(words, analysis, text), evidence.stated(update)
        if update.answers_last_question:
            words = words._replace(said=evidence.without(words.said, fields - settled))
    return _use_photos(deps, state, _photos_in_question(state), words._replace(settled=words.settled | settled))
