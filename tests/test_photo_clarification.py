"""Front and back in separate turns: the review step asks for the other side, the customer sends its photo, and the
kept results are ranked again. Protects against: the new side's years and design being lost, the photo comparison
being refused, issues of other years staying next to the verified one (and in Found), and the model's order being
replaced by the local one.

Offline: synthetic printed designs (real OpenCV keypoints), a scripted vision reader, a scripted tool-calling model,
and made-up catalog records of one design issued in several years (like the 10 hryven notes)."""

import json

import pytest
from langchain_core.messages import ToolMessage

from app.agent import evidence, goal_agent, picture_check, ranking_agent, vision
from app.agent.schemas import CriteriaUpdate
from app.agent.ranking_agent import RankJob
from app.agent.schemas import CatalogIds, Identification, ResultRef, SearchCriteria
from app.agent.vision import PhotoReading
from app.domain.objective import SearchMode
from app.domain.ranking import Code, Ranked
from app.services import offers, presentation
from app.tools import build_registry
from app.tools.registry import ToolContext, ToolRefused
from app.tools.settings import InMemoryToolSettings, ToolSettings
from tests.test_ranking_agent import CRITERIA, note, note_picture
from tests.test_tools import ScriptedToolModel, call

# One printed design issued in several years: separate catalog records (made up here, under Ukraine, a country our
# country table knows; no Numista data).
ISSUES = {"ua-10-2004": "2004", "ua-10-2005": "2005", "ua-10-2011": "2011", "ua-10-2013": "2013", "ua-10-2015": "2015"}
FRONT = PhotoReading(shows_item=True, kind="banknote", side="obverse", country="Ukraine", denomination="10 hryvnias",
                     currency="hryvnia", unit="hryvnia", confidence="high", title="10 Hryven, Ukraine",
                     features=["portrait of a hetman", "coat of arms"], colors=["red", "pink"])
BACK = PhotoReading(shows_item=True, kind="banknote", side="reverse", country="Ukraine", denomination="10 hryven",
                    currency="hryvnia", unit="hryvnia", year_from=2013, confidence="high",
                    title="10 Hryven 2013, Ukraine", features=["cathedral", "kobza"], inscriptions=["2013"],
                    colors=["red", "pink"])
OTHER_ITEM = PhotoReading(shows_item=True, kind="banknote", side="reverse", country="Ukraine",
                          denomination="20 hryven", currency="hryvnia", unit="hryvnia", year_from=2003,
                          confidence="high", title="20 Hryven 2003, Ukraine", features=["opera house"])


class InOrder:
    """The vision reader: one reading per photo, in the order sent."""

    name = "fake"

    def __init__(self, *readings):
        self.readings = list(readings)

    def available(self):
        return True

    def read(self, photo_b64, kind, config=None):
        return self.readings.pop(0)


class Model:
    """The search step searches the country page; the review step asks for the other side; the ranking step
    compares the photo, scores, and gives the reversed list."""

    def __init__(self, ask="other_side"):
        self.ask, self.observations = ask, []

    def __call__(self, messages):
        brief = json.loads(messages[1].content)
        if messages[0].content.startswith("A catalog search"):
            return call("ask_before_showing", field=self.ask, question="Could you tell me more about it?")
        if "results_in_current_order" not in brief:
            return call("search_catalog", option=0)
        done = [m for m in messages if isinstance(m, ToolMessage)]
        self.observations = [(m.name, json.loads(m.content)) for m in done]
        names = [m.name for m in done]
        if brief.get("photo_comparison") == "done" and "compare_with_photo" not in names:  # offered: a photo to compare
            return call("compare_with_photo", numbers=[])
        if "score_parameters" not in names:
            return call("score_parameters", numbers=[])
        numbers = [r["number"] for r in brief["results_in_current_order"]]
        return call("finish_ranking", ranking=[{"number": n, "reasons": ["country_fits"]} for n in reversed(numbers)])


@pytest.fixture
def issues(chat):
    """The issues, each with a catalog picture of the one design."""
    base = chat.catalog._items["demo-bn-10"]
    for number, (item_id, years) in enumerate(ISSUES.items()):
        chat.catalog._items[item_id] = base.model_copy(update={
            "id": item_id, "title": "10 Hryven", "country": "Ukraine", "denomination": "10", "currency": "Hryvnia",
            "years": years, "image_urls": [f"https://img.example/{item_id}.jpg"], "obverse": "", "reverse": "",
            "catalog_ids": CatalogIds(numista=f"N#U{years}", pick=f"P-119{'abcde'[number]}")})
    return chat


def photo_flow(chat, back=BACK):
    """Photo of the front; the review step asks for the other side; its photo in the next turn. Returns the replies
    and how many customer photos each comparison got."""
    compared = []

    def similarity(photos, urls):
        compared.append(len(photos))
        return {"verdict": picture_check.SAME, "points": 90, "score": 0.75, "same_design": True}

    chat.graph_deps.search_model = ScriptedToolModel(Model())
    chat.graph_deps.picture_similarity = similarity
    chat.graph_deps.customer_photos = chat.service.recent_photos.of  # as the service wires it in production
    chat.service.tool_settings = ToolSettings(build_registry(), InMemoryToolSettings(),
                                              {"catalog": "demo", "image_recognition": True})
    chat.service.image_analyzer = InOrder(FRONT, back)
    chat.start(era="unknown")
    chat.service.choose_method("user-1", chat.id, "photo")
    first = chat.service.submit_photos("user-1", chat.id, [note_picture(1, tilt=1.0)])
    second = chat.service.submit_photos("user-1", chat.id, [note_picture(2, tilt=0.5)])
    return first, second, compared


def picker(reply):
    return next(m["picker"] for m in reply["messages"] if m.get("picker"))


# --- The whole case --------------------------------------------------------------------------------------------------
def test_the_other_side_completes_the_held_hypothesis_and_only_the_clear_match_is_shown_and_saved(issues):
    first, second, _ = photo_flow(issues)
    assert first["held"] and not any(m.get("picker") for m in first["messages"])  # asked before showing (kept)
    state = issues.state()
    # Both sides of one item: the front's design, the back's design and the year it shows.
    [held] = [Identification(**i) for i in state["identifications"]]
    assert (held.year_from, held.year_to) == (2013, 2013) and "2013" in held.title
    assert "hetman" in held.obverse and "cathedral" in held.reverse
    assert len(issues.service.recent_photos.of(issues.id)) == 2  # both sides kept for the comparison
    # The 2013 issue fits every fact; the other years contradict the year the back shows: not listed, not saved.
    assert [r["numista_id"] for r in state["results"]] == ["N#U2013"]
    assert state["presentation"]["contradicted"] == 4 and len(state["considered"]) >= 4
    [entry] = issues.service.found("user-1")
    assert [i.numista_id for i in entry.items] == ["N#U2013"]
    # One result: the answer, without Confirm match (Not this one stays).
    shown = picker(second)
    assert not shown.get("mine_buttons") and shown.get("not_mine_button")


def test_downstream_tools_get_the_years_and_both_sides_the_photos_established(issues):
    photo_flow(issues)
    ref = ResultRef(**issues.state()["results"][0])
    shop, history = goal_agent.facts_of(ref, "banknote")
    assert shop.years == "2013" and "2013" in shop.query(offers.COUNTRIES["DE"], with_year=True, with_reference=False)
    assert history["years"] == "2013" and "cathedral" in history["back"] and "hetman" in history["front"]


def test_the_photo_tool_compares_both_sides_after_the_clarification(issues):
    # Two records of the 2013 year (a replacement series, say): both fit, so the model ranks them with the photo.
    base = issues.catalog._items["ua-10-2013"]
    issues.catalog._items["ua-10-2013r"] = base.model_copy(update={
        "id": "ua-10-2013r", "image_urls": ["https://img.example/ua-10-2013r.jpg"],
        "catalog_ids": CatalogIds(numista="N#U2013R", pick="P-119f")})
    _, _, compared = photo_flow(issues)
    ranking = issues.state()["ranking"]
    assert ranking["photo_comparison"] == "available" and ranking["photos_kept"] == 2
    assert ranking["steps"][0] == {"tool": "compare_with_photo", "numbers": [], "outcome": "ok", "by": "program"}
    assert compared == [2, 2]  # each result compared with both sides
    assert ranking["order"] == [2, 1]  # the model's order: nothing contradicts either
    assert sorted(r["numista_id"] for r in issues.state()["results"]) == ["N#U2013", "N#U2013R"]


def test_without_the_comparison_library_the_photo_tool_is_not_offered_and_the_log_says_why(issues, monkeypatch):
    base = issues.catalog._items["ua-10-2013"]
    issues.catalog._items["ua-10-2013r"] = base.model_copy(update={"id": "ua-10-2013r",
                                                                   "catalog_ids": CatalogIds(numista="N#U2013R")})
    monkeypatch.setattr(picture_check, "_AVAILABLE", False)  # an image built before OpenCV was required
    photo_flow(issues)
    ranking = issues.state()["ranking"]
    assert "compare_with_photo" not in ranking["tools_offered"] and ranking["photo_comparison"] == "unavailable"
    assert ranking["photos_kept"] == 2 and ranking["outcome"] == "ranked"
    exported = issues.service.developer_log(issues.id)["final_state"]
    assert exported["ranking"]["photo_comparison"] == "unavailable" and exported["ranking"]["photos_kept"] == 2
    assert exported["presentation"]["contradicted"] == 4  # the issues of other years


def test_a_photo_of_another_item_is_searched_as_a_new_item_and_never_merged(issues):
    photo_flow(issues, back=OTHER_ITEM)
    state = issues.state()
    assert not state.get("held_hits") and not state.get("held_identifications")
    assert [i["denomination"] for i in state["identifications"]][0] == "20 hryven"  # its own hypothesis only
    assert not any(i.get("year_from") == 2013 or "hetman" in (i.get("obverse") or "")
                   for i in state["identifications"])
    assert len(issues.service.recent_photos.of(issues.id)) == 1  # its photo replaces the other item's


# --- The parts ---------------------------------------------------------------------------------------------------------
def test_combining_keeps_what_was_established_and_adds_only_what_the_new_side_shows():
    front = Identification(title="10 Hryven, Ukraine", country="Ukraine", denomination="10 hryvnias",
                           currency="hryvnia", description=vision.PHOTO_DESCRIPTION, obverse="a hetman")
    back = Identification(title="10 Hryven 2013, Ukraine", country="Ukraine", denomination="10 hryven",
                          currency="hryvna", year_from=2013, year_to=2013, description=vision.PHOTO_DESCRIPTION,
                          reverse="a cathedral", obverse="misread")
    both = evidence.combine(front, back)
    assert (both.year_from, both.year_to, both.title) == (2013, 2013, "10 Hryven 2013, Ukraine")
    assert (both.obverse, both.reverse, both.denomination, both.currency) == ("a hetman", "a cathedral",
                                                                             "10 hryvnias", "hryvnia")
    dated = front.model_copy(update={"year_from": 2004, "year_to": 2004})
    assert evidence.combine(dated, back).year_from == 2004  # a disagreement keeps the earlier fact
    other = back.model_copy(update={"denomination": "20 hryven"})
    assert evidence.same_claim(front, back) and not evidence.same_claim(front, other)
    assert not evidence.continues([front.model_dump()], [other.model_dump()])
    assert evidence.continues([front.model_dump()], [back.model_dump()]) and evidence.continues(None, [back.model_dump()])


def test_kept_photos_are_added_for_the_other_side_and_replaced_for_another_item():
    kept = vision.RecentPhotos()
    kept.keep("c", ["front"])
    kept.keep("c", ["back"], add=True)
    assert kept.of("c") == ["front", "back"]
    kept.keep("c", ["another"])
    assert kept.of("c") == ["another"]
    for n in range(6):
        kept.keep("c", [f"p{n}"], add=True)
    assert len(kept.of("c")) == vision.RecentPhotos.MAX_PHOTOS


def _job(**extra):
    items = {1: note(1, "10 Hryven", "2013"), 2: note(2, "10 Hryven", "2013"), 3: note(3, "10 Hryven", "2004")}
    refs = [ResultRef(id=i.id, number=n, kind="banknote", numista_id=f"N#{n}") for n, i in items.items()]
    return RankJob(kind="banknote", chat_id="c", refs=refs, items=items,
                   criteria=CRITERIA.model_copy(update={"year_from": 2013}), **extra)


def test_without_a_photo_comparison_the_models_order_stands_within_the_facts_guard():
    # Without a photo verdict the model's order (e.g. [1, 5, 4, 3, 2]) must not be replaced by [1, 2, 3, 4, 5].
    ranked = _job(photo_identification=True, identifying=True)
    ranked.finish([{"number": 2}, {"number": 3}, {"number": 1}])
    assert ranked.order == [2, 1, 3]  # the model's order, except the result of another year goes after
    free = _job(photo_identification=True, identifying=True)
    free.finish([{"number": 2}, {"number": 1}, {"number": 3}])
    assert free.order == [2, 1, 3]


def test_photo_refusals_carry_a_reason_code_for_the_developer_log(monkeypatch):
    with pytest.raises(ToolRefused) as refused:
        _job().compare_with_photo([])
    assert refused.value.code == "no_customer_photo"
    plain = _job(photos=list, picture_score=lambda photos, urls: {})
    with pytest.raises(ToolRefused) as refused:
        plain.compare_with_photo([])
    assert refused.value.code == "photo_unreadable"
    monkeypatch.setattr(picture_check, "_AVAILABLE", False)
    with pytest.raises(ToolRefused) as refused:
        _job(photos=lambda: ["s"], picture_score=lambda photos, urls: {}).compare_with_photo([])
    assert refused.value.code == "photo_comparison_unavailable"
    # In the step's log: the code, never the model's text.
    registry = build_registry()
    context = ToolContext(user_id="u", chat_id="c", phase="describe", enabled=registry.enabled({}, {}))
    script = {2: call("compare_with_photo", numbers=[]), 4: call("finish_ranking", ranking=[{"number": 1}])}
    run = ranking_agent.run(ScriptedToolModel(lambda messages: script[len(messages)]), registry, context,
                            _job(photos=lambda: ["s"], picture_score=lambda photos, urls: {}))
    assert run.steps[0] == {"tool": "compare_with_photo", "numbers": [], "outcome": "refused",
                            "reason": "photo_comparison_unavailable", "by": "program"}


def _ranked(item_id, conflicts, confidence, verification, hypothesis=0):
    return Ranked(item_id=item_id, customer_score=1.0, hypothesis_score=1.0, prior=0.0,
                  evidence=[Code.COUNTRY_MATCH, Code.VALUE_MATCH], conflicts=conflicts, hypothesis=hypothesis,
                  confidence=confidence, verification=verification)


def _select(ranked, mode=SearchMode.IDENTIFICATION):
    return presentation.select(ranked, {r.item_id: r.hypothesis for r in ranked}, mode)


CLEAR, OTHER_YEAR = ("strong", "verified"), ("weak", "contradicted")


def test_a_clear_match_is_shown_without_the_records_that_contradict_the_customers_facts():
    selection = _select([_ranked("a", 0, *CLEAR), _ranked("b", 1, *OTHER_YEAR), _ranked("c", 1, *OTHER_YEAR)])
    assert [r.item_id for r in selection.presented] == ["a"] and selection.contradicted == 2
    assert {r.item_id for r in selection.considered} == {"b", "c"}  # still there for "Show the others"


@pytest.mark.parametrize("ranked, shown", [
    # Two records fit equally well: both are honest alternatives.
    ([("a", 0, *CLEAR), ("b", 0, *CLEAR)], ["a", "b"]),
    # No clear match (the years are unchecked): the best guess alone, never next to a record that does not fit.
    ([("a", 0, "tentative", "partially_verified"), ("b", 1, *OTHER_YEAR)], ["a"]),
    # Only near misses: no match at all ("show the others" lists them with what does not fit).
    ([("a", 1, *OTHER_YEAR), ("b", 1, *OTHER_YEAR)], []),
])
def test_records_that_fit_are_alternatives_and_contradicted_ones_are_not(ranked, shown):
    assert [r.item_id for r in _select([_ranked(*r) for r in ranked]).presented] == shown


def test_the_rule_holds_for_every_search_but_the_customers_own_catalogue_number():
    ranked = [_ranked("a", 0, *CLEAR), _ranked("b", 1, *OTHER_YEAR)]
    thematic = _select(ranked, SearchMode.THEMATIC_SEARCH)
    assert [r.item_id for r in thematic.presented] == ["a"] and thematic.contradicted == 1
    # Another item's record (two hypotheses, as from two photos) contradicts the customer's facts all the same.
    two_items = _select([_ranked("a", 0, *CLEAR, hypothesis=0), _ranked("x", 1, *OTHER_YEAR, hypothesis=1)])
    assert [r.item_id for r in two_items.presented] == ["a"]
    lookup = presentation.select([_ranked("a", 0, *CLEAR), _ranked("b", 1, *OTHER_YEAR)], {"a": 0, "b": 0},
                                 SearchMode.IDENTIFICATION, own_number={"a", "b"})
    assert [r.item_id for r in lookup.presented] == ["a", "b"]  # a catalogue number the customer gave: all of it


# --- The same merge for a typed answer ---------------------------------------------------------------------------------
GUESS = Identification(title="10 Hryven, Ukraine", country="Ukraine", denomination="10 hryven", currency="hryvnia",
                       unit="hryvnia", year_from=2004, year_to=2005, description="Our model's guess.")
SAID = {"place": "Ukraine", "denomination": "10 hryven", "currency": "hryvnia"}


def typed_flow(chat, hypothesis=GUESS):
    """A description (our model guesses the years); the review step asks for the years before showing."""
    chat.graph_deps.search_model = ScriptedToolModel(Model(ask="years"))
    chat.brain.identifications = [hypothesis]
    chat.start()  # the period left open, so the years may be asked
    first = chat.say(intent="describe", criteria_update=SAID)
    assert first["held"] and chat.state()["review"]["decision"]["field"] == "years"
    return first


def test_a_typed_answer_is_merged_like_a_photo_and_reaches_ranking_qa_history_shop_and_found(issues):
    typed_flow(issues, GUESS.model_copy(update={"year_from": None, "year_to": None}))
    reply = issues.say("the back says 2013 and shows a cathedral", intent="describe",
                       criteria_update={"year_from": 2013, "sides": [{"claimed_side": "reverse",
                                                                      "features": ["cathedral"]}]})
    state = issues.state()
    [held] = [Identification(**i) for i in state["identifications"]]
    assert (held.year_from, held.year_to, held.title) == (2013, 2013, "10 Hryven 2013, Ukraine")
    assert held.reverse == "cathedral"
    assert state["clarification"] == {"source": "text", "added": ["reverse", "years"], "replaced": [],
                                      "uncertain": []}
    assert [r["numista_id"] for r in state["results"]] == ["N#U2013"]  # ranking: the other years are left out
    ref = ResultRef(**state["results"][0])
    assert ref.identification.year_from == 2013  # what QA, history and the shop search read
    shop, history = goal_agent.facts_of(ref, "banknote")
    assert shop.years == "2013" and history["back"] == "cathedral"
    [entry] = issues.service.found("user-1")
    assert [i.numista_id for i in entry.items] == ["N#U2013"] and "2013" in (entry.items[0].title or "")
    assert reply["messages"][-1].get("picker")
    assert "clarification" in issues.service.developer_log(issues.id)["final_state"]


def test_an_explicit_correction_replaces_our_models_wrong_inference_in_the_kept_results(issues):
    wrong = GUESS.model_copy(update={"currency": "karbovanets", "year_from": None, "year_to": None})
    typed_flow(issues, wrong)
    issues.say("No, the currency is hryvnia", intent="correct", criteria_update={"currency": "hryvnia"})
    state = issues.state()
    [held] = [Identification(**i) for i in state["identifications"]]
    assert held.currency == "hryvnia" and state["clarification"]["replaced"] == ["currency"]
    ref = ResultRef(**state["results"][0])
    assert ref.identification.currency == "hryvnia"
    assert goal_agent.facts_of(ref, "banknote")[0].currency == "hryvnia"  # the shop search too


def test_corrected_years_outside_the_kept_results_are_looked_up_anew(issues):
    typed_flow(issues)  # our model guessed 2004-2005: the kept results are of those years
    issues.brain.identifications = [GUESS.model_copy(update={"year_from": None, "year_to": None})]
    issues.say("No, it is from 2013", intent="correct", criteria_update={"year_from": 2013})
    state = issues.state()
    assert not state.get("held_hits") and not state.get("clarification")  # not ranked among the wrong years
    assert state["criteria"]["year_from"] == 2013
    assert [r["numista_id"] for r in state["results"]] == ["N#U2013"]


def test_another_face_value_in_the_answer_is_another_item_searched_anew(issues):
    typed_flow(issues)
    issues.say("Sorry, it is a 20, not a 10", intent="correct", criteria_update={"denomination": "20 hryven"})
    state = issues.state()
    assert not state.get("held_hits") and not state.get("clarification")  # nothing merged into the 10's results
    assert issues.state()["criteria"]["denomination"] == "20 hryven"


def test_uncertain_and_approximate_answers_never_replace_and_photos_only_add():
    criteria = SearchCriteria(countries=["ua"], denomination="10 hryven", year_from=2013)
    unsure = CriteriaUpdate(year_from=2013, uncertain_fields=["period"])
    [kept], record = evidence.merge_text([GUESS.model_dump()], unsure, criteria, "banknote")
    assert (kept["year_from"], kept["year_to"]) == (2004, 2005) and record["uncertain"] == ["years"]
    about = criteria.model_copy(update={"year_from": 2010, "year_to": 2015, "approximate_years": True})
    [kept], record = evidence.merge_text([GUESS.model_dump()], CriteriaUpdate(year_from=2010, year_to=2015), about,
                                         "banknote")
    assert kept["year_from"] == 2004 and record["uncertain"] == ["years"]
    # A certain statement replaces our model's inference (as in the criteria); a photo reading never does.
    [kept], record = evidence.merge_text([GUESS.model_dump()], CriteriaUpdate(year_from=2013), criteria, "banknote")
    assert kept["year_from"] == 2013 and record["replaced"] == ["years"]
    read = GUESS.model_copy(update={"year_from": 2013, "year_to": 2013, "reverse": "a cathedral"})
    [kept], record = evidence.merge_photos([GUESS.model_dump()], [read.model_dump()])
    assert (kept["year_from"], kept["reverse"]) == (2004, "a cathedral") and record["replaced"] == []
    inside = GUESS.model_copy(update={"year_from": 2005, "year_to": 2005})
    assert evidence.merge_photos([GUESS.model_dump()], [inside.model_dump()])[0][0]["year_from"] == 2005  # narrows
