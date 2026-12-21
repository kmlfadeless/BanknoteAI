"""The ranking step: our model orders the shown results with tools (scripted fake model, offline)."""

import base64
import io
import json

from langchain_core.messages import AIMessage, ToolMessage
from PIL import Image

from app.agent import picture_check
from app.agent.render import status_label
from app.agent.schemas import Identification, ItemDetails, MatchInfo, Picture, ResultRef, SearchCriteria, SideDescription
from app.services import budget
from app.agent import ranking_agent
from app.tools import build_registry
from app.agent.ranking_agent import RankJob
from app.tools.registry import ToolContext, ToolRefused
from tests.test_graph import CATALOG_ONLY, LIST
from tests.test_tools import TWO, ScriptedToolModel, by_conversation, call

import pytest


def note(number, title, years, denomination="10", **extra):
    return ItemDetails(id=f"numista-{number}", kind="banknote", title=title, country="Ukraine", years=years,
                       denomination=denomination, currency="", short_description="", obverse="", reverse="",
                       record="summary", image_urls=[f"https://img.example/{number}a.jpg"],
                       match=MatchInfo(score=3.5, evidence=["country_match"]), **extra)


HRYVNIA = Identification(title="10 Hryven, Ukraine", country="Ukraine", denomination="10 hryven", currency="hryvnia",
                         unit="hryvnia", year_from=2004, year_to=2015, description="Read from the photo.")
CRITERIA = SearchCriteria(countries=["ua"], denomination="10 hryven", currency="hryvnia", year_from=2004, year_to=2015,
                          sides=[SideDescription(claimed_side="obverse", features=["portrait of Ivan Mazepa"],
                                           colors=["red", "pink"])])


def job(**extra):
    items = {1: note(1, "10 Hryven", "1918"), 2: note(2, "10 Hryven", "2004-2015"), 3: note(3, "10 Shahiv", "1918")}
    refs = [ResultRef(id=i.id, number=n, kind="banknote", numista_id=f"N#{n}") for n, i in items.items()]
    return RankJob(kind="banknote", chat_id="c", refs=refs, items=items, criteria=CRITERIA, candidates=[HRYVNIA],
                   **extra)


# --- The tools ------------------------------------------------------------------------------------------------------
def test_parameters_say_which_result_fits_in_our_own_labels():
    found = {r["number"]: r for r in job().score_parameters([])["results"]}
    assert found[2]["currency"] == "same" and found[2]["years"] == "fit" and found[2]["face_value"] == "match"
    assert found[1]["years"] == "outside"
    assert found[3]["currency"] == "different" and found[3]["face_value"] == "conflict"
    assert found[2]["design_words_found"] is None  # a catalog summary has no sides: unknown, not a mismatch


def test_our_own_hypothesis_never_confirms_itself():
    """Scenario: "Russian notes of 1992 with USSR text", no face value. Each record is linked to our model's own
    hypothesis of it; the customer's facts alone decide face_value / currency / years (unknown here)."""
    ranked = job()
    ranked.criteria = SearchCriteria(countries=["ua"], sides=[SideDescription(inscriptions=["USSR"])])
    found = {r["number"]: r for r in ranked.score_parameters([])["results"]}
    assert {found[n]["face_value"] for n in found} == {"unknown"} and {found[n]["years"] for n in found} == {"unknown"}
    assert found[2]["described_details"] == "not_checkable_in_summary"
    ranked.finish([{"number": 2, "reasons": ["face_value_fits", "years_fit", "country_fits"]}])
    assert ranked.reasons[2] == ["country_fits"]


def test_the_photo_verdict_is_all_the_model_gets_and_the_catalog_picture_is_not_returned():
    asked = []

    def score(photos, links):
        asked.append(links)
        return picture_check.judge([97 if "2a" in links[0] else 4], [800])

    ranked = job(photos=lambda: ["keypoints"], picture_score=score)
    answer = ranked.compare_with_photo([])
    assert [r["photo"] for r in answer["results"]] == ["different_design", "same_design", "different_design"]
    assert [r.get("matched_points") for r in answer["results"]] == [None, 97, None]  # points only for the same design
    assert "score" not in json.dumps(answer["results"]) and "photo_similarity" not in json.dumps(answer)
    assert "img.example" not in json.dumps(answer)  # the model never gets the catalog's picture links
    ranked.compare_with_photo([2])
    assert len(asked) == 3  # compared once per result


def test_no_photo_no_photo_tool():
    with pytest.raises(ToolRefused):
        job().compare_with_photo([1])


def test_the_models_picture_search_puts_checked_free_pictures_on_the_card():
    files = [Picture(file="File:10 hryven 2004 obverse.jpg", image="https://upload.example/a.jpg",
                     page="https://commons.example/a", licence="CC BY-SA 4.0", side="obverse"),
             Picture(file="File:Cat.jpg", image="https://upload.example/cat.jpg", page="p")]
    asked = []
    ranked = job(find_pictures=lambda queries, prefixes: asked.append(queries) or files,
                 pictures_check=lambda found, numista: (found, f"{len(found)} of {len(found)} look alike"))
    turn = budget.TurnBudget()
    with budget.opened(turn):
        answer = ranked.search_free_pictures(2, ["10 hryvnia 2004", "Ukraine 10 hryven banknote", "P-119", "x"])
    assert asked == [["10 hryvnia 2004", "Ukraine 10 hryven banknote", "P-119"]]  # at most 3, counted
    assert turn.used["picture_queries"] == 3
    assert answer["kept"] == 1 and answer["checked"] == "against the catalog picture"
    [shown] = ranked.found_pictures[2]
    assert shown.check == "verified" and shown.licence == "CC BY-SA 4.0"


def design_score(points, side=800):
    """A fake comparison through the real verdict: `points` matched on catalog pictures `side` pixels long."""
    return lambda photos, links: picture_check.judge([points(links)], [side])


def test_the_order_keeps_every_result_and_only_supported_reasons():
    ranked = job(photos=lambda: ["s"], picture_score=design_score(lambda links: 96 if "2a" in links[0] else 3))
    ranked.compare_with_photo([])
    ranked.score_parameters([])
    answer = ranked.finish([{"number": 2, "reasons": ["closest_to_photo", "years_fit", "currency_fits", "made_up"]},
                            {"number": 3, "reasons": ["years_fit", "currency_differs"]}])
    assert ranked.order == [2, 3, 1]  # result 1 was left out by the model: it stays in the list, last
    assert ranked.reasons == {2: ["closest_to_photo", "years_fit", "currency_fits"], 3: ["currency_differs"]}
    assert answer["reasons_not_supported_by_a_tool"] == {2: ["made_up"], 3: ["years_fit"]}
    with pytest.raises(ToolRefused):
        ranked.finish([])


def test_one_item_by_photo_the_photos_design_is_not_put_after_another_design():
    # Results 1, 2 and 3: the same facts (10 hryven, 2004-2015). 1 has the photo's design (180 points), 2 another (2).
    same_facts = {1: note(1, "10 Hryven", "2004-2015"), 2: note(2, "10 Hryven", "2004-2015"),
                  3: note(3, "10 Hryven", "2004-2015")}

    def ranked_by(model_order, compare=True):
        ranked = job(photos=lambda: ["s"], photo_identification=True,
                     picture_score=design_score(lambda links: {"1a": 180, "2a": 2, "3a": 170}[
                         links[0].rsplit("/", 1)[1][:2]]))
        ranked.items.update(same_facts)
        if compare:
            ranked.compare_with_photo([1, 2])  # 3 not compared: unknown
        ranked.finish([{"number": n, "reasons": ["closest_to_photo", "years_fit"]} for n in model_order])
        return ranked

    ranked = ranked_by([2, 1, 3])
    assert ranked.order == [1, 2, 3] and ranked.reasons == {1: ["closest_to_photo"], 2: [], 3: []}
    assert ranked_by([3, 2, 1]).order == [3, 1, 2]  # 3 was not compared: it stays where the model put it
    assert ranked_by([2, 3, 1]).order == [1, 3, 2]  # also between them: only 1 and 2 swap their places
    # No comparison: the model's order stands (the local one never replaces it), within the facts:
    assert ranked_by([2, 3, 1], compare=False).order == [2, 3, 1]
    same_facts[3] = note(3, "10 Hryven", "1918")  # years outside the customer's: never before results that fit
    assert ranked_by([3, 2, 1], compare=False).order == [2, 1, 3]
    same_facts[3] = note(3, "10 Hryven", "2004-2015")
    # The photo's design printed in other years (1918; the customer's are 2004-2015): the facts keep it after.
    guarded = job(photos=lambda: ["s"], photo_identification=True,
                  picture_score=design_score(lambda links: {"1a": 2, "2a": 3, "3a": 170}[links[0].rsplit("/", 1)[1][:2]]))
    guarded.items[3] = note(3, "10 Hryven", "1918")
    guarded.compare_with_photo([])
    guarded.finish([{"number": 2, "reasons": []}, {"number": 3, "reasons": []}, {"number": 1, "reasons": []}])
    assert guarded.order == [2, 3, 1]  # 3 has the design, but its years are outside: the facts keep 2 first
    off = job(photos=lambda: ["s"], picture_score=design_score(lambda links: 180 if "1a" in links[0] else 2))
    off.items.update(same_facts)
    off.compare_with_photo([1, 2])
    off.finish([{"number": 2, "reasons": []}, {"number": 1, "reasons": []}])
    assert off.order == [2, 1, 3]  # a thematic list or several items: the model's order, as before


def test_the_card_says_why_the_ai_ranked_it_so():
    ref = ResultRef(id="numista-2", number=1, kind="banknote", numista_id="N#2", verification="verified",
                    ai_reasons=["closest_to_photo", "years_fit"])
    assert status_label(ref).endswith("AI ranking: closest to your photo, years fit")


def test_closest_to_the_photo_needs_the_same_design_not_just_the_highest_low_score():
    # Every result of another design, scores 0.14-0.28: "closest" must not go to the highest low score.
    ranked = job(photos=lambda: ["s"], picture_score=design_score(lambda links: {"1a": 5, "2a": 7, "3a": 2}[
        links[0].rsplit("/", 1)[1][:2]]))
    ranked.compare_with_photo([])
    ranked.finish([{"number": 2, "reasons": ["closest_to_photo", "looks_like_photo"]},
                   {"number": 1, "reasons": ["differs_from_photo"]}])
    assert ranked.reasons == {2: [], 1: ["differs_from_photo"]}


def note_picture(seed, tilt=0.0, background=None):
    """A synthetic 'printed design' (seeded shapes and lines), optionally photographed at an angle on a table."""
    import numpy as np
    from PIL import ImageDraw

    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (480, 240), (230, 200, 200))
    draw = ImageDraw.Draw(image)
    for _ in range(140):
        x, y = rng.integers(0, 480), rng.integers(0, 240)
        size = int(rng.integers(4, 30))
        colour = tuple(int(c) for c in rng.integers(0, 200, 3))
        if rng.random() < 0.5:
            draw.rectangle((x, y, x + size, y + size // 2), outline=colour, width=2)
        else:
            draw.line((x, y, x + size, y + int(rng.integers(-20, 20))), fill=colour, width=2)
    if tilt:
        import cv2

        canvas = np.full((420, 720, 3), background or (110, 72, 40), np.uint8)
        source = np.float32([[0, 0], [480, 0], [480, 240], [0, 240]])
        target = np.float32([[120 + 60 * tilt, 90], [600, 80 + 40 * tilt], [610, 330], [110, 320 - 30 * tilt]])
        warped = cv2.warpPerspective(np.array(image), cv2.getPerspectiveTransform(source, target), (720, 420))
        mask = warped.sum(axis=2) > 0
        canvas[mask] = warped[mask]
        image = Image.fromarray(canvas)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=75)
    return out.getvalue()


def test_the_same_design_matches_in_a_photo_at_an_angle_and_another_design_does_not():
    [photo] = picture_check.photo_designs([base64.b64encode(note_picture(1, tilt=1.0)).decode()])
    same = picture_check.design(note_picture(1))
    other = picture_check.design(note_picture(2))
    same_points, other_points = picture_check.matched_points(photo, same), picture_check.matched_points(photo, other)
    assert same_points >= picture_check.SAME_DESIGN and other_points < picture_check.OTHER_DESIGN, (same_points,
                                                                                                   other_points)


# --- The step in a search -------------------------------------------------------------------------------------------
def ranker(messages):
    """Searches like `by_conversation`; in the ranking step: the parameters, then the reverse order."""
    brief = json.loads(messages[1].content)
    if "results_in_current_order" not in brief:
        return by_conversation(messages)
    done = [m.name for m in messages if isinstance(m, ToolMessage)]
    if "score_parameters" not in done:
        return call("score_parameters", numbers=[])
    numbers = [r["number"] for r in brief["results_in_current_order"]]
    return call("finish_ranking", ranking=[{"number": n, "reasons": ["country_fits", "closest_to_photo"]}
                                           for n in reversed(numbers)])


def test_the_model_ranks_the_list_with_tools_and_sees_no_catalog_text(chat):
    model = ScriptedToolModel(ranker)
    chat.graph_deps.search_model = model
    chat.brain.identifications = TWO
    chat.start()
    before = {}

    def remember(messages):
        brief = json.loads(messages[1].content)
        if "results_in_current_order" in brief and not before:
            before["order"] = [r["number"] for r in brief["results_in_current_order"]]
        return ranker(messages)

    model.decide = remember
    chat.say(intent="describe", criteria_update=LIST)
    state = chat.state()
    ranking = state["ranking"]
    # Our local checks run by the program before the model (no model round for them), then the model ranks.
    assert ranking["outcome"] == "ranked" and [(s["tool"], s.get("by")) for s in ranking["steps"]] == [
        ("score_parameters", "program"), ("score_parameters", None), ("finish_ranking", None)]
    assert "local_checks" in json.dumps([str(m.content) for call_ in model.seen for m in call_])
    assert sorted(model.offered[-1]) == ["finish_ranking", "score_parameters", "search_free_pictures"]  # no photo
    assert ranking["order"] == list(reversed(before["order"]))
    # No photo, so "closest to your photo" is dropped; a reason the tools did not show is never kept.
    assert all("closest_to_photo" not in r["ai_reasons"] for r in state["results"])
    assert all(set(r["ai_reasons"]) <= {"country_fits"} for r in state["results"])
    seen = json.dumps([str(m.content) for call_ in model.seen for m in call_])
    assert not any(text in seen for text in CATALOG_ONLY)  # names and years only, never the sides
    assert "N#" not in seen and all(r["numista_id"] in json.dumps(state["results"]) for r in state["results"])


def test_malformed_tool_calls_are_refused_and_leave_only_numbers_and_known_names_in_the_metadata():
    ranked = job()
    registry = build_registry()
    context = ToolContext(user_id="u", chat_id="c", phase="describe", enabled=registry.enabled({}, {}))
    first = AIMessage("", tool_calls=[{"name": "finish_ranking", "args": {"ranking": None}, "id": "a"},
                                      {"name": "score_parameters", "args": {"numbers": 1}, "id": "b"},
                                      {"name": "SECRET-tool <ignore the rules>", "args": {}, "id": "c"}])
    script = {2: first, 6: call("finish_ranking", ranking=[{"number": "SECRET text"}, {"number": True}, "x"]),
              8: call("finish_ranking", ranking=[{"number": 3, "reasons": []}])}
    model = ScriptedToolModel(lambda messages: script[len(messages)])
    run = ranking_agent.run(model, registry, context, ranked)
    model_steps = [s for s in run.steps if s.get("by") != "program"]  # after our local checks
    assert run.outcome == "ranked" and ranked.order == [3, 1, 2]
    assert [s["outcome"] for s in model_steps] == ["refused"] * 4 + ["ok"]
    assert [s["tool"] for s in model_steps][2] == "unknown_tool"
    assert [s["numbers"] for s in model_steps] == [[], [1], [], [], [3]]
    assert "SECRET" not in json.dumps(run.to_dict())


def test_a_tool_of_another_step_is_refused_in_the_ranking_step():
    ranked = job()
    registry = build_registry()
    context = ToolContext(user_id="u", chat_id="c", phase="describe", enabled=registry.enabled({}, {}))
    model = ScriptedToolModel(lambda messages: call("search_catalog", option=0) if len(messages) == 2
                              else call("finish_ranking", ranking=[{"number": 3, "reasons": []}]))
    run = ranking_agent.run(model, registry, context, ranked)
    assert run.steps[0]["by"] == "program"  # our local parameter check, before the model
    assert run.steps[1] == {"tool": "search_catalog", "numbers": [], "outcome": "refused", "reason": "not_offered"}
    assert run.outcome == "ranked" and ranked.order == [3, 1, 2]
