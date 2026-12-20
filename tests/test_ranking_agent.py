"""The ranking step: our model orders the shown results with tools (scripted fake model, offline)."""

import base64
import io
import json

from langchain_core.messages import ToolMessage
from PIL import Image

from app.agent import picture_check
from app.agent.render import status_label
from app.agent.schemas import Identification, ItemDetails, MatchInfo, Picture, ResultRef, SearchCriteria, SideDescription
from app.services import budget
from app.tools import build_registry, ranking_agent
from app.tools.ranking_agent import RankJob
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
CRITERIA = SearchCriteria(countries=["ua"], denomination="10 hryven", currency="hryvnia",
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


def test_the_photo_score_is_only_a_number_and_the_catalog_picture_is_not_returned():
    asked = []

    def score(photos, links):
        asked.append(links)
        return {"score": 0.81 if "2a" in links[0] else 0.4, "alike": "2a" in links[0]}

    ranked = job(photos=lambda: ["signature"], picture_score=score)
    answer = ranked.compare_with_photo([])
    assert [r["photo_similarity"] for r in answer["results"]] == [0.4, 0.81, 0.4]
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
    ranked = job(find_pictures=lambda queries: asked.append(queries) or files,
                 pictures_check=lambda found, numista: (found, f"{len(found)} of {len(found)} look alike"))
    turn = budget.TurnBudget()
    with budget.opened(turn):
        answer = ranked.search_free_pictures(2, ["10 hryvnia 2004", "Ukraine 10 hryven banknote", "P-119", "x"])
    assert asked == [["10 hryvnia 2004", "Ukraine 10 hryven banknote", "P-119"]]  # at most 3, counted
    assert turn.used["picture_queries"] == 3
    assert answer["kept"] == 1 and answer["checked"] == "against the catalog picture"
    [shown] = ranked.found_pictures[2]
    assert shown.check == "verified" and shown.licence == "CC BY-SA 4.0"


def test_the_order_keeps_every_result_and_only_supported_reasons():
    ranked = job(photos=lambda: ["s"], picture_score=lambda p, links: {"score": 0.8 if "2a" in links[0] else 0.3})
    ranked.compare_with_photo([])
    ranked.score_parameters([])
    answer = ranked.finish([{"number": 2, "reasons": ["closest_to_photo", "years_fit", "currency_fits", "made_up"]},
                            {"number": 3, "reasons": ["years_fit", "currency_differs"]}])
    assert ranked.order == [2, 3, 1]  # result 1 was left out by the model: it stays in the list, last
    assert ranked.reasons == {2: ["closest_to_photo", "years_fit", "currency_fits"], 3: ["currency_differs"]}
    assert answer["reasons_not_supported_by_a_tool"] == {2: ["made_up"], 3: ["years_fit"]}
    with pytest.raises(ToolRefused):
        ranked.finish([])


def test_the_card_says_why_the_ai_ranked_it_so():
    ref = ResultRef(id="numista-2", number=1, kind="banknote", numista_id="N#2", verification="verified",
                    ai_reasons=["closest_to_photo", "years_fit"])
    assert status_label(ref).endswith("AI ranking: closest to your photo, years fit")


def test_photo_similarity_is_high_for_the_same_picture_and_lower_for_another():
    def jpeg(colour, stripes):
        image = Image.new("RGB", (160, 80), colour)
        for x in range(0, 160, stripes):
            image.paste((0, 0, 0), (x, 0, x + 4, 80))
        out = io.BytesIO()
        image.save(out, "JPEG")
        return out.getvalue()

    red = picture_check.photo_signatures([base64.b64encode(jpeg((220, 60, 80), 20)).decode()])
    same = picture_check.signature(jpeg((220, 60, 80), 20))
    other = picture_check.signature(jpeg((40, 90, 220), 37))
    assert picture_check.similarity(red, same) > 0.9 > picture_check.similarity(red, other)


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
            before["order"] = [r["numista"] for r in brief["results_in_current_order"]]
        return ranker(messages)

    model.decide = remember
    chat.say(intent="describe", criteria_update=LIST)
    state = chat.state()
    ranking = state["ranking"]
    assert ranking["outcome"] == "ranked" and [s["tool"] for s in ranking["steps"]] == ["score_parameters",
                                                                                         "finish_ranking"]
    assert sorted(model.offered[-1]) == ["finish_ranking", "score_parameters", "search_free_pictures"]  # no photo
    shown = [r["numista_id"] for r in state["results"]][:len(before["order"])]
    assert shown == list(reversed(before["order"]))
    # No photo, so "closest to your photo" is dropped; a reason the tools did not show is never kept.
    assert all("closest_to_photo" not in r["ai_reasons"] for r in state["results"])
    assert all(set(r["ai_reasons"]) <= {"country_fits"} for r in state["results"])
    seen = json.dumps([str(m.content) for call_ in model.seen for m in call_])
    assert not any(text in seen for text in CATALOG_ONLY)  # names and years only, never the sides


def test_a_tool_of_another_step_is_refused_in_the_ranking_step():
    ranked = job()
    registry = build_registry()
    context = ToolContext(user_id="u", chat_id="c", phase="describe", enabled=registry.enabled({}, {}))
    model = ScriptedToolModel(lambda messages: call("search_catalog", option=0) if len(messages) == 2
                              else call("finish_ranking", ranking=[{"number": 3, "reasons": []}]))
    run = ranking_agent.run(model, registry, context, ranked)
    assert run.steps[0] == {"tool": "search_catalog", "numbers": [], "outcome": "refused"}
    assert run.outcome == "ranked" and ranked.order == [3, 1, 2]
