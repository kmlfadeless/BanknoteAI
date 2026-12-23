"""Photos and words sent together: one search from both. The customer's words count where the two disagree, the photo adds
what the words leave out, and whatever is left out is said. Offline: scripted readings and analyses."""

import io

import pytest

from app.agent import evidence, replies, vision
from app.agent.schemas import CriteriaUpdate
from app.agent.vision import PhotoReading
from app.tools import build_registry
from app.tools.settings import InMemoryToolSettings, ToolSettings
from tests.test_chats import client  # noqa: F401 (a fixture)
from tests.test_graph import texts
from tests.test_photos import BLURRED, FIFTY, FRONT, FakeAnalyzer, photo


TWENTY = {"place": "Demo Republic", "denomination": "20 dollars", "year_from": 2003, "year_to": 2003}


def send(chat, text="a note", photos=("red",), **analysis):
    if analysis:
        chat.brain.queue(**analysis)
    return chat.service.submit_photos("user-1", chat.id, [photo(color) for color in photos], text)


@pytest.fixture
def asked(chat):
    """The item is asked for: nothing sent yet. A photo that is neither red nor blue is blurred."""
    chat.service.tool_settings = ToolSettings(build_registry(), InMemoryToolSettings(),
                                              {"catalog": "demo", "image_recognition": True})
    chat.service.image_analyzer = FakeAnalyzer(red=FRONT, blue=FIFTY, white=BLURRED)
    chat.start(era="unknown")
    return chat


def test_the_first_question_asks_for_photos_words_or_both_and_takes_each(asked):
    question = asked.service.history(asked.id)[-1]["text"]
    assert question == replies.ASK_PHOTOS_OR_DESCRIPTION.format(kind="banknote") and "or do both" in question
    assert asked.state()["phase"] == "describe"
    assert send(asked, "")["phase"] == "results"  # photos alone, without a choice before


def test_photos_and_words_make_one_search(asked):
    reply = send(asked, "it has a watermark, from my grandfather", intent="describe",
                 criteria_update={"other": ["watermark"]})
    state = asked.state()
    assert reply["phase"] == "results" and state["results"][0]["numista_id"] == "N#D2"
    assert state["criteria"]["denomination"] == "20 dollars" and state["criteria"]["year_from"] == 2003  # the photo's
    assert "watermark" in state["criteria"]["other"]  # the customer's
    assert asked.brain.identify_calls == 0 and state["method"] == "photo"
    # Both are kept in the chat, as two messages: our reading of the photo, then the customer's own words.
    mine = [m["text"] for m in asked.service.history(asked.id) if m["role"] == "user"][-2:]
    assert mine[0].startswith("Photo 1 (front): 20 dollars") and mine[1].startswith("it has a watermark")
    assert reply["user_text"] == mine[0]


def test_the_words_are_read_without_the_photos_reading(asked):
    """Else the model would take what the photo shows for something the customer said."""
    send(asked, "it has a watermark", intent="describe", criteria_update={"other": ["watermark"]})
    assert "it has a watermark" in asked.brain.seen
    assert not any(s.startswith("Photo 1") for s in asked.brain.seen)


def test_a_photo_of_another_item_than_described_is_left_out_and_said(asked):
    reply = send(asked, "50 dollars", intent="describe", criteria_update={"place": "Demo Republic",
                                                                         "denomination": "50 dollars"})
    state = asked.state()
    assert texts(reply)[0] == replies.PHOTO_DISAGREES.format(seen=FRONT.title)
    assert state["criteria"]["denomination"] == "50 dollars" and state["criteria"]["year_from"] is None
    assert not state["criteria"]["sides"]  # nothing of the other item
    assert not state["photo_hypotheses"] and not state.get("identifications")
    assert reply["phase"] != "await_photos" and len(texts(reply)) > 1  # and the dialogue goes on with the words


def test_of_two_photos_the_one_that_fits_the_words_is_searched(asked):
    reply = send(asked, "the 50", ("red", "blue"), intent="describe", criteria_update={"denomination": "50"})
    assert replies.PHOTO_DISAGREES.format(seen=FRONT.title) in texts(reply)[0]
    assert asked.state()["criteria"]["denomination"] == "50 dollars"  # with the unit the photo shows
    assert [i["denomination"] for i in asked.state()["identifications"]] == ["50 dollars"]


def test_other_years_than_the_photo_shows_are_said_and_the_customers_count(asked):
    reply = send(asked, "it is from 1995", intent="describe", criteria_update={"year_from": 1995, "year_to": 1995})
    assert texts(reply)[0] == replies.PHOTO_YEARS_DISAGREE.format(seen="2003", said="1995")
    criteria = asked.state()["criteria"]
    assert (criteria["year_from"], criteria["denomination"]) == (1995, "20 dollars")


@pytest.mark.parametrize("text, analysis", [
    ("зелёная банкнота", {}), ("ein Geldschein", {"intent": "not_english"}), ("nice weather", {"intent": "off_topic"})])
def test_words_that_cannot_be_used_do_not_lose_the_photo(asked, text, analysis):
    reply = send(asked, text, **analysis)
    assert reply["phase"] == "results" and texts(reply)[0] == replies.TEXT_LEFT_OUT
    assert asked.state()["results"][0]["numista_id"] == "N#D2"


def test_a_failed_reading_of_the_words_does_not_lose_the_photo(asked, monkeypatch):
    monkeypatch.setattr(asked.brain, "analyze", lambda *args, **kwargs: None)
    reply = send(asked, "twenty dollars")
    assert reply["phase"] == "results" and texts(reply)[0] == replies.TEXT_LEFT_OUT


def test_a_question_with_the_photo_is_no_misunderstanding(asked):
    reply = send(asked, "What is this?", intent="question")
    assert reply["phase"] == "results" and replies.TEXT_LEFT_OUT not in texts(reply)


def test_an_unreadable_photo_does_not_lose_the_words(asked):
    reply = send(asked, "20 dollars, Demo Republic", ("black",), intent="describe",
                 criteria_update=TWENTY)
    assert texts(reply)[0] == replies.PHOTOS_LEFT_OUT.format(reasons="the photo is blurred")
    assert reply["phase"] == "results" and asked.state()["method"] == "description"


def test_neither_usable_asks_again_and_words_alone_answer(asked):
    reply = send(asked, "nice weather", ("black",), intent="off_topic")
    assert reply["phase"] == "await_photos" and "blurred" in texts(reply)[0]
    reply = asked.say("20 dollars of the Demo Republic", intent="describe",
                      criteria_update=TWENTY)
    assert reply["phase"] == "results"  # words instead of the photo that was asked for


def test_a_defect_mentioned_with_a_photo_gets_its_notice(asked):
    reply = send(asked, "it is misprinted", intent="describe", mentions_defect=True)
    assert texts(reply)[0] == replies.DEFECT_NOTICE and reply["phase"] == "results"


def test_a_photo_can_follow_a_description(asked):
    reply = asked.say("from the Demo Republic", intent="describe", criteria_update={"place": "Demo Republic"})
    asked.service._graph.update_state({"configurable": {"thread_id": asked.id}}, {"phase": "describe"})
    reply = send(asked, "")
    assert reply["phase"] == "results" and asked.state()["criteria"]["denomination"] == "20 dollars"


def test_the_next_message_starts_without_the_photos(asked):
    send(asked, "it has a watermark", intent="describe", criteria_update={"other": ["watermark"]})
    state = asked.state()
    assert not state["photo_readings"] and not state["photo_text"] and not state["photo_hypotheses"]


def test_the_form_takes_the_words_next_to_the_photos(asked, client):
    asked.brain.queue(intent="describe", criteria_update={"other": ["watermark"]})
    answer = client.post(f"/api/chat/{asked.id}/photo", data={
        "photos": [(io.BytesIO(photo("red")), "front.jpg")], "text": " it has a watermark "})
    assert answer.status_code == 200 and answer.get_json()["phase"] == "results"
    assert "it has a watermark" in asked.brain.seen


# --- One set of facts from both ---------------------------------------------------------------------------------------
def seen(country="Russia", value="1 ruble", year=1961):
    return vision.identification([PhotoReading(shows_item=True, kind="banknote", country=country, denomination=value,
                                               year_from=year, title=f"{value}, {country}")])


@pytest.mark.parametrize("said, country, contradicts", [
    ({"place": "Ukraine"}, "Russia", True),
    ({"place": "Russia"}, "Soviet Union", False),  # a predecessor: people say "Russian"
    ({"place": "Ukraine", "uncertain_fields": ["country"]}, "Russia", False),
    ({"not_place": "Russia"}, "Russia", True),
    ({"denomination": "5 rubles"}, "Russia", True),
    ({"denomination": "5 rubles", "uncertain_fields": ["denomination"]}, "Russia", False),
    ({"denomination": "1"}, "Russia", False), ({"place": "Europe"}, "Russia", False), ({}, "Russia", False)])
def test_when_words_and_photo_mean_two_items(said, country, contradicts):
    assert evidence.contradicts(CriteriaUpdate(**said), seen(country)) is contradicts


@pytest.mark.parametrize("said, photo_says, expected", [
    ({"place": "Russia"}, {"place": "Soviet Union"}, {"place": "Soviet Union"}),  # the issuer is on the item
    ({"place": "Soviet Union"}, {"place": "Russia"}, {"place": "Soviet Union"}),
    ({"denomination": "1"}, {"denomination": "1 ruble"}, {"denomination": "1 ruble"}),
    ({"year_from": 1960, "year_to": 1969}, {"year_from": 1961}, {"year_from": 1961}),
    ({"year_from": 1950, "year_to": 1950}, {"year_from": 1961}, {"year_from": 1950, "year_to": 1950}),
    ({"era": "old"}, {"year_from": 1961}, {"year_from": 1961, "era": None}),
    ({"unknown_fields": ["period", "country"]}, {"year_from": 1961}, {"year_from": 1961,
                                                                     "unknown_fields": ["country"]}),
    ({"place": "Ukraine", "uncertain_fields": ["country"]}, {"place": "Russia"}, {"place": "Russia",
                                                                                 "uncertain_fields": []})])
def test_one_set_of_facts(said, photo_says, expected):
    both = evidence.with_photo(CriteriaUpdate(**said), CriteriaUpdate(**photo_says))
    assert {name: getattr(both, name) for name in expected} == expected


@pytest.mark.parametrize("said, country, overruled", [
    ({"place": "Soviet Union"}, "Russia", True), ({"place": "Russia"}, "Soviet Union", False),
    ({"year_from": 1950, "year_to": 1950}, "Russia", True), ({"place": "Russia"}, "Russia", False)])
def test_a_corrected_country_or_year_drops_our_hypothesis(said, country, overruled):
    assert evidence.overruled(CriteriaUpdate(**said), seen(country)) is overruled
