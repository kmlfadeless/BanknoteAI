"""Photos and words sent together: one search from both. The photo adds what the words leave out; where the two contradict
each other and the customer is not unsure, the customer is asked which is right; whatever is left out is said. Offline: scripted readings and analyses."""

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


FIFTY_SAID = {"denomination": "50 dollars"}


def contradiction(chat, **said):
    """A photo of the 20 dollars 2003 of the Demo Republic with words that say something else."""
    return send(chat, "I wrote this", intent="describe", criteria_update=said or FIFTY_SAID)


def answer(chat, text, **analysis):
    if analysis:
        chat.brain.queue(**analysis)
    return chat.service.send("user-1", chat.id, text)


@pytest.mark.parametrize("said, line", [
    (FIFTY_SAID, "**Face value:** 20 dollars in the photo, 50 dollars in your description"),
    ({"denomination": "20", "currency": "hryvnia"}, "**Currency:** Demo Dollar in the photo, hryvnia in your description"),
    ({"currency": "hryvnia"}, "**Currency:** Demo Dollar in the photo, hryvnia in your description"),
    ({"denomination": "50", "currency": "hryvnia"}, "**Face value:** 20 dollars in the photo, 50 hryvnia in your description"),
    ({"year_from": 1995, "year_to": 1995}, "**Year:** 2003 in the photo, 1995 in your description"),
    ({"place": "Germany"}, "**Country:** Soviet Union in the photo, Germany in your description"),
    ({"not_place": "Soviet Union"}, "**Country:** Soviet Union in the photo, not Soviet Union in your description")])
def test_a_contradiction_is_asked_about_and_nothing_is_searched(asked, said, line):
    place = "Soviet Union" if "place" in line or "Country" in line else "Demo Republic"
    asked.service.image_analyzer = FakeAnalyzer(red=FRONT.model_copy(update={"country": place}))
    before = asked.state()["criteria"]
    reply = contradiction(asked, **said)
    assert line in texts(reply)[0] and "Which is right" in texts(reply)[0] and len(texts(reply)) == 1
    state = asked.state()
    assert reply["phase"] == "describe" and reply["photo_question"] is True
    assert state["criteria"] == before and not state.get("results") and asked.brain.identify_calls == 0
    assert asked.service.view(asked.id)["photo_question"] is True  # also after a reload


def test_several_contradictions_are_one_question(asked):
    text = texts(contradiction(asked, denomination="50 dollars", year_from=1995))[0]
    assert "Face value" in text and "Year" in text and text.count("Which is right") == 1


def test_the_photo_is_right(asked):
    contradiction(asked, denomination="50 dollars", other=["watermark"])
    reply = answer(asked, evidence.PHOTO_RIGHT)  # nothing queued: no model call reads it
    state = asked.state()
    assert reply["phase"] == "results" and state["results"][0]["numista_id"] == "N#D2" and not reply["photo_question"]
    assert state["criteria"]["denomination"] == "20 dollars" and state["criteria"]["other"] == ["watermark"]
    assert state["method"] == "photo" and not state["photo_conflict"] and asked.brain.identify_calls == 0


def test_the_description_is_right(asked):
    contradiction(asked, place="Demo Republic", denomination="50 dollars", year_from=2010, year_to=2010)
    reply = answer(asked, evidence.WORDS_RIGHT)
    state = asked.state()
    assert texts(reply)[0] == replies.PHOTO_LEFT_OUT.format(seen=FRONT.title) and reply["phase"] == "results"
    criteria = state["criteria"]
    assert (criteria["denomination"], criteria["year_from"], criteria["sides"]) == ("50 dollars", 2010, [])
    assert state["photo_left_out"] and state["method"] == "description" and not state["photo_conflict"]
    assert asked.brain.identify_calls == 1 and "Photo 1" not in asked.brain.last_description
    assert evidence.WORDS_RIGHT not in asked.brain.last_description


def test_the_description_is_right_about_the_year_only(asked):
    contradiction(asked, year_from=1995, year_to=1995)
    reply = answer(asked, evidence.WORDS_RIGHT)
    assert texts(reply)[0] == replies.PHOTO_YEARS_LEFT_OUT.format(seen="2003")
    criteria = asked.state()["criteria"]
    assert (criteria["year_from"], criteria["denomination"]) == (1995, "20 dollars")  # the rest of the photo stays


@pytest.mark.parametrize("said, value, photo_used", [("50 dollars", "50 dollars", False),
                                                     ("20 dollars", "20 dollars", True),
                                                     ("100 dollars", "100 dollars", False)])  # neither was right
def test_the_details_themselves_are_an_answer(asked, said, value, photo_used):
    contradiction(asked)
    reply = answer(asked, f"it is {said}", intent="correct", criteria_update={"denomination": said})
    state = asked.state()
    assert not reply["photo_question"] and state["criteria"]["denomination"] == value
    assert (state["method"] == "photo") is photo_used and state["photo_left_out"] is not photo_used


@pytest.mark.parametrize("text, analysis", [
    ("I don't know", {}), ("no way to tell", {"intent": "refine", "criteria_update": {"answers_last_question": "unknown"}})])
def test_a_customer_who_does_not_know_gets_the_photos_facts(asked, text, analysis):
    contradiction(asked)
    assert answer(asked, text, **analysis)["phase"] == "results"
    assert asked.state()["criteria"]["denomination"] == "20 dollars"


def test_an_answer_to_one_of_two_contradictions_leaves_the_other_open(asked):
    contradiction(asked, denomination="50 dollars", year_from=1995, year_to=1995)
    reply = answer(asked, "20 is right", intent="correct", criteria_update={"denomination": "20 dollars"})
    assert reply["photo_question"] and "Year" in texts(reply)[0] and "Face value" not in texts(reply)[0]
    answer(asked, evidence.PHOTO_RIGHT)
    criteria = asked.state()["criteria"]
    assert (criteria["denomination"], criteria["year_from"]) == ("20 dollars", 2003)


def money(chat):
    criteria = chat.state()["criteria"]
    return criteria["denomination"], criteria["currency"]


def test_a_currency_the_photo_does_not_show_can_be_settled_either_way(asked):
    contradiction(asked, currency="hryvnia")
    answer(asked, evidence.PHOTO_RIGHT)
    assert money(asked) == ("20 dollars", "Demo Dollar") and asked.state()["method"] == "photo"


def test_a_currency_no_table_of_ours_knows_is_not_mixed_with_the_photos(asked):
    reply = contradiction(asked, denomination="20 pengő", currency="pengő")
    assert "**Currency:** Demo Dollar in the photo, pengő in your description" in texts(reply)[0]
    asked.service.image_analyzer = FakeAnalyzer(blue=FIFTY.model_copy(update={"denomination": "20 pengo", "currency": None}))
    assert not send(asked, "", ("blue",))["photo_question"]  # another spelling of the same name


def test_the_customers_currency_leaves_the_whole_photo_out(asked):
    contradiction(asked, currency="hryvnia")
    reply = answer(asked, evidence.WORDS_RIGHT)
    assert texts(reply)[0] == replies.PHOTO_LEFT_OUT.format(seen=FRONT.title) and money(asked) == (None, "hryvnia")


def test_a_currency_said_before_the_photo_is_compared_and_replaced(asked):
    asked.say("it is hryvnia from Ukraine", intent="describe", criteria_update={"place": "Ukraine", "currency": "hryvnia"})
    asked.service.image_analyzer = FakeAnalyzer(red=FRONT.model_copy(update={"currency": None}))
    asked.service._graph.update_state({"configurable": {"thread_id": asked.id}}, {"phase": "describe"})
    reply = send(asked, "here it is", intent="describe", criteria_update={"other": ["green"]})
    assert reply["photo_question"] and "**Currency:** dollars in the photo, hryvnia in your" in texts(reply)[0]
    answer(asked, evidence.PHOTO_RIGHT)
    assert money(asked)[0] == "20 dollars" and "hryvnia" not in str(asked.state()["criteria"])


@pytest.mark.parametrize("said, question", [
    ({"denomination": "50", "currency": "hryvnia", "uncertain_fields": ["denomination"]}, "Currency"),
    ({"denomination": "50 hryvnia", "uncertain_fields": ["currency"]}, "Face value"),
    ({"denomination": "20 hryvnia", "uncertain_fields": ["currency"]}, None),
    ({"denomination": "50", "currency": "dollars", "uncertain_fields": ["denomination"]}, None)])
def test_an_unsure_amount_or_currency_does_not_make_the_other_unsure(asked, said, question):
    reply = contradiction(asked, **said)
    assert reply["photo_question"] is bool(question)
    if question:
        assert question in texts(reply)[0] and texts(reply)[0].count(" in the photo") == 1
        answer(asked, evidence.PHOTO_RIGHT)
    amount, currency = money(asked)
    assert amount == "20 dollars" and "hryvnia" not in currency


def test_an_unsure_currency_from_an_earlier_message_gives_way_to_the_photo(asked):
    asked.say("maybe hryvnia", intent="describe", criteria_update={"currency": "hryvnia", "uncertain_fields": ["currency"]})
    asked.service._graph.update_state({"configurable": {"thread_id": asked.id}}, {"phase": "describe"})
    reply = send(asked, "it is green", intent="describe", criteria_update={"other": ["green"]})
    assert not reply["photo_question"] and money(asked) == ("20 dollars", "Demo Dollar")


# --- Several contradictions, settled one after another ----------------------------------------------------------------
BOTH = {"denomination": "50 dollars", "year_from": 1995, "year_to": 1995}


def test_a_year_the_customer_confirmed_is_not_asked_about_again(asked):
    contradiction(asked, **BOTH)
    reply = answer(asked, "1995 is right", intent="correct", criteria_update={"year_from": 1995, "year_to": 1995})
    assert reply["photo_question"] and "Face value" in texts(reply)[0] and "Year" not in texts(reply)[0]
    reply = answer(asked, evidence.PHOTO_RIGHT)
    criteria = asked.state()["criteria"]
    assert not reply["photo_question"] and texts(reply)[0] == replies.PHOTO_YEARS_LEFT_OUT.format(seen="2003")
    assert (criteria["denomination"], criteria["year_from"], criteria["year_to"]) == ("20 dollars", 1995, 1995)


def test_what_is_settled_stays_settled_over_more_messages_and_a_new_photo(asked):
    contradiction(asked, **BOTH)
    answer(asked, "1995 is right", intent="correct", criteria_update={"year_from": 1995, "year_to": 1995})
    reply = answer(asked, "it is green", intent="refine", criteria_update={"other": ["green"]})
    assert "Face value" in texts(reply)[0] and "Year" not in texts(reply)[0]
    reply = send(asked, "", ("red",))  # the photo once more: still only the open question
    assert reply["photo_question"] and "Year" not in texts(reply)[0]
    reply = answer(asked, "20 dollars", intent="correct", criteria_update={"denomination": "20 dollars"})
    assert not reply["photo_question"] and asked.state()["criteria"]["year_from"] == 1995


def test_the_customer_may_still_change_what_they_settled(asked):
    contradiction(asked, **BOTH)
    answer(asked, "1995 is right", intent="correct", criteria_update={"year_from": 1995, "year_to": 1995})
    answer(asked, "no, 1996", intent="correct", criteria_update={"year_from": 1996, "year_to": 1996})
    answer(asked, evidence.PHOTO_RIGHT)
    assert asked.state()["criteria"]["year_from"] == 1996


def test_the_amount_settled_first_leaves_the_currency_open(asked):
    contradiction(asked, denomination="50 hryvnia")
    reply = answer(asked, "20 is right", intent="correct", criteria_update={"denomination": "20"})
    assert reply["photo_question"] and "**Currency:** Demo Dollar in the photo, hryvnia" in texts(reply)[0]
    answer(asked, evidence.PHOTO_RIGHT)
    assert money(asked) == ("20 dollars", "Demo Dollar")


def test_a_detail_that_answers_nothing_is_kept_and_the_question_stays(asked):
    contradiction(asked)
    reply = answer(asked, "it is green", intent="refine", criteria_update={"other": ["green"]})
    assert reply["photo_question"] and "Face value" in texts(reply)[0]
    answer(asked, evidence.PHOTO_RIGHT)
    assert asked.state()["criteria"]["other"] == ["green"]


def test_a_question_in_between_leaves_the_contradiction_open(asked):
    contradiction(asked)
    assert texts(answer(asked, "Why do you ask?", intent="question")) == ["qa answer"]
    assert asked.service.view(asked.id)["photo_question"]


def test_a_better_photo_can_settle_it(asked):
    contradiction(asked)
    reply = send(asked, "", ("blue",))  # the 50 dollars after all
    assert reply["phase"] == "results" and asked.state()["criteria"]["denomination"] == "50 dollars"
    assert not asked.state()["photo_conflict"]


def test_an_unreadable_photo_with_the_answer_does_not_lose_the_first_one(asked):
    contradiction(asked)
    reply = send(asked, "it is 20", ("black",), intent="correct", criteria_update={"denomination": "20 dollars"})
    assert reply["phase"] == "results" and asked.state()["criteria"]["year_from"] == 2003


def test_a_later_photo_is_compared_with_the_words_before(asked):
    asked.say("50 dollars", intent="describe", criteria_update=FIFTY_SAID)
    reply = send(asked, "")
    assert reply["photo_question"] and "50 dollars in your description" in texts(reply)[0]
    answer(asked, evidence.PHOTO_RIGHT)
    assert asked.state()["criteria"]["denomination"] == "20 dollars"


# A clear front without a year was read with "low" confidence by the real model: the photo was dropped without a word.
LOW = FRONT.model_copy(update={"confidence": "low", "year_from": 2004, "year_to": 2015})


@pytest.mark.parametrize("said, line", [
    (FIFTY_SAID, "Face value"), ({"currency": "hryvnia"}, "Currency"), ({"place": "Germany"}, "Country"),
    ({"year_from": 1995, "year_to": 1995}, "Year")])
def test_a_photo_read_with_low_confidence_is_asked_about_too(asked, said, line):
    asked.service.image_analyzer = FakeAnalyzer(red=LOW.model_copy(update={"country": "Soviet Union"}))
    reply = contradiction(asked, **said)
    assert reply["photo_question"] and f"**{line}:**" in texts(reply)[0] and not asked.state().get("results")


@pytest.mark.parametrize("text, value, left_out", [
    (evidence.PHOTO_RIGHT, "20 dollars", False), (evidence.WORDS_RIGHT, "50 dollars", True)])
def test_the_answer_about_a_photo_of_low_confidence_counts(asked, text, value, left_out):
    asked.service.image_analyzer = FakeAnalyzer(red=LOW)
    contradiction(asked)
    answer(asked, text)
    assert asked.state()["criteria"]["denomination"] == value and asked.state()["photo_left_out"] is left_out


# --- The customer is unsure: no question, the photo settles it -----------------------------------------------------------


@pytest.mark.parametrize("text, said", [
    ("maybe 50", {**FIFTY_SAID, "uncertain_fields": ["denomination"]}),
    ("probably from Germany", {"place": "Germany"})])  # a hedge the reading left out
def test_an_unsure_customer_is_not_asked(asked, text, said):
    asked.service.image_analyzer = FakeAnalyzer(red=FRONT.model_copy(update={"country": "Soviet Union"}))
    reply = send(asked, text, intent="describe", criteria_update=said)
    assert not reply["photo_question"]
    criteria = asked.state()["criteria"]
    assert criteria["denomination"] == "20 dollars" and criteria["countries"] == ["soviet_union"]


def test_of_two_photos_the_one_that_fits_the_words_is_searched(asked):
    reply = send(asked, "the 50", ("red", "blue"), intent="describe", criteria_update={"denomination": "50"})
    assert replies.PHOTO_LEFT_OUT.format(seen=FRONT.title) in texts(reply)[0]
    assert asked.state()["criteria"]["denomination"] == "50 dollars"  # with the unit the photo shows
    assert [i["denomination"] for i in asked.state()["identifications"]] == ["50 dollars"]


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
def shown(place="Russia", denomination="1 ruble", year_from=1961):
    return CriteriaUpdate(place=place, denomination=denomination, year_from=year_from)


@pytest.mark.parametrize("said, country, fields", [
    ({"place": "Ukraine"}, "Russia", ["country"]),
    ({"place": "Russia"}, "Soviet Union", []),  # a predecessor: people say "Russian"
    ({"place": "Soviet Union"}, "Russia", ["country"]),
    ({"place": "Germany"}, "Soviet Union", ["country"]),
    ({"place": "Ukraine", "uncertain_fields": ["country"]}, "Russia", []),
    ({"not_place": "Russia"}, "Russia", ["country"]),
    ({"denomination": "5 rubles"}, "Russia", ["denomination"]),
    ({"denomination": "1", "currency": "hryvnia"}, "Russia", ["currency"]), ({"currency": "hryvnia"}, "Russia", ["currency"]),
    ({"denomination": "5 hryvnia"}, "Russia", ["denomination", "currency"]), ({"currency": "złotych"}, "Russia", ["currency"]),
    # Amount and currency are two facts: each may be unsure without the other.
    ({"denomination": "5", "currency": "hryvnia", "uncertain_fields": ["denomination"]}, "Russia", ["currency"]),
    ({"denomination": "5 hryvnia", "uncertain_fields": ["currency"]}, "Russia", ["denomination"]),
    ({"denomination": "1 hryvnia", "uncertain_fields": ["currency"]}, "Russia", []),
    ({"denomination": "5 hryvnia", "uncertain_fields": ["denomination"]}, "Russia", []),  # nothing says the unit is sure
    ({"currency": "hryvnia", "uncertain_fields": ["currency"]}, "Russia", []),
    ({"currency": "hryvnia", "unknown_fields": ["currency"]}, "Russia", []),
    # The same money, a part of it, or a name we do not know: no contradiction.
    ({"currency": "RUB"}, "Russia", []), ({"currency": "Soviet roubles"}, "Russia", []), ({"currency": "kopeks"}, "Russia", []),
    ({"currency": "old money"}, "Russia", []), ({"currency": "Russian"}, "Russia", []), ({"currency": "рубли"}, "Russia", []),
    # Not in any table of ours: compared by the spelling.
    ({"denomination": "1 pengő"}, "Russia", ["currency"]), ({"currency": "Austrian kreutzers"}, "Russia", []),  # a part of one
    ({"currency": "Ethiopian birr"}, "Russia", ["currency"]),
    ({"denomination": "5 rubles", "uncertain_fields": ["denomination"]}, "Russia", []),
    ({"denomination": "1"}, "Russia", []), ({"place": "Europe"}, "Russia", []), ({}, "Russia", []),
    ({"year_from": 1950, "year_to": 1959}, "Russia", ["period"]), ({"year_from": 1960, "year_to": 1969}, "Russia", []),
    ({"year_from": 1950, "unknown_fields": ["period"]}, "Russia", []),
    ({"place": "Ukraine", "denomination": "5", "year_from": 1950}, "Russia", ["country", "denomination", "period"])])
def test_what_words_and_photo_dispute(said, country, fields):
    assert evidence.disputes(CriteriaUpdate(**said), shown(country)) == fields


@pytest.mark.parametrize("said, more, expected", [
    ({"denomination": "50 rubles", "place": "Russia"}, {"denomination": "20"}, {"denomination": "20", "place": "Russia"}),
    ({"denomination": "50 rubles"}, {"currency": "hryvnia"}, {"denomination": "50", "currency": "hryvnia"}),
    ({"denomination": "50 rubles"}, {"denomination": "20"}, {"denomination": "20", "currency": "rubles"}),
    ({"denomination": "50", "currency": "rubles"}, {"denomination": "20 hryvnia"}, {"denomination": "20 hryvnia",
                                                                                    "currency": None}),
    ({"denomination": "50", "currency": "rubles", "uncertain_fields": ["denomination", "currency"]}, {"currency": "hryvnia"},
     {"denomination": "50", "currency": "hryvnia", "uncertain_fields": ["denomination"]}),
    ({"place": "Russia"}, {"not_place": "Russia"}, {"place": None, "not_place": "Russia"}),
    ({"other": ["old"]}, {"other": ["green"]}, {"other": ["old", "green"]}),
    ({"year_from": 1950, "uncertain_fields": ["period"]}, {"year_from": 1961}, {"year_from": 1961,
                                                                               "uncertain_fields": []})])
def test_a_later_message_replaces_what_it_states_again(said, more, expected):
    words = evidence.later(CriteriaUpdate(**said), CriteriaUpdate(**more))
    assert {name: getattr(words, name) for name in expected} == expected


@pytest.mark.parametrize("text, source", [
    (evidence.PHOTO_RIGHT, "photo"), ("photo", "photo"), ("Trust the picture.", "photo"), ("The photos are correct", "photo"),
    (evidence.WORDS_RIGHT, "words"), ("I’m right", "words"), ("the photo is blurred", None), ("20 dollars", None),
    ("the photo is right, but the year is 1995", None)])
def test_short_answers_are_understood_without_a_model(text, source):
    assert evidence.chosen_source(text) == source


@pytest.mark.parametrize("said, photo_says, expected", [
    ({"place": "Russia"}, {"place": "Soviet Union"}, {"place": "Soviet Union"}),  # the issuer is on the item
    ({"place": "Soviet Union"}, {"place": "Russia"}, {"place": "Soviet Union"}),
    ({"place": "Ukraine or Russia"}, {"place": "Russia"}, {"place": "Russia"}),
    ({"place": "Europe"}, {"place": "Russia"}, {"place": "Russia"}),
    ({"denomination": "1"}, {"denomination": "1 ruble"}, {"denomination": "1 ruble"}),
    ({"denomination": "1 hryvnia", "uncertain_fields": ["currency"]}, {"denomination": "1 ruble"},
     {"denomination": "1 ruble", "currency": "ruble", "uncertain_fields": []}),
    ({"denomination": "1", "currency": "hryvnia", "uncertain_fields": ["currency"]}, {"currency": "ruble"},
     {"denomination": "1", "currency": "ruble", "uncertain_fields": []}),
    ({"denomination": "5", "currency": "ruble", "uncertain_fields": ["denomination"]}, {"denomination": "1 ruble"},
     {"denomination": "1 ruble", "currency": "ruble", "uncertain_fields": []}),
    ({"currency": "hryvnia", "uncertain_fields": ["currency"]}, {"denomination": "1"},
     {"denomination": "1", "currency": "hryvnia", "uncertain_fields": ["currency"]}),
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


@pytest.mark.parametrize("said, country, stands", [
    ({"place": "Soviet Union"}, "Russia", False), ({"place": "Russia"}, "Soviet Union", True),
    ({"year_from": 1950, "year_to": 1950}, "Russia", False), ({"place": "Russia"}, "Russia", True)])
def test_a_corrected_country_or_year_drops_our_hypothesis(said, country, stands):
    one = vision.identification([PhotoReading(shows_item=True, kind="banknote", country=country, year_from=1961)])
    assert evidence.stands(CriteriaUpdate(**said), one) is stands
