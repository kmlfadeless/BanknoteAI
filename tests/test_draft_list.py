"""The list on screen and the list being prepared are kept apart: a search that ends in a question (or fails) changes
nothing about what the customer sees and can press."""

import pytest

from app.agent.schemas import CatalogIds, ItemDetails
from app.agent.service import ChatStateError
from tests.test_graph import OUR_50
from tests.test_review_agent import COUNTRY_PAGE, FIVE, HYPOTHESES, QUESTION, Steps
from tests.test_tools import ScriptedToolModel, call

FIFTY = {**FIVE, "denomination": "50"}
TEN = OUR_50.model_copy(update={"title": "10 Demo", "denomination": "10", "pick": None, "year_from": 2001,
                                "year_to": 2005})
A_TEN = {"denomination": "10", "year_from": 2001, "year_to": 2005}  # two issues of it fit equally (`two_issues`)
BOTH = ["demo-bn-10", "demo-bn-10b"]


def ask(brief):
    return call("ask_before_showing", field="other_side", question=QUESTION)


def show(brief):
    return call("show_results")


def found(chat):
    return [[i.item_id for i in e.items] for e in chat.service.found("user-1")]


def listed(chat):
    return [r["id"] for r in chat.state()["results"]]


def two_issues(chat):
    first = chat.catalog._items["demo-bn-10"]
    chat.catalog._items["demo-bn-10b"] = first.model_copy(update={
        "id": "demo-bn-10b", "catalog_ids": first.catalog_ids.model_copy(update={"numista": "N#D1B"})})


@pytest.fixture
def review(chat):
    """The review step's answer, changed by the test: review[0]."""
    answer = [show]

    def step(brief):
        return answer[0](brief)
    chat.graph_deps.search_model = ScriptedToolModel(Steps(COUNTRY_PAGE, step))
    chat.start()
    return answer


@pytest.fixture
def question_open(chat, review):
    """List 1 (the 50) is on screen; the next search's results (two issues of the 10) wait behind a question."""
    chat.brain.identifications = [OUR_50]
    chat.say(intent="describe", criteria_update=FIFTY)
    assert listed(chat) == ["demo-bn-50"]
    two_issues(chat)
    review[0], chat.brain.identifications = ask, [TEN]
    reply = chat.say(intent="correct", criteria_update=A_TEN)
    assert reply["held"] and not any(m.get("picker") for m in reply["messages"])
    return chat


def test_the_list_on_screen_stays_while_a_question_is_open(question_open):
    chat = question_open
    assert listed(chat) == ["demo-bn-50"] and chat.state()["published_revision"] == 1
    assert [r["id"] for r in chat.state()["draft"]["results"]] == BOTH
    details = dict(chat.service.details(chat.id, 1, "user-1", 1)["more"])
    assert details["Catalog numbers"] == "P-D3"


def test_confirming_the_item_on_screen_keeps_that_item_in_found(question_open):
    chat = question_open
    reply = chat.service.mark_mine("user-1", chat.id, 1, 1)
    assert "50 Demo Dollars" in reply["messages"][0]["text"]
    assert found(chat) == [["demo-bn-50"]] and chat.state()["selected_item_ids"] == ["demo-bn-50"]
    assert reply["mine"] == [1]


def test_words_about_number_1_mean_the_item_on_screen(question_open):
    chat = question_open
    chat.say(intent="reject", selected_numbers=[1], criteria_update={"material": "paper"})
    assert "50 Demo" in chat.brain.last_items and "10 Demo" not in chat.brain.last_items
    assert chat.state()["rejected_item_ids"] == ["demo-bn-50"]


def test_the_kept_results_are_shown_when_asked_for(question_open):
    chat = question_open
    reply = chat.service.show_held("user-1", chat.id)
    assert [i["number"] for i in reply["messages"][-1]["picker"]["items"]] == [1, 2]
    assert listed(chat) == BOTH and chat.state()["draft"] is None
    with pytest.raises(ChatStateError):  # the old card's button
        chat.service.mark_mine("user-1", chat.id, 1, 1)


def test_show_me_more_shows_the_results_that_wait(question_open):
    chat = question_open
    reply = chat.say(intent="request_more_results")
    assert listed(chat) == BOTH and not reply["held"]


def test_a_failed_run_leaves_the_list_on_screen(chat, review, monkeypatch):
    chat.brain.identifications = [OUR_50]
    chat.say(intent="describe", criteria_update=FIFTY)
    chat.brain.identifications = [TEN]

    def down(*args, **kwargs):
        raise RuntimeError("database down")
    monkeypatch.setattr(chat.store, "add", down)
    with pytest.raises(RuntimeError):
        chat.say(intent="correct", criteria_update={"denomination": "10"})
    assert listed(chat) == ["demo-bn-50"]
    assert "50 Demo Dollars" in chat.service.mark_mine("user-1", chat.id, 1, 1)["messages"][0]["text"]


def test_a_chat_saved_with_the_draft_in_its_list_refuses_the_old_buttons(question_open):
    """Earlier versions wrote the new list over the one on screen before it was shown."""
    chat = question_open
    state = chat.state()
    chat.service._graph.update_state({"configurable": {"thread_id": chat.id}},
                                     {"results": state["draft"]["results"], "draft": None}, as_node="ask_clarification")
    with pytest.raises(ChatStateError):
        chat.service.mark_mine("user-1", chat.id, 1, 1)
    assert found(chat) == [["demo-bn-50"]]
    chat.service.show_held("user-1", chat.id)  # the question can still be skipped
    assert listed(chat) == BOTH
    chat.service.mark_mine("user-1", chat.id, 2, chat.state()["published_revision"])
    assert found(chat) == [["demo-bn-10b"]]


# --- Held results and later searches --------------------------------------------------------------------------------
def test_one_more_search_shows_the_held_results_with_its_own_and_holds_nothing_back(chat, review):
    review[0], chat.brain.identifications = ask, HYPOTHESES
    chat.say(intent="describe", criteria_update=FIVE)
    assert chat.state()["held_hits"]
    reply = chat.service.more_search("user-1", chat.id)
    assert not reply["held"]
    assert "demo-bn-50" in {c["id"] for c in chat.state()["considered"]}  # found before the question: not lost
    shown = chat.brain.identify_calls
    review[0] = show
    chat.say(intent="refine", criteria_update={"material": "paper"})
    assert chat.brain.identify_calls == shown + 1  # a search of its own, not the old results again


def test_a_failed_extra_search_keeps_the_held_results(chat, review, monkeypatch):
    from app.agent.catalog import CatalogError

    review[0], chat.brain.identifications = ask, HYPOTHESES
    chat.say(intent="describe", criteria_update=FIVE)

    def down(*args, **kwargs):
        raise CatalogError("down")
    monkeypatch.setattr(chat.catalog, "find_by_number", down)
    assert chat.service.more_search("user-1", chat.id)["held"]


def test_an_item_rejected_meanwhile_is_not_among_the_held_results(chat, review):
    chat.brain.identifications = [TEN]
    chat.say(intent="describe", criteria_update={**FIVE, "denomination": "10"})
    two_issues(chat)
    review[0], chat.brain.identifications = ask, [TEN]
    chat.say(intent="correct", criteria_update=A_TEN)
    assert {h["id"] for h in chat.state()["held_hits"]} >= set(BOTH)
    chat.service.not_mine("user-1", chat.id, 1, 1)
    chat.service.show_held("user-1", chat.id)
    assert "demo-bn-10" not in listed(chat)


# --- More results than the list has room for ------------------------------------------------------------------------
def many(chat, count):
    chat.catalog._items.clear()
    for i in range(count):
        chat.catalog._items[f"demo-{i}"] = ItemDetails(
            id=f"demo-{i}", kind="banknote", title="50 Demo Dollars", country="Demo Republic", years=str(2000 + i),
            catalog_ids=CatalogIds(numista=f"N#{100 + i}"), denomination="50", currency="Demo Dollar",
            short_description="", obverse="", reverse="")
    chat.brain.identifications = [OUR_50.model_copy(update={"title": "50 Demo", "pick": None, "year_from": 2000,
                                                            "year_to": 2015})]
    chat.start()
    return chat.say(intent="describe", criteria_update={
        **FIFTY, "sides": [{"claimed_side": "obverse", "features": ["castle"], "colors": ["red"]}],
        "year_from": 2000, "year_to": 2015})


def test_results_beyond_the_eighth_are_offered_and_shown_with_what_is_known(chat):
    reply = many(chat, 12)
    picker = reply["messages"][-1]["picker"]
    first = listed(chat)
    assert len(picker["items"]) == len(first) == 8 and "4 more from the same search" in picker["footer"]
    requests = len(chat.state()["searched_keys"])
    reply = chat.say(intent="request_more_results")
    rest = chat.state()["results"]
    assert len(rest) == 4 and not {r["id"] for r in rest} & set(first)
    assert len(chat.state()["searched_keys"]) == requests  # no new request
    assert [r["number"] for r in rest] == [1, 2, 3, 4] and all(r["identification"] and r["confidence"] for r in rest)
    assert "fit your description" in reply["messages"][-1]["text"]
    assert not chat.state()["considered"]
