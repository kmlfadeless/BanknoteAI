"""The live suites' own wiring, checked offline: every kind of chat they open can be opened, and the rule on catalog
requests is the documented one. Without this, a harness error shows only in a paid run."""
import pytest

from tests import manual_cases as m
from tests.live.extended.cases import workflow
from tests.live.extended.catalog import catalog
from tests.live.test_live_llm import live_chat, production_chat
from tests.live.test_manual_cases import manual_chats
from tests.live.turns import lookups_allowed, open_chat, review_searched_again


class NoModel:
    """Any request to a model is an error here: opening a chat and its buttons make none."""

    def with_structured_output(self, schema, **options):
        return self

    def bind_tools(self, tools, **options):
        return self

    def invoke(self, *args, **options):
        raise AssertionError("a model request while a chat was opened")


@pytest.mark.parametrize("build", [live_chat, lambda model: live_chat(model, agent=True), production_chat])
def test_the_chats_of_the_main_live_suite_open(build):
    chat = build(NoModel())
    chat.start("coin", "modern")
    assert chat.state()["item_kind"] == "coin" and chat.state()["phase"] == "describe"


def test_the_chats_of_the_manual_cases_open():
    chat = manual_chats(NoModel())(m.manual_catalog(), "banknote")
    assert chat.state()["item_kind"] == "banknote" and chat.shown() == []


def test_the_chats_of_the_extended_suite_open():
    service = workflow(NoModel(), catalog())
    chat_id = open_chat(service, "extended", "coin")
    assert service._graph.get_state({"configurable": {"thread_id": chat_id}}).values["item_kind"] == "coin"


REVIEWED = {"review": {"outcome": "search"}, "follow_up_done": True, "search_decision": {"code": "review_search_again"}}


def test_a_second_request_needs_the_review_steps_decision():
    assert review_searched_again(REVIEWED)
    for change in ({"review": {"outcome": "show"}}, {"review": None}, {"follow_up_done": False},
                   {"search_decision": {"code": "customer_asked_one_more_search"}}, {"search_decision": None}):
        assert not review_searched_again(REVIEWED | change)
    assert [lookups_allowed(n, True) for n in (0, 1, 2, 3)] == [True, True, True, False]
    assert [lookups_allowed(n, False) for n in (0, 1, 2)] == [True, True, False]
