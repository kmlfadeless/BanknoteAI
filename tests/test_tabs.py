"""Two browser tabs (or the phone next to the browser) in one chat: what an action relies on is checked again inside the
chat's lock, after the other tab's action."""

import threading

import pytest

from app.agent.service import ChatStateError
from tests.test_graph import LIST, OUR_50


class OtherTabFirst:
    """The chat's lock: the first action that asks for it waits until another tab's action (`first`) is done."""

    def __init__(self, first):
        self.first, self.lock = first, threading.Lock()

    def __enter__(self):
        first, self.first = self.first, None
        if first is not None:
            first()
        self.lock.acquire()

    def __exit__(self, *_):
        self.lock.release()


def other_tab(chat, first):
    chat.service._chat_locks[chat.id] = OtherTabFirst(first)


def listed(chat):
    chat.service.deps = chat.graph_deps  # for the lazy pictures
    chat.start()
    chat.say("Demo Republic dollars", intent="describe",
             criteria_update=LIST)
    return chat.state()["published_revision"]


def found(chat):
    return [[i.item_id for i in e.items] for e in chat.service.found("user-1")]


def newer_list(chat):
    def refine():
        chat.brain.identifications = [OUR_50.model_copy(update={"title": "10 Demo", "denomination": "10", "pick": None,
                                                                "year_from": 2001, "year_to": 2005})]
        chat.say("the 10 one", intent="refine", criteria_update={"denomination": "10"})
    return refine


@pytest.mark.parametrize("action", [
    lambda s, chat, revision: s.mark_mine("user-1", chat, 1, revision),
    lambda s, chat, revision: s.not_mine("user-1", chat, 1, revision),
    lambda s, chat, revision: s.item_history("user-1", chat, 1, revision),
    lambda s, chat, revision: s.where_to_buy("user-1", chat, 1, revision),
    lambda s, chat, revision: s.more_search("user-1", chat, revision),
    lambda s, chat, revision: s.enrich_pictures("user-1", chat, revision),
])
def test_a_button_of_a_list_another_tab_replaced_is_refused(chat, action):
    chat.brain.identifications = [OUR_50]  # several plans: "One more search" is offered
    revision = listed(chat)
    seen = {}

    def replace():
        newer_list(chat)()
        seen.update(found=found(chat), messages=len(chat.state()["messages"]))
    other_tab(chat, replace)
    with pytest.raises(ChatStateError):
        action(chat.service, chat.id, revision)
    assert (found(chat), len(chat.state()["messages"])) == (seen["found"], seen["messages"])


def test_a_suggestion_checked_in_one_tab_is_not_paid_for_again_in_the_other(chat):
    chat.catalog._items.clear()
    chat.brain.identifications = [OUR_50]
    revision = listed(chat)
    asked = []
    find = chat.catalog.find_by_number
    chat.catalog.find_by_number = lambda *args: (asked.append(args), find(*args))[1]
    other_tab(chat, lambda: chat.service.verify("user-1", chat.id, 1, revision))
    with pytest.raises(ChatStateError):
        chat.service.verify("user-1", chat.id, 1, revision)
    assert len(asked) == 1


def test_the_first_of_two_confirmations_does_not_stop_the_second(chat):
    """Confirming changes no list: the other tab's button is still about the list on screen."""
    revision = listed(chat)
    other_tab(chat, lambda: chat.service.mark_mine("user-1", chat.id, 1, revision))
    chat.service.mark_mine("user-1", chat.id, 2, revision)
    assert chat.service.view(chat.id)["mine"] == [2]


@pytest.mark.parametrize("keep_found", [False, True])
@pytest.mark.parametrize("action", [
    lambda s, chat, revision: s.send("user-1", chat, "my secret note"),
    lambda s, chat, revision: s.mark_mine("user-1", chat, 1, revision),
    lambda s, chat, revision: s.enrich_pictures("user-1", chat, revision),
])
def test_an_action_waiting_while_the_chat_is_deleted_saves_nothing(chat, action, keep_found):
    revision = listed(chat)
    other_tab(chat, lambda: chat.service.delete_chat("user-1", chat.id, keep_found))
    with pytest.raises(ChatStateError, match="does not exist"):
        action(chat.service, chat.id, revision)
    assert chat.state() == {}
    assert chat.id not in chat.chats.messages


@pytest.mark.parametrize("ask", [
    lambda s, chat, revision: s.details(chat, 1, "user-1", revision),
    lambda s, chat, revision: s.printing_figures(chat, 1, "user-1", revision),
])
def test_catalog_data_fetched_while_the_chat_is_deleted_is_not_kept(chat, ask, monkeypatch):
    revision = listed(chat)
    item_id = chat.state()["results"][0]["id"]

    def deleted_meanwhile(fetch):
        def wrapped(*args, **kwargs):
            found = fetch(*args, **kwargs)
            chat.service.delete_chat("user-1", chat.id, False)
            return found
        return wrapped
    item = chat.memory.get(chat.id, item_id)
    chat.memory.put(chat.id, [item.model_copy(update={"record": "summary", "mintage": None})])
    for name in ("get", "figures"):
        monkeypatch.setattr(chat.catalog, name, deleted_meanwhile(getattr(chat.catalog, name)), raising=False)
    with pytest.raises(ChatStateError, match="does not exist"):
        ask(chat.service, chat.id, revision)
    assert chat.memory.get(chat.id, item_id) is None


def test_someone_elses_chat_is_refused_inside_the_lock(chat):
    listed(chat)
    with pytest.raises(ChatStateError, match="does not exist"):
        chat.service.send("user-2", chat.id, "hello")
