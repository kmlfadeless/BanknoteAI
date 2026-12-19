"""The chat list, deleting chats and removing items from Found: the service, and the pages through Flask."""

import pytest

from app import create_app
from app.agent.chat_store import make_title
from config import Config
from tests.test_graph import LIST


def found_ids(chat):
    return [[i.numista_id for i in e.items] for e in chat.service.found("user-1")]


def describe(chat, text="Demo Republic dollars"):
    chat.start()
    chat.say(text, intent="describe", criteria_update=LIST)


def test_a_chat_gets_its_title_from_the_first_description(chat):
    assert chat.service.chats("user-1")[0]["title"] == "New chat"
    chat.start()
    assert chat.service.chats("user-1")[0]["title"] == "Banknote, not described yet"
    chat.say("Demo Republic dollars", intent="describe", criteria_update=LIST)
    chat.say("red, I think", intent="describe", criteria_update={})
    assert chat.service.chats("user-1")[0]["title"] == "Demo Republic dollars"  # the first one stays


def test_long_titles_are_cut_at_a_word():
    title = make_title("A very old Soviet banknote, green, with Lenin on the front and a tower on the back side")
    assert title.endswith("…") and len(title) <= 61 and "  " not in title


def test_new_chat_reopens_a_chat_that_has_not_started(chat):
    assert chat.service.new_chat("user-1") == chat.id  # nothing chosen yet: no second empty chat
    chat.start()
    second = chat.service.new_chat("user-1")
    assert second != chat.id
    assert [c["id"] for c in chat.service.chats("user-1")] == [second, chat.id]  # last active first
    assert chat.service.chats("user-2") == [] and chat.service.latest_chat("user-1") == second


def test_deleting_a_chat_removes_everything_of_it(chat):
    describe(chat)
    assert found_ids(chat) == [["N#D1", "N#D2", "N#D3"]] and chat.service.found_count(chat.id) == 3
    chat.service.delete_chat("user-1", chat.id, keep_found=False)
    assert not chat.service.owns("user-1", chat.id) and chat.service.chats("user-1") == []
    assert found_ids(chat) == [] and chat.store.of_chat(chat.id) == [] and chat.id not in chat.chats.messages
    assert chat.state() == {}  # the graph state (checkpoints) is gone
    assert chat.memory.get(chat.id, "D1") is None  # and the catalog data in short-term memory


def test_deleting_a_chat_can_keep_its_items_in_found(chat):
    describe(chat)
    chat.say("number 2", intent="select", selected_numbers=[2])
    chat.service.delete_chat("user-1", chat.id, keep_found=True)
    assert not chat.service.owns("user-1", chat.id) and chat.service.chats("user-1") == []
    [entry] = chat.service.found("user-1")
    assert entry.chat_deleted and entry.title == "Demo Republic dollars" and entry.items[0].numista_id == "N#D2"
    assert [r.numista_id for r in chat.store.of_chat(chat.id)] == ["N#D2"]  # the rest of its results went
    assert chat.chats.chats[chat.id]["criteria"] == {} and chat.state() == {}
    chat.service.remove_from_found("user-1", chat.id)  # the last item leaves Found: the stub goes too
    assert chat.service.found("user-1") == [] and chat.id not in chat.chats.chats


def test_items_can_be_removed_from_found_one_by_one(chat):
    describe(chat)
    chat.service.remove_from_found("user-2", chat.id)  # someone else's: nothing happens
    assert found_ids(chat) == [["N#D1", "N#D2", "N#D3"]]
    chat.service.remove_from_found("user-1", chat.id, "N#D2")
    assert found_ids(chat) == [["N#D1", "N#D3"]]
    chat.service.remove_from_found("user-1", chat.id)
    assert found_ids(chat) == [] and len(chat.store.of_chat(chat.id)) == 3  # the chat still has its results
    assert chat.service.owns("user-1", chat.id)


def test_deleting_someone_elses_chat_is_refused(chat):
    from app.agent.service import ChatStateError

    with pytest.raises(ChatStateError):
        chat.service.delete_chat("user-2", chat.id, keep_found=False)
    assert chat.service.owns("user-1", chat.id)


class PageConfig(Config):
    TESTING = True
    OPENROUTER_API_KEY = ""


@pytest.fixture
def client(chat):
    app = create_app(PageConfig)
    app.extensions["chat_service"] = chat.service
    client = app.test_client()
    with client.session_transaction() as session:
        session["user"] = {"id": "user-1", "email": "ann@example.org", "name": "Ann"}
    return client


def test_chat_page_lists_the_chats_and_opens_the_latest(chat, client):
    describe(chat)
    assert client.get("/chat").headers["Location"].endswith(f"/chat/{chat.id}")
    page = client.get(f"/chat/{chat.id}").get_data(as_text=True)
    assert "Demo Republic dollars" in page and 'aria-current="page"' in page and "Delete chat" in page
    new = client.get("/chat/new").headers["Location"].rsplit("/", 1)[1]
    assert new != chat.id and client.get("/chat").headers["Location"].endswith(f"/chat/{new}")


@pytest.mark.parametrize("payload", [
    {"json": {}},
    {"json": {"text": " \t\n "}},
    {"data": '{"text":', "content_type": "application/json"},
    {"data": {"text": "a forged form submission"}},
])
def test_rejected_message_does_not_consume_the_next_answer(chat, client, payload):
    base = f"/api/chat/{chat.id}"
    assert client.post(f"{base}/kind", json={"kind": "banknote"}).status_code == 200
    assert client.post(f"{base}/period", json={"period": "unknown"}).status_code == 200
    chat.brain.queue(intent="describe", criteria_update=LIST)
    before = chat.service.view(chat.id)["messages"]
    rejected = client.post(f"{base}/messages", **payload)
    assert rejected.status_code == 400 and rejected.json["error"] == "Empty message."
    assert chat.service.view(chat.id)["messages"] == before
    assert not chat.brain.seen

    response = client.post(f"{base}/messages", json={"text": "Demo Republic dollars"})
    assert response.status_code == 200
    assert found_ids(chat) == [["N#D1", "N#D2", "N#D3"]]


def test_stale_selection_then_correction_and_reopening_found(chat, client):
    describe(chat)
    base = f"/api/chat/{chat.id}"
    revision = chat.state()["published_revision"]
    stale = client.post(f"{base}/mine", json={"number": 2, "revision": revision - 1})
    assert stale.status_code == 409 and stale.json["error"]
    assert found_ids(chat) == [["N#D1", "N#D2", "N#D3"]]
    for number in (2, 3):
        saved = client.post(f"{base}/mine", json={"number": number, "revision": revision})
        assert saved.status_code == 200 and saved.json["mine"] == [number]
        assert found_ids(chat) == [[f"N#D{number}"]]
    assert client.post(f"{base}/delete", json={"keep_found": True}).status_code == 200
    page = client.get("/found").get_data(as_text=True)
    assert "N#D3" in page and "N#D2" not in page and "N#D1" not in page


def test_switching_accounts_in_an_open_tab_cannot_change_results(chat, client):
    describe(chat)
    base = f"/api/chat/{chat.id}"
    with client.session_transaction() as session:
        session["user"] = {"id": "user-2"}
    for action, body in [("messages", {"text": "start over"}), ("mine", {"number": 1}), ("delete", {})]:
        assert client.post(f"{base}/{action}", json=body).status_code == 404
    assert chat.service.owns("user-1", chat.id)
    assert found_ids(chat) == [["N#D1", "N#D2", "N#D3"]]
    assert chat.service.found("user-2") == []


def test_delete_and_remove_through_the_api(chat, client):
    describe(chat)
    response = client.post(f"/api/chat/{chat.id}/delete", json={"keep_found": True})
    assert response.status_code == 200 and response.json["redirect"].endswith("/chat")
    assert client.get(f"/chat/{chat.id}").status_code == 404
    page = client.get("/found").get_data(as_text=True)
    assert "(chat deleted)" in page and "N#D1" in page
    assert client.post("/api/found/remove", json={"chat_id": chat.id, "numista_id": "N#D1"}).json == {"ok": True}
    assert "N#D1" not in client.get("/found").get_data(as_text=True)
    assert client.post(f"/api/chat/{chat.id}/delete", json={}).status_code == 404  # already deleted


def test_every_chat_in_the_list_has_a_delete_cross_with_its_found_count(chat, client):
    describe(chat)
    other = chat.service.new_chat("user-1")
    assert [c["found_count"] for c in chat.service.chats("user-1")] == [0, 3]
    page = client.get(f"/chat/{other}").get_data(as_text=True)
    assert page.count('class="chat-delete"') == 2
    assert f'data-delete-url="/api/chat/{chat.id}/delete" data-found="3"' in page


def test_found_shows_the_count_of_items_and_an_x_per_item(chat, client):
    describe(chat)  # a list of 3, nothing chosen
    page = client.get("/found").get_data(as_text=True)
    assert "3 banknotes" in page and "candidates" not in page
    assert page.count('class="remove-x"') == 3 and "Remove all" in page
    chat.service.remove_from_found("user-1", chat.id, "N#D1")
    chat.service.remove_from_found("user-1", chat.id, "N#D2")
    page = client.get("/found").get_data(as_text=True)
    assert '<span class="tag">banknote</span>' in page and "Remove all" not in page and "remove-x" in page


def test_progress_names_the_steps_of_a_running_request_and_nothing_else(chat, client):
    from app.agent.progress import Tracker

    seen = []
    tracker = chat.service.progress
    original = tracker.note
    tracker.note = lambda chat_id, node: (original(chat_id, node), seen.append(tracker.of(chat_id)))
    describe(chat)
    steps = seen[-1]["steps"]
    assert seen[-1]["running"] and steps[:2] == ["Reading your message", "Noting the details"]
    assert "Working out which banknote it could be" in steps
    # A finished step says what it found, in counts: no catalog text.
    found = [s for s in steps if s.startswith("Found ")]
    assert found and found[0].endswith("banknotes in the Numista catalog")
    assert any(s.endswith("fit your description") for s in steps)
    assert client.get(f"/api/chat/{chat.id}/progress").get_json() == {"running": False, "steps": [], "seconds": 0}
    assert Tracker().of("other") == {"running": False, "steps": [], "seconds": 0}


def test_progress_results_are_counts():
    from app.agent.progress import _result

    assert _result("search_catalog", {"catalog_hits": [{}] * 12}, "banknote") == \
        "Found 12 banknotes in the Numista catalog"
    assert _result("search_catalog", {"catalog_hits": []}, "coin") == "Nothing found in the Numista catalog"
    assert _result("compare_results", {"results": [{}]}, "coin") == "1 coin fits your description"
    pictures = {"results": [{"pictures": [{}]}, {"pictures": []}, {}]}
    assert _result("find_pictures", pictures, "banknote") == "Pictures found for 1 of 3 banknotes"
    assert _result("name_items", {"results": [{}]}, "banknote") is None


def test_search_settings_offer_the_model_and_save_my_photos_only(chat, client):
    from tests.test_photos import FRONT, FakeAnalyzer

    chat.service.image_analyzer = FakeAnalyzer(red=FRONT)
    page = client.get("/settings/search").get_data(as_text=True)
    assert "AI model" in page and "Save my photos" in page and "data-store-photos" in page
    assert "checked" not in page.split("data-store-photos")[1].split(">")[0]  # off by default
    assert "Local-only mode" not in page and "data-tool" not in page  # the tool switches are gone
    assert client.post("/api/settings/search", json={"changes": {"local_only": True}}).status_code == 404
    assert client.post("/api/settings/photos", json={"store": True}).get_json() == {"store_photos": True}
    assert chat.service.stores_photos("user-1")
    assert client.post("/api/settings/photos", json={"store": "yes"}).status_code == 409  # true or false only
    chat.service.image_analyzer = DisabledAnalyzer()
    assert "Save my photos" not in client.get("/settings/search").get_data(as_text=True)  # no photos: no setting


class DisabledAnalyzer:
    def available(self):
        return False


def test_switches_saved_earlier_no_longer_apply_in_the_app():
    from app.tools import build_registry
    from app.tools.settings import InMemoryToolSettings, ToolSettings

    store = InMemoryToolSettings()
    ToolSettings(build_registry(), store, {"catalog": "demo"}).update("u", {"local_only": True})
    app_settings = ToolSettings(build_registry(), store, {"catalog": "demo"}, customer_switches=False)
    assert "search_catalog" in app_settings.enabled("u")  # the deployment's defaults for everyone


def test_a_button_of_an_older_list_is_refused(chat, client):
    describe(chat)
    revision = chat.state()["published_revision"]
    response = client.post(f"/api/chat/{chat.id}/mine", json={"number": 1, "revision": revision + 5})
    assert response.status_code == 409 and "newer" in response.get_json()["error"]
    response = client.post(f"/api/chat/{chat.id}/details", json={"number": 1, "revision": revision})
    assert response.status_code == 200


def test_photos_are_uploaded_as_a_form_and_refused_when_unavailable(chat, client):
    import io

    from tests.test_photos import BACK, FRONT, FakeAnalyzer, photo

    chat.start(era="unknown")
    refused = client.post(f"/api/chat/{chat.id}/photo", data={"photos": (io.BytesIO(photo()), "a.jpg")})
    assert refused.status_code == 409 and "not available" in refused.get_json()["error"]
    chat.service.image_analyzer = FakeAnalyzer(red=FRONT, blue=BACK)
    assert 'data-method="photo"' in client.get(f"/chat/{chat.id}").get_data(as_text=True)
    client.post(f"/api/chat/{chat.id}/method", json={"method": "photo"})
    three = [(io.BytesIO(photo()), f"{n}.jpg") for n in range(3)]
    assert client.post(f"/api/chat/{chat.id}/photo", data={"photos": three}).status_code == 400
    answer = client.post(f"/api/chat/{chat.id}/photo", data={"photos": [(io.BytesIO(photo("red")), "front.jpg"),
                                                                         (io.BytesIO(photo("blue")), "back.png")]})
    assert answer.status_code == 200 and answer.get_json()["phase"] == "results"


def test_an_unexpected_failure_still_answers_json_the_page_can_show(chat, client, monkeypatch, caplog):
    chat.start()

    def broken(*args, **kwargs):
        raise TypeError("unhashable type: 'UsageRecorder'")

    monkeypatch.setattr(chat.service, "send", broken)
    response = client.post(f"/api/chat/{chat.id}/messages", json={"text": "the banknote contains a cow"})
    assert response.status_code == 500 and response.is_json
    assert "try again" in response.json["error"] and "UsageRecorder" not in response.json["error"]
    assert "UsageRecorder" in caplog.text  # the cause is in the server log


# --- The account: Clear all data, Remove my account -----------------------------------------------------------------
def account_with_data(chat):
    from tests.test_photos import BACK, FRONT, FakeAnalyzer, photo

    chat.service.set_store_photos("user-1", True)
    chat.service.remember_user("user-1", "Ann", "ann@example.org")
    describe(chat)
    chat.service.mark_mine("user-1", chat.id, 1)
    photo_chat = chat.service.new_chat("user-1")
    chat.service.image_analyzer = FakeAnalyzer(red=FRONT, blue=BACK)
    chat.service.choose_kind("user-1", photo_chat, "banknote")
    chat.service.choose_period("user-1", photo_chat, "unknown")
    chat.service.choose_method("user-1", photo_chat, "photo")
    chat.service.submit_photos("user-1", photo_chat, [photo("red")])
    assert chat.service.found("user-1") and chat.service.my_photos("user-1") and chat.service.stores_photos("user-1")
    return photo_chat


def test_clearing_all_data_needs_a_confirmation_and_keeps_the_account(chat, client):
    photo_chat = account_with_data(chat)
    chat.service.remember_user("user-2", "Bob", "bob@example.org")
    assert client.post("/api/account/clear").status_code == 400  # no confirmation: nothing happens
    assert client.post("/api/account/clear", json={"confirm": "remove"}).status_code == 400
    assert chat.service.found("user-1")
    answer = client.post("/api/account/clear", json={"confirm": "clear"})
    assert answer.status_code == 200 and answer.get_json()["redirect"] == "/settings/search"
    assert chat.service.chats("user-1") == [] and chat.service.found("user-1") == []
    assert chat.service.my_photos("user-1") == [] and not chat.service.stores_photos("user-1")
    assert not chat.service.owns("user-1", photo_chat) and chat.chats.users.get("user-1") is not None
    assert chat.chats.users.get("user-2")  # nobody else's data
    with client.session_transaction() as session:
        assert session.get("user")  # still signed in


def test_removing_the_account_deletes_it_and_signs_out(chat, client):
    account_with_data(chat)
    assert client.post("/api/account/remove", json={"confirm": "clear"}).status_code == 400
    answer = client.post("/api/account/remove", json={"confirm": "remove"})
    assert answer.status_code == 200 and answer.get_json()["redirect"] == "/"
    assert "user-1" not in chat.chats.users and chat.service.chats("user-1") == []
    assert chat.service.my_photos("user-1") == [] and chat.service.found("user-1") == []
    with client.session_transaction() as session:
        assert "user" not in session
    page = client.get("/settings/search")
    assert page.status_code == 302  # signed out


def test_the_settings_page_offers_both_account_actions(chat, client):
    page = client.get("/settings/search").get_data(as_text=True)
    assert "Clear all data in the account" in page and "Remove my account" in page and 'id="account-dialog"' in page
