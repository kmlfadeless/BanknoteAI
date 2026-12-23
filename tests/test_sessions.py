"""The website's session: good only while its account exists, and an answer the page can show when it has ended."""

import threading

import pytest

from app import create_app
from app.agent.service import SignedOut
from app.auth import oauth
from tests.test_chats import PageConfig

ANN = {"sub": "ann-1", "email": "ann@example.org", "name": "Ann"}


@pytest.fixture
def app(chat, monkeypatch):
    app = create_app(PageConfig)
    app.config["GOOGLE_CLIENT_ID"] = "test-client"
    app.extensions["chat_service"] = chat.service
    monkeypatch.setattr(oauth.google, "authorize_access_token", lambda: {"userinfo": ANN})
    return app


def browser(app):
    """A browser signed in through Google's callback."""
    client = app.test_client()
    assert client.get("/auth/google/callback").status_code == 302
    return client


def signed_in(client) -> bool:
    with client.session_transaction() as session:
        return "user" in session


def test_a_removed_account_does_not_come_back_from_another_browser(app, chat):
    phone, laptop = browser(app), browser(app)
    assert laptop.get("/chat/new").status_code == 302 and laptop.get("/api/chats").status_code == 200
    phone.post("/api/account/remove", json={"confirm": "remove"})
    assert chat.chats.users.get("ann-1") is None
    answer = laptop.post("/api/chats/new", json={})
    assert answer.status_code == 401 and answer.json == {"error": "Please sign in again."}
    assert laptop.get("/chat/new").headers["Location"].endswith("/login") and not signed_in(laptop)
    assert chat.chats.users.get("ann-1") is None and not chat.chats.chats_of("ann-1")


def test_signing_in_again_makes_a_new_account_and_old_sessions_stay_ended(app, chat):
    old, new = browser(app), browser(app)
    new.post("/api/account/remove", json={"confirm": "remove"})
    assert new.get("/auth/google/callback").status_code == 302 and signed_in(new)
    assert new.post("/api/chats/new", json={}).status_code == 200
    assert old.get("/api/chats").status_code == 401 and not signed_in(old)


def test_a_session_from_before_this_check_must_sign_in_again(app, chat):
    """It does not say which account it belongs to: the customer may have removed that one and made another since."""
    for recreate in (False, True):
        client = app.test_client()
        with client.session_transaction() as session:
            session["user"] = {"id": "user-1", "email": "one@example.org", "name": "One"}  # as older versions wrote it
        if recreate:
            chat.service.remove_account("user-1")
            chat.service.remember_user("user-1", "One", "one@example.org")
        answer = client.get("/api/chats")
        assert answer.status_code == 401 and answer.json == {"error": "Please sign in again."} and not signed_in(client)


def test_signing_in_twice_is_the_same_account(app):
    first, second = browser(app), browser(app)
    assert first.get("/api/chats").status_code == second.get("/api/chats").status_code == 200


@pytest.mark.parametrize("path, headers", [
    ("/api/chats", {}), ("/api/chat/x", {}), ("/chat/list", {"Accept": "application/json"})])
def test_a_script_of_a_signed_out_page_gets_an_answer_and_not_googles_page(app, path, headers):
    answer = app.test_client().get(path, headers=headers)
    assert answer.status_code == 401 and answer.json == {"error": "Please sign in again."}


def test_a_page_still_leads_to_the_sign_in(app):
    for path in ("/chat", "/found", "/settings/search"):
        answer = app.test_client().get(path, headers={"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"})
        assert answer.status_code == 302 and answer.headers["Location"].endswith("/login")


def test_no_chat_is_made_while_the_account_is_being_removed(chat):
    erasing, go = threading.Event(), threading.Event()
    clear = chat.service.clear_account

    def slow(user_id):
        clear(user_id)
        erasing.set()
        go.wait(5)
    chat.service.clear_account = slow
    removal = threading.Thread(target=chat.service.remove_account, args=("user-1",))
    removal.start()
    assert erasing.wait(5)
    outcome = []

    def open_chat():
        try:
            outcome.append(chat.service.new_chat("user-1"))
        except SignedOut as error:
            outcome.append(str(error))
    other = threading.Thread(target=open_chat)
    other.start()
    go.set()
    removal.join(5)
    other.join(5)
    assert outcome == ["Please sign in again."] and not chat.chats.chats_of("user-1")


def test_the_apps_token_ends_before_anything_is_deleted(chat):
    token = chat.service.app_tokens.issue({"id": "user-1", "email": None, "name": "One"})
    seen = []
    clear = chat.service.clear_account
    chat.service.clear_account = lambda user: (seen.append(chat.service.app_tokens.user_for(token)), clear(user))
    chat.service.remove_account("user-1")
    assert seen == [None]


# --- What a page or the app may send ----------------------------------------------------------------------------------
def test_a_nul_in_an_address_is_no_chat_and_no_error(app):
    client = browser(app)
    for path in ("/chat/%00", "/api/chat/%00x", "/api/chats?limit=5&before=%00", "/chat/list?before=a%00b"):
        assert client.get(path).status_code == 404


def test_characters_that_cannot_be_saved_are_left_out_of_a_message(chat):
    chat.start()
    chat.say("Demo\0 Republic \ud800note", intent="describe", criteria_update={"place": "Demo Republic"})
    assert "Demo Republic note" in [m["text"] for m in chat.service.view(chat.id)["messages"]]
