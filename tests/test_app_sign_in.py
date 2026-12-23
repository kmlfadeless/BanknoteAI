"""The Android app's sign-in: the phone's browser, Google, a one-time code with PKCE, then an app token (Bearer) for
the /api/ calls. Google is replaced by a stub: nothing leaves the machine."""

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from flask import redirect

from app import create_app
from app.auth import oauth
from app.services.app_tokens import InMemoryAppTokens, SignInCodes, challenge_of
from config import Config
from tests.conftest import sign_in

VERIFIER = "v" * 43 + "-._~abc"
CHALLENGE = challenge_of(VERIFIER)
ANN = {"sub": "user-1", "email": "ann@example.org", "name": "Ann"}


class AppConfig(Config):
    TESTING = True
    OPENROUTER_API_KEY = ""
    GOOGLE_CLIENT_ID = "test-client"


@pytest.fixture
def app(chat, monkeypatch):
    app = create_app(AppConfig)
    app.extensions["chat_service"] = chat.service
    google = oauth.create_client("google")
    monkeypatch.setattr(google, "authorize_redirect", lambda uri: redirect("https://accounts.example/consent"))
    monkeypatch.setattr(google, "authorize_access_token", lambda: {"userinfo": dict(ANN)})
    return app


def browser_sign_in(app, challenge=CHALLENGE):
    """The phone's browser: /app/login, then Google's callback. Returns the code in the link to the app."""
    browser = app.test_client()
    assert browser.get(f"/app/login?challenge={challenge}").status_code == 302
    page = browser.get("/auth/google/callback")
    assert page.status_code == 200
    assert page.headers["Cache-Control"] == "no-store" and page.headers["Referrer-Policy"] == "no-referrer"
    return re.search(r'href="banknoteai://signed-in\?code=([A-Za-z0-9_-]+)"', page.get_data(as_text=True)).group(1)


def app_token(app):
    response = app.test_client().post("/api/app/token", json={"code": browser_sign_in(app), "verifier": VERIFIER})
    assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    assert response.get_json()["user"] == {"name": "Ann", "email": "ann@example.org"}
    return response.get_json()["token"]


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_the_app_signs_in_through_the_browser_and_calls_the_api_with_its_token(app, chat):
    phone = app.test_client()  # the app itself: no cookies
    token = app_token(app)
    assert phone.get("/api/app/me", headers=bearer(token)).get_json()["user"]["email"] == "ann@example.org"
    assert phone.get(f"/api/chat/{chat.id}/usage", headers=bearer(token)).status_code == 200
    other = chat.service.new_chat("user-2")
    assert phone.get(f"/api/chat/{other}/usage", headers=bearer(token)).status_code == 404
    assert phone.get(f"/api/chat/{chat.id}/usage").status_code == 401  # without the token: not signed in


def test_a_code_works_once_and_only_with_its_verifier(app):
    phone = app.test_client()
    code = browser_sign_in(app)
    assert phone.post("/api/app/token", json={"code": code, "verifier": "w" * 43}).status_code == 400
    assert phone.post("/api/app/token", json={"code": code, "verifier": VERIFIER}).status_code == 400  # spent
    code = browser_sign_in(app)
    assert phone.post("/api/app/token", json={"code": code, "verifier": VERIFIER}).status_code == 200
    assert phone.post("/api/app/token", json={"code": code, "verifier": VERIFIER}).status_code == 400
    assert phone.post("/api/app/token", json={}).status_code == 400


def test_a_bad_or_missing_token_is_refused_and_a_token_reaches_only_the_api(app):
    phone = app.test_client()
    assert phone.get("/api/app/me", headers=bearer("made-up")).status_code == 401
    assert phone.get("/api/app/me", headers={"Authorization": "Basic YW5uOnB3"}).status_code == 401
    token = app_token(app)
    assert phone.get("/chat", headers=bearer(token)).status_code == 401  # pages stay with the website's session
    assert phone.get("/api/app/me").status_code == 401


def test_the_token_does_not_use_or_change_the_browser_session(app):
    browser = app.test_client()
    sign_in(browser, {"id": "user-2", "email": "bob@example.org", "name": "Bob"})
    token = app_token(app)
    response = browser.get("/api/app/me", headers=bearer(token))
    assert response.get_json()["user"]["name"] == "Ann" and "Set-Cookie" not in response.headers


def test_signing_out_in_the_app_and_removing_the_account_revoke_tokens(app, chat):
    phone = app.test_client()
    first, second = app_token(app), app_token(app)
    assert phone.post("/api/app/logout", headers=bearer(first)).get_json() == {"ok": True}
    assert phone.get("/api/app/me", headers=bearer(first)).status_code == 401
    assert phone.get("/api/app/me", headers=bearer(second)).status_code == 200
    assert phone.post("/api/app/logout").status_code == 401
    assert phone.post("/api/account/remove", json={"confirm": "remove"}, headers=bearer(second)).status_code == 200
    assert phone.get("/api/app/me", headers=bearer(second)).status_code == 401


def test_a_plain_website_sign_in_ignores_an_unfinished_app_sign_in(app):
    browser = app.test_client()
    browser.get(f"/app/login?challenge={CHALLENGE}")
    browser.get("/login")  # the customer signs in on the website instead
    response = browser.get("/auth/google/callback")
    assert response.status_code == 302 and response.headers["Location"].endswith("/")


def test_an_old_app_sign_in_gives_no_code(app, monkeypatch):
    import app.auth as auth

    browser = app.test_client()
    browser.get(f"/app/login?challenge={CHALLENGE}")
    monkeypatch.setattr(auth.time, "time", lambda: datetime.now(UTC).timestamp() + auth.APP_SIGN_IN_SECONDS + 1)
    assert browser.get("/auth/google/callback").status_code == 302


@pytest.mark.parametrize("challenge", ["", "short", "a" * 42 + "=", "a" * 44])
def test_a_bad_challenge_is_refused(app, challenge):
    assert app.test_client().get(f"/app/login?challenge={challenge}").status_code == 400


def test_codes_expire_after_two_minutes():
    now = [datetime(2026, 12, 19, 12, tzinfo=UTC)]
    codes = SignInCodes(now=lambda: now[0])
    code = codes.issue({"id": "u", "email": "u@example.org"}, CHALLENGE)
    now[0] += timedelta(minutes=2, seconds=1)
    assert codes.redeem(code, VERIFIER) is None
    with pytest.raises(ValueError):
        codes.issue({"id": "u"}, "not-a-challenge")


def test_tokens_last_ninety_days_after_their_last_use_and_only_their_hash_is_kept():
    now = [datetime(2026, 12, 19, 12, tzinfo=UTC)]
    tokens = InMemoryAppTokens(now=lambda: now[0])
    token = tokens.issue({"id": "u", "email": "u@example.org", "name": "U"})
    assert token not in tokens._tokens
    now[0] += timedelta(days=89)
    assert tokens.user_for(token)["id"] == "u"  # used: another 90 days
    now[0] += timedelta(days=89)
    assert tokens.user_for(token)["id"] == "u"
    now[0] += timedelta(days=91)
    assert tokens.user_for(token) is None


# --- What the pages show, as JSON (the app's screens) ------------------------------------------------------------------
def test_the_app_reads_its_chats_a_chat_found_photos_and_settings(app, chat):
    from tests.test_graph import LIST

    phone, token = app.test_client(), app_token(app)
    chat.start()
    chat.say("Demo Republic dollars", intent="describe", criteria_update=LIST)
    chats = phone.get("/api/chats", headers=bearer(token)).get_json()["chats"]
    assert [c["id"] for c in chats] == [chat.id] and "T" in chats[0]["updated_at"]
    view = phone.get(f"/api/chat/{chat.id}", headers=bearer(token)).get_json()
    assert view["id"] == chat.id and view["phase"] and view["messages"][0]["role"] in ("user", "assistant")
    assert {"photos", "store_photos", "title", "found_count", "mine", "photo_offered"} <= view.keys()
    entries = phone.get("/api/found", headers=bearer(token)).get_json()["entries"]
    assert entries and entries[0]["chat_id"] == chat.id and "user_id" not in entries[0]
    assert phone.get("/api/photos", headers=bearer(token)).get_json() == {"photos": [], "page": 1, "pages": 1,
                                                                          "per_page": 20, "total": 0}
    settings = phone.get("/api/settings", headers=bearer(token)).get_json()
    assert {"models", "store_photos", "photos", "has_photos"} <= settings.keys()


def test_the_app_starts_a_chat_and_cannot_read_another_customers_chat(app, chat):
    phone, token = app.test_client(), app_token(app)
    new = phone.post("/api/chats/new", headers=bearer(token)).get_json()["id"]
    assert chat.service.owns("user-1", new)
    assert phone.get(f"/api/chat/{new}", headers=bearer(token)).get_json()["phase"] == "choose_kind"
    other = chat.service.new_chat("user-2")
    assert phone.get(f"/api/chat/{other}", headers=bearer(token)).status_code == 404


# --- An account removed during a sign-in --------------------------------------------------------------------------------
def redeem(app, code):
    return app.test_client().post("/api/app/token", json={"code": code, "verifier": VERIFIER})


def test_a_code_from_before_the_removal_does_not_bring_the_account_back(app, chat):
    code = browser_sign_in(app)
    chat.service.remove_account("user-1")
    assert not chat.service.sign_in_codes._codes  # the name and the email went with the account
    answer = redeem(app, code)
    assert answer.status_code == 400 and answer.get_json() == {"error": "The sign-in has expired. Please sign in again."}
    assert chat.service.account_since("user-1") is None


def test_a_code_of_the_removed_account_does_not_open_the_new_one(app, chat):
    old = browser_sign_in(app)
    kept = dict(chat.service.sign_in_codes._codes)
    chat.service.remove_account("user-1")
    new = browser_sign_in(app)  # signed in again: a new account
    chat.service.sign_in_codes._codes.update(kept)  # even if the code were still there, its account is another one
    since = chat.service.account_since("user-1")
    assert redeem(app, old).status_code == 400 and redeem(app, new).status_code == 200
    assert chat.service.account_since("user-1") == since


def test_another_customers_code_survives_a_removal(app, chat):
    code = browser_sign_in(app)
    chat.service.remove_account("user-2")
    assert redeem(app, code).status_code == 200


def sign_in_by(way, app, monkeypatch):
    """A request that ends a sign-in in the app: with the browser's code, or with Google's ID token."""
    if way == "code":
        code = browser_sign_in(app)
        return lambda: redeem(app, code)
    account = {"id": "user-1", "email": "ann@example.org", "name": "Ann"}
    monkeypatch.setattr("app.auth._google_ids", lambda: SimpleNamespace(verify=lambda token: dict(account)))
    return lambda: app.test_client().post("/api/app/google", json={"id_token": "x"})


def test_a_code_redeemed_while_the_account_is_being_removed_is_refused(app, chat, monkeypatch):
    request = sign_in_by("code", app, monkeypatch)
    erasing, go, clear = threading.Event(), threading.Event(), chat.service.clear_account

    def slow(user_id):
        clear(user_id)
        erasing.set()
        go.wait(5)
    monkeypatch.setattr(chat.service, "clear_account", slow)
    with ThreadPoolExecutor(2) as threads:
        removal = threads.submit(chat.service.remove_account, "user-1")
        assert erasing.wait(5)
        answer = threads.submit(request)
        time.sleep(0.1)  # the redemption reaches the account's lock
        go.set()
        removal.result(5)
        assert answer.result(5).status_code == 400
    assert chat.service.account_since("user-1") is None and not chat.service.app_tokens._tokens


@pytest.mark.parametrize("way", ["code", "one tap"])
def test_a_removal_during_a_sign_in_ends_its_token_too(app, chat, monkeypatch, way):
    request = sign_in_by(way, app, monkeypatch)
    issuing, go, issue = threading.Event(), threading.Event(), chat.service.app_tokens.issue

    def slow(user):
        issuing.set()
        go.wait(5)
        return issue(user)
    monkeypatch.setattr(chat.service.app_tokens, "issue", slow)
    with ThreadPoolExecutor(2) as threads:
        answer = threads.submit(request)
        assert issuing.wait(5)
        removal = threads.submit(chat.service.remove_account, "user-1")
        time.sleep(0.1)  # the removal waits for the account's lock
        go.set()
        token = answer.result(5).get_json()["token"]
        removal.result(5)
    assert chat.service.account_since("user-1") is None and not chat.service.app_tokens._tokens
    chat.service.remember_user("user-1", "Ann", "ann@example.org")  # a new account: the token is not for it
    assert app.test_client().get("/api/app/me", headers=bearer(token)).status_code == 401


def test_a_sign_in_under_way_survives_the_end_of_an_old_session(app):
    """The browser still has an old session when it returns from Google: only its account goes, not the app's sign-in."""
    browser = app.test_client()
    browser.get(f"/app/login?challenge={CHALLENGE}")
    with browser.session_transaction() as session:
        session["user"] = {"id": "user-1", "email": "ann@example.org", "name": "Ann"}
    assert "banknoteai://signed-in" in browser.get("/auth/google/callback").get_data(as_text=True)
