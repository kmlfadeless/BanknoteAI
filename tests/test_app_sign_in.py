"""The Android app's sign-in: the phone's browser, Google, a one-time code with PKCE, then an app token (Bearer) for
the /api/ calls. Google is replaced by a stub: nothing leaves the machine."""

import re
from datetime import UTC, datetime, timedelta

import pytest
from flask import redirect

from app import create_app
from app.auth import oauth
from app.services.app_tokens import InMemoryAppTokens, SignInCodes, challenge_of
from config import Config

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
    with browser.session_transaction() as session:
        session["user"] = {"id": "user-2", "email": "bob@example.org", "name": "Bob"}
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
