"""The times shown (Europe/Berlin unless the customer chose another timezone), the timezone setting on the website
and for the app, the menu with icons, and the 30-day sign-in."""
from datetime import UTC, datetime

import pytest

from app import create_app
from app.auth import oauth
from app.services import timezones
from config import Config


class PageConfig(Config):
    TESTING = True
    OPENROUTER_API_KEY = ""
    GOOGLE_CLIENT_ID = "test-client"


@pytest.fixture
def app(chat):
    app = create_app(PageConfig)
    app.extensions["chat_service"] = chat.service
    return app


@pytest.fixture
def client(app):
    client = app.test_client()
    with client.session_transaction() as session:
        session["user"] = {"id": "user-1", "email": "ann@example.org", "name": "Ann"}
    return client


def flat(response):
    return " ".join(response.get_data(as_text=True).split())


def test_times_are_shown_in_berlin_time_unless_another_zone_is_chosen():
    winter, summer = datetime(2026, 12, 19, 18, 5, tzinfo=UTC), datetime(2026, 7, 1, 8, 50, tzinfo=UTC)
    assert timezones.show(winter, None) == "19 Dec 2026, 19:05 CET"
    assert timezones.show(summer, "Europe/Berlin") == "01 Jul 2026, 10:50 CEST"
    assert timezones.show(winter, "America/New_York") == "19 Dec 2026, 13:05 EST"
    assert timezones.show(winter, "UTC") == "19 Dec 2026, 18:05 UTC"
    assert timezones.show(winter, "Not/AZone") == "19 Dec 2026, 19:05 CET"
    assert timezones.names()[0] == "UTC" and "Europe/Kyiv" in timezones.names() and "US/Eastern" not in timezones.names()


def test_the_settings_page_saves_the_timezone_and_the_chat_list_uses_it(chat, client):
    page = flat(client.get("/settings/search"))
    assert "<h1>Settings</h1>" in page and '<option value="Europe/Berlin" selected>' in page
    chat.start()
    assert " CET</time>" in flat(client.get(f"/chat/{chat.id}"))
    assert client.post("/api/settings/timezone", json={"timezone": "Asia/Tokyo"}).get_json() == {"timezone":
                                                                                                    "Asia/Tokyo"}
    assert '<option value="Asia/Tokyo" selected>' in flat(client.get("/settings/search"))
    assert " JST</time>" in flat(client.get(f"/chat/{chat.id}"))
    assert client.get("/api/settings").get_json()["timezone"] == "Asia/Tokyo"
    for wrong in ("Mars/Olympus", "", None, 5, "US/Eastern"):
        response = client.post("/api/settings/timezone", json={"timezone": wrong})
        assert response.status_code == 400 and response.get_json()["error"] == "Choose a timezone from the list."
    assert chat.service.timezone_of("user-1") == "Asia/Tokyo" and chat.service.timezone_of("user-2") == "Europe/Berlin"


def test_clearing_the_account_forgets_the_timezone(chat, client):
    client.post("/api/settings/timezone", json={"timezone": "Asia/Tokyo"})
    assert client.post("/api/account/clear", json={"confirm": "clear"}).status_code == 200
    assert chat.service.timezone_of("user-1") == "Europe/Berlin"


def test_the_menu_has_an_icon_and_a_name_for_each_page(client):
    page = flat(client.get("/found"))
    for name in ("Chats", "Found", "Settings", "Help", "Mobile app"):
        assert f"<span>{name}</span></a>" in page, name
    assert page.count('<svg class="icon"') >= 6 and 'aria-current="page"><svg class="icon"' in page
    assert 'aria-label="Sign out"' in page and 'class="user-email"' in page and "signed-in" in page


def test_the_website_sign_in_lasts_30_days(app, monkeypatch):
    google = oauth.create_client("google")
    monkeypatch.setattr(google, "authorize_access_token",
                        lambda: {"userinfo": {"sub": "user-1", "email": "ann@example.org", "name": "Ann"}})
    browser = app.test_client()
    response = browser.get("/auth/google/callback")
    cookie = next(h for h in response.headers.getlist("Set-Cookie") if h.startswith("session="))
    assert "Expires=" in cookie and "HttpOnly" in cookie
    assert app.config["PERMANENT_SESSION_LIFETIME"].days == 30
    with browser.session_transaction() as session:
        assert session.permanent and session["user"]["id"] == "user-1"
