"""The "Mobile app" page: open to everyone, linked from every page, offers the APK that nginx serves at /download/."""
import pytest

from app import create_app
from config import Config


class PageConfig(Config):
    TESTING = True
    OPENROUTER_API_KEY = ""


@pytest.fixture
def client():
    return create_app(PageConfig).test_client()


def flat(response):
    return " ".join(response.get_data(as_text=True).split())


def test_the_page_offers_the_apk_without_sign_in(client):
    response = client.get("/mobile-app")
    page = flat(response)
    assert response.status_code == 200
    assert 'href="/download/banknoteai.apk" download' in page and "/download/banknoteai.apk.sha256" in page
    assert "Android 10 or newer" in page and "Install unknown apps" in page and "Take a photo" in page
    assert "no camera or storage permission" in page and "/static/mobile.js" in page
    assert 'id="apk-qr"' in page and "/static/img/apk-qr.svg" in page and "scan the QR code" in page


def test_every_page_links_to_it_and_the_menu_too_when_signed_in(client):
    for path in ("/", "/privacy", "/terms"):
        assert '<a href="/mobile-app">Android app</a>' in flat(client.get(path)), path
    assert "get the Android app" in flat(client.get("/"))
    with client.session_transaction() as session:
        session["user"] = {"id": "user-1", "email": "ann@example.org", "name": "Ann"}
    menu = flat(client.get("/mobile-app"))
    assert '<a href="/mobile-app" aria-current="page"><svg class="icon"' in menu and "<span>Mobile app</span></a>" in menu
    assert "get the Android app" in flat(client.get("/"))


def test_the_privacy_policy_tells_what_the_app_keeps(client):
    page = flat(client.get("/privacy"))
    assert "one-way hash of that token" in page and "90 days without use" in page
