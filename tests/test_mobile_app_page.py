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
    assert "/static/mobile.js" in page and "/static/img/apk-qr.svg" in page


def test_the_privacy_policy_tells_what_the_app_keeps(client):
    page = flat(client.get("/privacy"))
    assert "one-way hash of that token" in page and "90 days without use" in page
