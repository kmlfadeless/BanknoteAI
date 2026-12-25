"""The signed-out home page and the legal pages: authorship, the educational and AI notices, the links next to Google
sign-in, the legal notice in the footer, and the facts the Privacy Policy must state (Matomo, logs, email)."""
import pytest

from app import create_app
from config import Config
from tests.conftest import sign_in


class PageConfig(Config):
    TESTING = True
    OPENROUTER_API_KEY = ""


@pytest.fixture
def client():
    return create_app(PageConfig).test_client()


def flat(response):
    assert response.status_code == 200
    return " ".join(response.get_data(as_text=True).split())


def test_the_signed_out_home_page_names_the_author_the_project_and_the_ai(client):
    page = flat(client.get("/"))
    heading = page.index("<h1>What is this banknote?</h1>")
    byline = page.index('An educational AI project by <a href="https://lozhkin.dev"')
    assert heading < byline < page.index("Upload a photo of a banknote")
    assert "free, non-commercial, experimental project" in page
    assert "You are talking to an artificial intelligence" in page and "can be wrong" in page


def test_sign_in_accepts_the_terms_and_points_to_the_privacy_policy(client):
    page = flat(client.get("/"))
    sign_in = page.index("Sign in with Google</a>")
    note = page[sign_in:page.index("</p>", page.index('class="hero-legal"'))]
    assert "By signing in, you accept the" in note and 'href="/terms"' in note
    assert "How your data is handled is explained in the" in note and 'href="/privacy"' in note


@pytest.mark.parametrize("path", ["/", "/privacy", "/terms", "/mobile-app"])
def test_every_page_links_the_legal_notice_and_keeps_the_attribution(client, path):
    page = flat(client.get(path))
    assert '<a href="https://lozhkin.dev/legal-notice/" target="_blank" rel="noopener">Legal Notice</a>' in page
    assert "Created by" in page and "catalog data from" in page


def test_the_terms_cover_the_educational_nature_and_lawful_liability(client):
    page = flat(client.get("/terms"))
    for text in ("free, non-commercial, experimental educational project", "“as is” and “as available”",
                 "authentication, certification", "investment, financial", "authentic, or of its rarity, condition",
                 "qualified expert", "daily limits", "right to use", "Europeana", "Product Liability Act",
                 "gross negligence", "injury to life, body or health"):
        assert text in page, text
    assert "not liable for indirect" not in page  # no blanket exclusion


def test_the_privacy_policy_states_the_matomo_and_server_facts(client):
    page = flat(client.get("/privacy"))
    for path in ("/", "/privacy", "/terms", "/mobile-app", "/download/banknoteai.apk"):
        assert f"<code>{path}</code>" in page
    for text in ("No cookies, no JavaScript tracker", "deleted after 180 days", "kept for 14 days",
                 "deleted after 7 days", "without its query string", "no referrer", "fail2ban",
                 "You can object to this at any time", "Berliner Beauftragte", "named <code>session</code>",
                 "30 days after your last visit"):
        assert text in page, text


def test_the_privacy_policy_is_honest_about_email_and_providers(client):
    page = flat(client.get("/privacy"))
    assert "Zoho" not in page and "Google Cloud EMEA Limited" in page
    assert "We have set the EU as the data region for this account, so emails are stored there." in page
    assert "Access or processing outside the EU, in particular in the USA, cannot be ruled out entirely" in page
    assert "still pending" not in page
    assert "your chats, photos and other app data are not sent to our mailbox" in page
    assert "names, years and catalogue numbers" in page  # what the ranking step sends to the model
    assert "does not delete them" in page  # LangSmith records
    assert "stored under a pseudonym" in page and "deleted automatically after the day (UTC) ends" in page
    assert "The app itself keeps no request log" in page and "size limit" not in page
    assert "Data Privacy Framework provides an adequate level of protection only" in page


def test_the_signed_in_home_page_also_names_the_author_the_project_and_the_ai(client):
    sign_in(client, {"id": "user-1", "email": "ann@example.org", "name": "Ann Lee"})
    page = flat(client.get("/"))
    assert page.index("<h1>Welcome back, Ann</h1>") < page.index('An educational AI project by <a href="https://lozhkin.dev"')
    assert "free, non-commercial, experimental project" in page
    assert "You are talking to an artificial intelligence" in page and "Sign in with Google" not in page


def test_found_opens_a_catalog_record_with_a_button_and_keeps_the_attribution_as_text(client):
    from flask import render_template

    from types import SimpleNamespace

    entry = SimpleNamespace(chat_id="c1", kind="banknote", title="A chat", chat_deleted=False, items=[
        {"numista_id": "N#100", "item_id": "i1", "url": "https://en.numista.com/100", "title": "10 Dollars",
                        "pictures": [], "open_sources": []},
                       {"numista_id": "", "item_id": "i2", "url": "", "title": "An AI guess", "pictures": [],
                        "open_sources": []}])
    with client.application.test_request_context("/found"):
        page = " ".join(render_template("found.html", entries=[entry]).split())
    assert '<span class="source">Source: Numista · N#100</span>' in page
    assert ('<a class="numista-button" href="https://en.numista.com/100" target="_blank" rel="noopener noreferrer">'
            'Open on Numista') in page and page.count('class="numista-button"') == 1
    assert "our AI's suggestion, not verified in the catalog" in page
