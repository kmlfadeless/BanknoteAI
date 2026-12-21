"""The signed-out home page and the legal pages: authorship, the educational and AI notices, the links next to Google
sign-in, the legal notice in the footer, and the facts the Privacy Policy must state (Matomo, logs, Zoho)."""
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
    assert response.status_code == 200
    return " ".join(response.get_data(as_text=True).split())


def test_the_signed_out_home_page_names_the_author_the_project_and_the_ai(client):
    page = flat(client.get("/"))
    heading = page.index("<h1>What is this banknote?</h1>")
    byline = page.index('An educational AI project by <a href="https://lozhkin.dev"')
    assert heading < byline < page.index("Upload a photo of a banknote")
    assert "free, non-commercial, experimental project" in page and "AI Engineering programme at Turing College" in page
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
    assert "currently stored in Zoho's data centres in the United States" in page
    assert "still pending" in page and "not concluded an agreement with Zoho" in page
    assert "your chats, photos and other app data are not sent to Zoho" in page
    assert "names, years and catalogue numbers" in page  # what the ranking step sends to the model
    assert "does not delete them" in page  # LangSmith records
    assert "stored under a pseudonym" in page and "deleted automatically after the day (UTC) ends" in page
    assert "The app itself keeps no request log" in page and "size limit" not in page
    assert "Data Privacy Framework provides an adequate level of protection only" in page
