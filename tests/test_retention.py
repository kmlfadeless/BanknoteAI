"""Automatic expiry and abuse limits: per-customer daily counters (pseudonymous, today only), expired app sign-ins,
the photos kept for the picture check, the janitor that runs these cleanups, the cap on running answers per customer,
the same-origin check for state-changing browser requests, and what the logs may contain. Synthetic data, fake
clocks, no network."""
import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app import create_app
from app.agent.memory import ShortTermMemory
from app.agent.service import BUSY_MESSAGE, ChatStateError
from app.agent.vision import RecentPhotos
from app.services import redaction
from app.services.app_tokens import InMemoryAppTokens
from app.services.quota import InMemoryModelAllowance, InMemoryQuota, QuotaPolicy, QuotaRefused, counter_key
from config import Config

GOOGLE_ID = "109876543210987654321"


# --- Daily counters -----------------------------------------------------------------------------------------------
def test_the_counter_key_is_a_stable_keyed_pseudonym():
    key = counter_key("secret", GOOGLE_ID)
    assert key == counter_key("secret", GOOGLE_ID) and key.startswith("p:") and GOOGLE_ID not in key
    assert key != counter_key("other secret", GOOGLE_ID) and key != counter_key("secret", GOOGLE_ID + "1")


def test_daily_counters_are_pseudonymous_survive_a_new_account_and_are_purged_the_next_day():
    day = [datetime(2026, 12, 20, 22, tzinfo=UTC)]
    quota = InMemoryQuota(QuotaPolicy(monthly_limit=1000, safety_reserve=0, user_daily_limit=2), now=lambda: day[0],
                          secret="s")
    allowance = InMemoryModelAllowance(3, now=lambda: day[0], secret="s")
    quota.reserve(GOOGLE_ID, "search")
    quota.reserve(GOOGLE_ID, "search")
    allowance.add(GOOGLE_ID, 3)
    assert all(GOOGLE_ID not in key for key, _ in [*quota._users, *allowance._used])
    # The account is removed and created again with the same Google account: the same counters apply today.
    with pytest.raises(QuotaRefused):
        quota.reserve(GOOGLE_ID, "search")
    with pytest.raises(QuotaRefused):
        allowance.check(GOOGLE_ID)
    quota.purge()
    allowance.purge()
    assert len(quota._users) == 1 and len(allowance._used) == 1  # today's are kept
    day[0] += timedelta(hours=3)  # the next UTC day
    quota.purge()
    allowance.purge()
    assert quota._users == {} and allowance._used == {}
    quota.reserve(GOOGLE_ID, "search")
    allowance.check(GOOGLE_ID)
    assert quota.status()["used_by_app"] == 3  # the monthly count is not touched by the purge


# --- App sign-ins ---------------------------------------------------------------------------------------------------
def test_expired_app_tokens_are_purged_with_their_name_and_email():
    now = [datetime(2026, 12, 1, tzinfo=UTC)]
    tokens = InMemoryAppTokens(now=lambda: now[0])
    old = tokens.issue({"id": "a", "email": "a@example.org", "name": "A"})
    now[0] += timedelta(days=60)
    fresh = tokens.issue({"id": "b", "email": "b@example.org", "name": "B"})
    now[0] += timedelta(days=31)
    tokens.purge_expired()
    assert [entry[0]["id"] for entry in tokens._tokens.values()] == ["b"]
    assert tokens.user_for(old) is None and tokens.user_for(fresh)["id"] == "b"


# --- Photos kept for the picture check ------------------------------------------------------------------------------
def test_photos_for_the_picture_check_expire_without_being_read_again():
    clock = [0.0]
    photos = RecentPhotos(clock=lambda: clock[0])
    photos.keep("chat-a", ["jpeg-a"])
    clock[0] = 1800
    photos.keep("chat-b", ["jpeg-b"])
    clock[0] = 3600  # chat-a is an hour old: gone on the next purge, though nobody asked for it again
    assert photos.purge() == 1 and "chat-a" not in photos._photos
    assert photos.of("chat-b") == ["jpeg-b"]  # still within its hour
    clock[0] = 5400
    photos.keep("chat-c", ["jpeg-c"])  # a new photo expires the others too
    assert set(photos._photos) == {"chat-c"}


def test_the_janitor_runs_every_cleanup_and_survives_a_failing_one(caplog):
    ran = {"photos": 0, "tokens": 0}

    def failing():
        raise OSError("database briefly unreachable")

    def count(name):
        return lambda: ran.__setitem__(name, ran[name] + 1)

    stop = ShortTermMemory().start_janitor(interval=0.01, also=(count("photos"), failing, count("tokens")))
    deadline = time.monotonic() + 5
    while min(ran.values()) < 3 and time.monotonic() < deadline:
        time.sleep(0.01)
    stop.set()
    assert min(ran.values()) >= 3 and "scheduled cleanup failed" in caplog.text


# --- Running answers per customer -----------------------------------------------------------------------------------
def test_a_customer_has_at_most_two_answers_running_at_once(chat, monkeypatch):
    release, started = threading.Event(), threading.Semaphore(0)

    def slow(*args, **kwargs):
        started.release()
        release.wait(5)
        return {"ok": True}

    monkeypatch.setattr(chat.service, "_run_one", slow)
    run = lambda user: chat.service._run(user, "c", None, lambda phase: True, "")  # noqa: E731
    threads = [threading.Thread(target=run, args=("user-1",)) for _ in range(2)]
    for thread in threads:
        thread.start()
    assert started.acquire(timeout=5) and started.acquire(timeout=5)
    with pytest.raises(ChatStateError) as refused:
        run("user-1")  # a third, e.g. many parallel requests to pass the daily check at once
    assert str(refused.value) == BUSY_MESSAGE
    other = threading.Thread(target=run, args=("user-2",))  # another customer is not affected
    other.start()
    assert started.acquire(timeout=5)
    release.set()
    for thread in [*threads, other]:
        thread.join(5)
    assert chat.service._running == {} and run("user-1") == {"ok": True}  # the slots are free again


# --- Same-origin check ----------------------------------------------------------------------------------------------
class WebConfig(Config):
    TESTING = True
    OPENROUTER_API_KEY = ""


@pytest.fixture
def web():
    return create_app(WebConfig).test_client()


@pytest.mark.parametrize("headers", [{"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "cross-site"},
                                     {"Sec-Fetch-Site": "same-site", "Origin": "https://interview.lozhkin.dev"}])
def test_state_changing_requests_from_other_sites_are_refused(web, headers):
    assert web.post("/logout", headers=headers).status_code == 403
    response = web.post("/api/account/clear", headers=headers)
    assert response.status_code == 403 and "did not come from this website" in response.get_json()["error"]


def test_own_pages_the_android_app_and_reads_are_not_affected(web):
    own = {"Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"}
    assert web.post("/logout", headers=own).status_code == 302
    assert web.post("/logout").status_code == 302  # no browser headers: no cookie-based forgery possible
    assert web.get("/", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 200  # a link from elsewhere
    # The app's calls carry a Bearer token (never the cookie): checked by the token, not by origin.
    assert web.post("/api/app/logout", headers={"Authorization": "Bearer x", "Origin": "https://evil.example"}) \
        .status_code == 401


# --- Logs -----------------------------------------------------------------------------------------------------------
def test_the_app_keeps_no_access_log_of_its_own():
    dockerfile = Path(__file__).resolve().parent.parent / "Dockerfile"
    if dockerfile.exists():  # not in the image (.dockerignore): checked in the repository's test runs
        command = next(line for line in dockerfile.read_text(encoding="utf-8").splitlines() if line.startswith("CMD"))
        assert "gunicorn" in command and "access-log" not in command


def test_validation_errors_lose_the_rejected_input_in_logs():
    from pydantic import BaseModel, ValidationError

    class Reading(BaseModel):
        year: int

    with pytest.raises(ValidationError) as error:
        Reading(year="my grandmother's note from Lviv, kept in a drawer")
    text = redaction.redact(str(error.value))
    assert "grandmother" not in text and "input_value=[REDACTED]" in text and "int_parsing" in text


def test_a_failed_chat_request_is_logged_by_route_not_by_chat_id(chat, caplog, monkeypatch):
    app = create_app(WebConfig)
    app.extensions["chat_service"] = chat.service
    client = app.test_client()
    with client.session_transaction() as session:
        session["user"] = {"id": "user-1", "email": "one@example.org", "name": "One"}

    def broken(*args, **kwargs):
        raise RuntimeError("provider failed")

    monkeypatch.setattr(chat.service, "send", broken)
    with caplog.at_level(logging.ERROR):
        response = client.post(f"/api/chat/{chat.id}/messages", json={"text": "a 20 hryvnia note"})
    assert response.status_code == 500
    assert "Chat request failed: POST /api/chat/<chat_id>/messages" in caplog.text and chat.id not in caplog.text
    assert "hryvnia" not in caplog.text
