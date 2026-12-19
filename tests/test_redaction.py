"""Synthetic sentinel secrets must never appear in exported developer logs, application logs, failure records or
traces. None of these values is a real credential."""

import io
import json
import logging
from pathlib import Path

import pytest

from app.agent import devlog
from app.services import failures, redaction
from tests.test_graph import LIST

SENTINELS = {
    "openrouter": "sk-or-v1-SENTINELSECRET0123456789abcdef",
    "langsmith": "lsv2_pt_SENTINEL0123456789abcdef",
    "access": "ya29.SENTINELACCESSTOKEN0123",
    "refresh": "1//SENTINELREFRESHTOKEN0123",
    "id_token": "eyJSENTINELHEAD01.eyJSENTINELBODY02.SENTINELSIG0003",
    "client_secret": "GOCSPX-SENTINELCLIENT0123",
    "oauth_code": "4/0SENTINELAUTHCODE0123",
    "oauth_state": "SENTINELSTATE0123",
    "db_password": "SENTINELDBPASSWORD",
    "cookie": "SENTINELCOOKIE0123",
    "email": "customer.sentinel@example.org",
    "numista": "SENTINELNUMISTAKEY0123",
}
TEXTS = [
    f"Authorization: Bearer {SENTINELS['openrouter']}",
    f"my key is {SENTINELS['openrouter']} and langsmith {SENTINELS['langsmith']}",
    f"token {SENTINELS['access']} refresh {SENTINELS['refresh']} id {SENTINELS['id_token']}",
    f"client_secret={SENTINELS['client_secret']}",
    f"GET /auth/callback?code={SENTINELS['oauth_code']}&state={SENTINELS['oauth_state']} HTTP/1.1",
    f"postgresql://banknote:{SENTINELS['db_password']}@db:5432/banknote",
    f"Cookie: session={SENTINELS['cookie']}",
    f"write to me at {SENTINELS['email']}",
]


def leaked(text: str) -> list[str]:
    return [name for name, value in SENTINELS.items() if value in text]


@pytest.fixture(autouse=True)
def secret_env(monkeypatch):
    monkeypatch.setenv("NUMISTA_API_KEY", SENTINELS["numista"])


@pytest.mark.parametrize("text", TEXTS)
def test_every_recognisable_credential_is_redacted(text):
    assert leaked(redaction.redact(text)) == []


def test_secret_environment_values_are_redacted_wherever_they_appear():
    assert leaked(redaction.redact(f"https://api.example/v3?x={SENTINELS['numista']}")) == []


def test_token_counts_and_costs_are_not_mistaken_for_credentials():
    usage = {"tokens_in": 1234, "tokens_out": 56, "cost_usd": 0.0012, "model": "provider/model-x", "ms": 830}
    assert redaction.redact_obj(usage) == usage


def test_sensitive_keys_are_masked_in_objects():
    data = {"headers": {"Authorization": "x"}, "user_id": "google-123", "email": "a@b.c", "nested": [
        {"access_token": "abc12345", "kept": "plain text"}]}
    out = redaction.redact_obj(data)
    assert out["headers"] == redaction.MASK and out["user_id"] == redaction.MASK
    assert out["nested"][0] == {"access_token": redaction.MASK, "kept": "plain text"}


def test_the_developer_export_holds_no_secret_and_no_account_identity(chat):
    chat.start()
    chat.say(" ".join(TEXTS), intent="describe", criteria_update=LIST)
    failures.record(chat.id, "/api/chat/<chat_id>/messages", RuntimeError(SENTINELS["openrouter"]))
    log = chat.service.developer_log(chat.id)
    text = devlog.to_json(log)
    assert leaked(text) == []
    assert "user-1" not in text and log["customer"] == devlog.CUSTOMER  # the account id is never exported
    assert log["failures"][-1]["error_type"] == "RuntimeError"
    assert "usage" in log and set(log["final_state"]) <= set(devlog.STATE_FIELDS)
    assert all(set(r) <= set(devlog.RESULT_FIELDS) for r in log["results"])
    assert '"score"' not in text and "side_mismatch" not in text


def test_logs_and_tracebacks_are_redacted():
    stream = io.StringIO()
    logger = logging.getLogger("tests.redaction")
    handler = logging.StreamHandler(stream)
    logger.addHandler(handler)
    logger.propagate = False
    try:
        redaction.install_logging(("tests.redaction",))
        logger.warning("request %s", TEXTS[4])
        try:
            raise ValueError(f"provider said: invalid key {SENTINELS['openrouter']}")
        except ValueError:
            logger.exception("call failed with %s", SENTINELS["email"])
    finally:
        logger.removeHandler(handler)
    output = stream.getvalue()
    assert "Traceback" in output and leaked(output) == []


def test_records_of_any_logger_are_redacted_even_without_wrapped_handlers():
    """A module logger whose handler was added after install_logging (or Python's last-resort handler)."""
    redaction.install_logging(())
    stream = io.StringIO()
    logger = logging.getLogger("tests.redaction.late")
    handler = logging.StreamHandler(stream)  # plain formatter, never wrapped
    logger.addHandler(handler)
    logger.propagate = False
    try:
        logger.warning("GET %s", TEXTS[4])
        try:
            raise RuntimeError(SENTINELS["refresh"])
        except RuntimeError:
            logger.exception("failed for %s", SENTINELS["email"])
    finally:
        logger.removeHandler(handler)
    output = stream.getvalue()
    assert "Traceback" in output and leaked(output) == []


def test_failure_records_keep_the_type_only():
    failures.record("chat-x", "/route", RuntimeError(f"boom {SENTINELS['access']}"))
    assert leaked(json.dumps(failures.of_chat("chat-x"))) == []


def test_the_gunicorn_access_format_has_no_query_string_or_referrer():
    fmt = redaction.GUNICORN_ACCESS_FORMAT
    assert "%(r)s" not in fmt and "%(q)s" not in fmt and "%(f)s" not in fmt and "%(U)s" in fmt
    dockerfile = Path(__file__).resolve().parent.parent / "Dockerfile"
    if dockerfile.exists():  # not in the image (.dockerignore): checked in the repository's test runs
        assert fmt.replace('"', '\\"') in dockerfile.read_text(encoding="utf-8")


def test_traces_go_through_the_redacting_client(monkeypatch):
    """The shared LangSmith client is created with redacting hooks (captured here: no client, no network)."""
    from langsmith import run_trees

    seen = {}
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(run_trees, "get_cached_client", lambda **kwargs: seen.update(kwargs))
    assert redaction.install_tracing() is True
    assert set(seen) == {"hide_inputs", "hide_outputs", "hide_metadata"}
    traced = {"messages": [TEXTS[1]], "metadata": {"email": SENTINELS["email"]}}
    assert all(leaked(json.dumps(hook(traced))) == [] for hook in seen.values())
