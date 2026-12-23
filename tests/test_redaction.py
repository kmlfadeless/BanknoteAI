"""Synthetic sentinel secrets must never appear in exported developer logs, application logs, failure records or
traces. None of these values is a real credential."""

import io
import json
import logging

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


def test_traces_go_through_the_redacting_client(monkeypatch):
    """The shared LangSmith client is created with redacting hooks (captured here: no client, no network)."""
    from langsmith import run_trees

    seen = {}
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(run_trees, "get_cached_client", lambda **kwargs: seen.update(kwargs))
    assert redaction.install_tracing() is True
    assert set(seen) == {"hide_inputs", "hide_outputs", "hide_metadata", "anonymizer"}
    traced = {"messages": [TEXTS[1]], "metadata": {"email": SENTINELS["email"]}}
    assert all(leaked(json.dumps(hook(traced))) == [] for hook in seen.values())


# --- What a real LangSmith client would send (its HTTP request is replaced) -------------------------------------------
@pytest.fixture
def sent(monkeypatch):
    """The app's own client settings on a real client; `sent()`: every request body so far, as text."""
    import langsmith
    from langsmith import run_trees

    settings, bodies = {}, []
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(run_trees, "get_cached_client", lambda **kwargs: settings.update(kwargs))
    redaction.install_tracing()
    client = langsmith.Client(api_url="https://langsmith.invalid", api_key="x", auto_batch_tracing=False, **settings)

    def request(self, method, path, request_kwargs=None, **kwargs):
        bodies.append((request_kwargs or kwargs).get("data") or b"")
    monkeypatch.setattr(langsmith.Client, "request_with_retries", request)
    with langsmith.tracing_context(enabled=True, client=client):
        yield lambda: b"\n".join(bodies).decode("utf-8")


def test_the_error_of_a_traced_step_is_redacted_too(sent):
    from langsmith import traceable

    @traceable
    def step(question):
        raise ValueError(f"answer for {SENTINELS['email']} with {SENTINELS['openrouter']}")
    with pytest.raises(ValueError, match="answer for"):
        step(TEXTS[0])
    assert "ValueError" in sent() and "answer for" in sent() and leaked(sent()) == []


def test_a_metadata_only_step_tells_the_type_of_its_error_and_nothing_of_what_ran_inside(sent):
    from langsmith import traceable

    @traceable(name="inner_step")
    def inner(name):
        raise KeyError(name)
    with (pytest.raises(KeyError, match="50 Karbovantsiv"),  # the caller still gets the error itself
          redaction.metadata_run("ranking_agent", {"results": 3}, {"thread_id": "c-1"}) as span):
        span.add_outputs({"steps": 1})
        inner("50 Karbovantsiv")
    text = sent()
    assert "KeyError" in text and "ranking_agent" in text and "metadata_only" in text and '"results":3' in text
    assert "Karbovantsiv" not in text and "inner_step" not in text and "Traceback" not in text


def test_the_ranking_and_photo_steps_trace_no_names(sent):
    from langchain_core.messages import AIMessage

    from app.agent import ranking_agent, vision
    from app.tools import build_registry
    from app.tools.registry import ToolContext
    from tests.test_ranking_agent import design_score, job

    class Model:
        def __init__(self, answer):
            self.answer = answer

        def bind_tools(self, *args, **kwargs):
            return self

        def with_structured_output(self, schema):
            return self

        def invoke(self, messages, config=None):
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer
    registry = build_registry()
    context = ToolContext("u", "c", "describe", registry.enabled({}, {"catalog": "demo"}))
    done = AIMessage("", tool_calls=[{"name": "finish_ranking", "args": {"ranking": [{"number": 2, "reasons": []}]},
                                      "id": "a"}])
    ranked = job(photos=lambda: ["s"], picture_score=design_score(lambda links: 96 if "2a" in links[0] else 3))
    assert ranking_agent.run(Model(done), registry, context, ranked).outcome == "ranked"
    with pytest.raises(ValueError, match="1000 Hryven"):
        vision.VisionAnalyzer(Model(ValueError("could not parse: 1000 Hryven"))).read("AAAA", "banknote")
    text = sent()
    assert "ranking_agent" in text and "vision_read_photo" in text and "ValueError" in text
    assert "Hryven" not in text and "score_parameters\",\"run_type" not in text
    assert text.count('"run_type"') == text.count('"run_type":"chain"')  # the two steps, no tool or model runs
    assert not any(item.title in text for item in ranked.items.values())
