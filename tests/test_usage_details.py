"""Who served a model call, and its cached and reasoning tokens: recorded when the answer says so, else unknown. The
answers here are HTTP bodies as OpenRouter sends them, read by the app's own chat model (no network)."""

import json
from uuid import uuid4

import httpx2
import pytest
from langchain_core.tools import tool
from openai import LengthFinishReasonError

from app.agent.llm import HistoryNotes, compact_schema, create_chat_model
from app.services import offers, usage
from tests.live.extended.diagnostics import CallLog
from tests.test_offers import Response, Session

FULL = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200, "cost": 0.0021,
        "prompt_tokens_details": {"cached_tokens": 600}, "completion_tokens_details": {"reasoning_tokens": 150}}
PLAIN = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200, "cost": 0.0021}


def body(provider="Google", used=None, content='{"notes": []}', finish="stop"):
    answer = {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "usage": used or FULL,
              "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content}}]}
    return answer | ({"provider": provider} if provider else {})


@pytest.fixture
def ask(monkeypatch):
    """ask(answer, how): one call of the app's chat model, answered with this HTTP body; the recorder that saw it."""
    def run(answer, how="text", recorder=None):
        monkeypatch.setattr(httpx2.Client, "send", lambda self, request, **options: httpx2.Response(
            200, json=answer, request=request))
        model = create_chat_model("k", "m", "https://or.example/v1", max_retries=0)
        recorder = recorder or usage.UsageRecorder()

        @tool
        def look(number: int) -> str:
            """Look."""
        model = {"text": model, "schema": model.with_structured_output(compact_schema(HistoryNotes)),
                 "tools": model.bind_tools([look])}[how]
        model.invoke("hello", config={"callbacks": [recorder], "metadata": {"usage_role": "analysis"}})
        return recorder
    return run


@pytest.mark.parametrize("how", ["text", "schema", "tools"])
def test_every_kind_of_call_records_provider_cached_and_reasoning_tokens(ask, how):
    [call] = ask(body(), how).calls
    assert (call.provider, call.tokens_cached, call.tokens_reasoning) == ("Google", 600, 150)
    assert (call.tokens_in, call.tokens_out, call.cost_usd) == (1000, 200, 0.0021)  # as before: they are parts of these


@pytest.mark.parametrize("used, provider, expected", [
    (PLAIN, None, (None, None, None)), (PLAIN, "Google", ("Google", None, None)),
    (PLAIN | {"prompt_tokens_details": None, "completion_tokens_details": {}}, "", (None, None, None)),
    (PLAIN | {"prompt_tokens_details": {"cached_tokens": 0}, "completion_tokens_details": {"reasoning_tokens": 0}},
     "Google", ("Google", 0, 0))])  # reported as none: known, not unknown
def test_what_the_answer_does_not_say_is_unknown_never_zero(ask, used, provider, expected):
    [call] = ask(body(provider, used)).calls
    assert (call.provider, call.tokens_cached, call.tokens_reasoning) == expected
    assert call.tokens_in == 1000 and call.cost_usd == 0.0021


def test_an_answer_cut_off_at_the_limit_keeps_them_too(ask):
    recorder = usage.UsageRecorder()
    with pytest.raises(LengthFinishReasonError):
        ask(body(content='{"notes": [', finish="length"), "schema", recorder)
    [call] = recorder.calls
    assert call.error and (call.provider, call.tokens_cached, call.tokens_reasoning) == ("Google", 600, 150)


def test_the_parts_are_never_added_to_the_totals(ask):
    recorder = ask(body())
    ask(body("Google AI Studio", PLAIN), recorder=recorder)
    summary = recorder.summary()
    assert (summary["tokens_in"], summary["tokens_out"], summary["cost_usd"]) == (2000, 400, 0.0042)
    role = summary["by_role"]["analysis"]
    assert (role["tokens_in"], role["tokens_out"], role["cost_usd"]) == (2000, 400, 0.0042)
    assert (role["tokens_cached"], role["cached_known_calls"]) == (600, 1)
    assert (role["tokens_reasoning"], role["reasoning_known_calls"]) == (150, 1)
    assert role["providers"] == {"Google": 1, "Google AI Studio": 1} and role["calls"] == 2


OLD = {"model_calls": 3, "tokens_in": 900, "tokens_out": 90, "cost_usd": 0.001, "cost_complete": True,
       "by_role": {"analysis": {"calls": 3, "tokens_in": 900, "tokens_out": 90, "ms": 5, "cost_usd": 0.001,
                                "errors": 0}}}


@pytest.mark.parametrize("old_first", [True, False])
def test_records_from_before_count_as_unknown_in_a_chats_total(ask, old_first):
    new = ask(body()).summary()
    total = {}
    for record in (OLD, new) if old_first else (new, OLD):
        total = usage.add(total, json.loads(json.dumps(record)))  # as PostgreSQL returns it
    role = total["by_role"]["analysis"]
    assert (total["tokens_in"], total["tokens_out"], total["cost_usd"]) == (1900, 290, pytest.approx(0.0031))
    assert role["calls"] == 4 and role["providers"] == {"unknown": 3, "Google": 1}
    assert (role["tokens_cached"], role["cached_known_calls"]) == (600, 1)


def test_a_total_of_old_records_only_says_unknown():
    role = usage.add(usage.add({}, OLD), OLD)["by_role"]["analysis"]
    assert role["tokens_cached"] is None and role["tokens_reasoning"] is None and role["cached_known_calls"] == 0
    assert role["providers"] == {"unknown": 6} and role["tokens_in"] == 1800


@pytest.mark.parametrize("answer, expected", [
    ({"provider": "Google", "usage": FULL}, ("Google", 600, 150)), ({"usage": PLAIN}, (None, None, None)),
    ({"provider": 5, "usage": PLAIN | {"prompt_tokens_details": "?"}}, (None, None, None))])
def test_the_web_search_through_openrouter_records_them(monkeypatch, answer, expected):
    recorder = usage.UsageRecorder()
    monkeypatch.setattr(offers, "dispatch_custom_event",
                        lambda name, data: recorder.on_custom_event(name, data, run_id=uuid4()))
    session = Session(Response(200, answer | {"choices": [{"message": {}}]}), Response(200, {"results": []}))
    search = offers.OfferSearch("t", "o", "https://or.example/v1", "m", session=session)
    search.openrouter("q", "DE")
    search.tavily("q", "DE")
    web, tavily = recorder.calls
    assert (web.provider, web.tokens_cached, web.tokens_reasoning) == expected and web.tokens_in == 1000
    assert (tavily.provider, tavily.tokens_cached, tavily.paid_by) == ("Tavily", None, "credits")


def test_the_developer_log_has_them_and_the_customer_page_does_not(chat, ask):
    chat.start()
    chat.service.usage.record("user-1", chat.id, ask(body()).summary())
    role = chat.service.developer_log(chat.id)["usage"]["by_role"]["analysis"]
    assert role["providers"] == {"Google": 1} and (role["tokens_cached"], role["tokens_reasoning"]) == (600, 150)
    reply = chat.say("what's the weather?", intent="off_topic")
    assert not {"by_role", "providers", "tokens_cached"} & set(reply["usage"]["message"])


def test_the_live_test_reports_record_them(ask):
    recorder = CallLog()
    ask(body(), recorder=recorder)
    assert {k: recorder.calls[0][k] for k in ("provider", "tokens_cached", "tokens_reasoning", "tokens_in")} == {
        "provider": "Google", "tokens_cached": 600, "tokens_reasoning": 150, "tokens_in": 1000}
