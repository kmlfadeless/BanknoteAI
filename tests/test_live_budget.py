"""The live tests' request budget (tests/live/budget.py), checked offline on a temporary counter file: it never
touches the real counter and sends no request."""

import json
import threading
import uuid
from datetime import datetime
from pathlib import Path

import pytest

from tests.live import budget

pytest_plugins = ["pytester"]


class Clock:
    def __init__(self, text):
        self.at = datetime.fromisoformat(text).replace(tzinfo=budget.BERLIN)

    def __call__(self):
        return self.at


@pytest.fixture
def counter(tmp_path, monkeypatch):
    path = tmp_path / "budget.json"
    monkeypatch.setattr(budget, "FILE", path)
    monkeypatch.setattr(budget, "LOCK_WAIT", 0.5)
    monkeypatch.setattr(budget, "EXHAUSTED", None)
    monkeypatch.setattr(budget, "RUN", {"requests": 0, "errors": 0, "cost_usd": 0.0, "cost_unknown_calls": 0,
                                        "by_stage": {}})
    monkeypatch.setattr(budget, "daily_limit", lambda: 100)
    monkeypatch.setattr(budget, "run_limit", lambda: 50)
    clock = Clock("2026-12-18T13:00:00")
    monkeypatch.setattr(budget, "now", clock)
    return path


def new_run(monkeypatch):
    """A new test run: a new process has a fresh run count."""
    monkeypatch.setattr(budget, "EXHAUSTED", None)
    monkeypatch.setattr(budget, "RUN", {"requests": 0, "errors": 0, "cost_usd": 0.0, "cost_unknown_calls": 0,
                                        "by_stage": {}})


def start(handler=None):
    (handler or budget.LiveBudget()).on_chat_model_start({}, [[]], run_id=uuid.uuid4(), metadata={})


def saved(path):
    return json.loads(path.read_text())


# --- Limits ---------------------------------------------------------------------------------------------------------------
def test_the_run_limit_stops_a_run_and_a_new_run_continues_within_the_day(counter, monkeypatch):
    monkeypatch.setattr(budget, "run_limit", lambda: 2)
    start(), start()
    with pytest.raises(budget.LiveBudgetExhausted, match="per-run"):
        start()
    assert budget.EXHAUSTED and saved(counter)["day"]["requests"] == 2
    with pytest.raises(budget.LiveBudgetExhausted):  # the stopped run stays stopped
        start()
    new_run(monkeypatch)
    start()
    assert saved(counter)["day"]["requests"] == 3 and saved(counter)["lifetime"]["requests"] == 3


def test_the_daily_limit_holds_across_runs(counter, monkeypatch):
    monkeypatch.setattr(budget, "daily_limit", lambda: 3)
    start(), start()
    new_run(monkeypatch)
    start()
    with pytest.raises(budget.LiveBudgetExhausted, match="daily"):
        start()
    assert saved(counter)["day"]["requests"] == 3


def test_the_day_renews_at_midnight_in_berlin_not_utc(counter, monkeypatch):
    monkeypatch.setattr(budget, "daily_limit", lambda: 1)
    budget.now.at = datetime.fromisoformat("2026-12-18T23:30:00").replace(tzinfo=budget.BERLIN)
    start()
    new_run(monkeypatch)
    budget.now.at = datetime.fromisoformat("2026-12-18T23:59:59").replace(tzinfo=budget.BERLIN)  # 22:59 UTC
    with pytest.raises(budget.LiveBudgetExhausted):  # no reset to get past an exhausted budget
        start()
    new_run(monkeypatch)
    budget.now.at = datetime.fromisoformat("2026-12-19T00:00:01").replace(tzinfo=budget.BERLIN)  # 23:00 UTC
    start()
    data = saved(counter)
    assert data["day"] == {"date": "2026-12-19", "requests": 1}
    assert data["days"] == {"2026-12-18": 1} and data["lifetime"]["requests"] == 2  # history kept


def test_the_limits_come_from_the_configuration():
    limits = budget.SETTINGS.limits.live_tests
    assert (budget.daily_limit(), budget.run_limit()) == (limits.daily, limits.per_run) == (100, 50)
    # An invalid limit stops the import of config.py, so no request is sent: tests/test_config.py.


# --- Manual reset -------------------------------------------------------------------------------------------------------
def test_a_manual_reset_needs_confirmation_keeps_lifetime_and_is_recorded(counter, monkeypatch):
    monkeypatch.setattr(budget, "daily_limit", lambda: 2)
    start(), start()
    with pytest.raises(PermissionError):
        budget.reset_today("")
    with pytest.raises(PermissionError):
        budget.reset_today("y")
    assert saved(counter)["day"]["requests"] == 2 and saved(counter)["resets"] == []
    budget.reset_today("yes")
    data = saved(counter)
    assert data["day"]["requests"] == 0 and data["lifetime"]["requests"] == 2
    assert data["resets"] == [{"at": "2026-12-18T13:00:00+01:00", "date": "2026-12-18", "requests_before": 2,
                               "by": "manual"}]
    new_run(monkeypatch)
    start()
    assert saved(counter)["day"]["requests"] == 1


def test_the_command_line_shows_usage_and_refuses_an_unconfirmed_reset(counter, capsys):
    start()
    assert budget.main(["show"]) == 0
    shown = capsys.readouterr().out
    assert "1 of 100 requests used, 99 remaining" in shown and "Per-run limit: 50" in shown
    assert budget.main(["reset"]) == 2 and saved(counter)["day"]["requests"] == 1
    assert budget.main(["reset", "--confirm", "yes"]) == 0 and saved(counter)["day"]["requests"] == 0


# --- Statistics ----------------------------------------------------------------------------------------------------------
def test_tokens_and_reported_cost_are_kept_per_stage(counter):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, LLMResult

    handler, run_id = budget.LiveBudget(), uuid.uuid4()
    handler.on_chat_model_start({}, [[]], run_id=run_id, metadata={"langgraph_node": "identify_item"})
    message = AIMessage("x", usage_metadata={"input_tokens": 900, "output_tokens": 80, "total_tokens": 980,
                                             "output_token_details": {"reasoning": 5}},
                        response_metadata={"token_usage": {"cost": 0.0012}})
    handler.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run_id)
    life = saved(counter)["lifetime"]
    assert life["by_stage"]["identification"] == {"calls": 1, "tokens_in": 900, "tokens_out": 80, "reasoning": 5,
                                                  "cost_usd": 0.0012}
    assert life["cost_usd"] == 0.0012 and budget.RUN["cost_usd"] == 0.0012


def test_a_version_1_counter_is_migrated_without_losing_history(counter, monkeypatch):
    old = {"limit": 50, "requests": 50, "errors": 1, "by_stage": {"identification": {"calls": 17, "tokens_in": 9,
                                                                                    "tokens_out": 8}},
           "calls": [["identification", 9, 8, 0, 0]]}
    counter.write_text(json.dumps(old))
    with pytest.raises(budget.LiveBudgetExhausted):  # undated old requests count as today's: the safe side
        monkeypatch.setattr(budget, "daily_limit", lambda: 50)
        start()
    data = saved(counter)
    assert data["version"] == 2 and data["lifetime"]["requests"] == 50 and data["lifetime"]["errors"] == 1
    assert data["lifetime"]["by_stage"] == old["by_stage"] and data["calls"] == old["calls"]
    assert data["day"] == {"date": "2026-12-18", "requests": 50} and data["migrated_from"]["requests"] == 50


# --- Fail closed and concurrency ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("content", ["{not json", "[]", '{"requests": "41"}', '{"requests": -1}', "",
                                     '{"version": 2, "day": {"date": "2026-12-18"}}',
                                     '{"version": 3, "requests": 1}'])
def test_a_corrupted_counter_fails_closed(counter, content):
    counter.write_text(content)
    with pytest.raises(budget.LiveBudgetUnavailable):
        start()
    assert counter.read_text() == content  # left as it was, for a person to look at
    assert budget.main(["show"]) == 3 and budget.main(["reset", "--confirm", "yes"]) == 3
    assert counter.read_text() == content


def test_a_held_lock_fails_closed(counter):
    budget._lock_path().write_text("")
    with pytest.raises(budget.LiveBudgetUnavailable):
        start()
    assert not counter.exists()


def test_concurrent_runs_never_exceed_the_daily_limit(counter, monkeypatch):
    monkeypatch.setattr(budget, "daily_limit", lambda: 20)
    monkeypatch.setattr(budget, "run_limit", lambda: 1000)
    monkeypatch.setattr(budget, "LOCK_WAIT", 10.0)
    granted, refused = [], []

    def run():  # separate handlers; only the file lock and the day's count in common
        handler = budget.LiveBudget()
        for _ in range(10):
            try:
                start(handler)
                granted.append(1)
            except budget.LiveBudgetExhausted:
                refused.append(1)

    threads = [threading.Thread(target=run) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(granted) == 20 and len(refused) == 40
    assert saved(counter)["day"]["requests"] == 20 and saved(counter)["lifetime"]["requests"] == 20
    assert not budget._lock_path().exists() and not list(counter.parent.glob("*.tmp"))


# --- A spent budget stops a live run cleanly, apart from functional failures --------------------------------------
LIVE_CONFTEST = (Path(__file__).parent / "live" / "conftest.py").read_text(encoding="utf-8")


def run_live_suite(pytester, monkeypatch, tests):
    monkeypatch.setenv("LIVE_BUDGET_FILE", str(pytester.path / "budget.json"))
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parents[1]))
    pytester.makeconftest(LIVE_CONFTEST + "\nbudget.run_limit = lambda: 1\n")
    pytester.makepyfile(test_suite=tests)
    return pytester.runpytest_subprocess("-p", "no:cacheprovider")


def test_a_spent_budget_stops_the_run_and_is_not_a_functional_failure(pytester, monkeypatch):
    result = run_live_suite(pytester, monkeypatch, """
from tests.live import budget

def test_1_uses_the_only_request():
    budget.reserve()

def test_2_runs_out_and_the_app_swallows_it():
    try:
        budget.reserve()
    except budget.LiveBudgetExhausted:
        pass  # like the application's non-fatal hypothesis call
    assert False, "would look like a functional failure"

def test_3_never_runs():
    raise AssertionError("must be skipped")
""")
    assert result.ret == 10
    result.assert_outcomes(passed=1, skipped=1)  # stopped after the interrupted test
    result.stdout.fnmatch_lines(["*STOPPED BY THE BUDGET (not a functional failure)*per-run limit*",
                                 "*interrupted: test_suite.py::test_2_runs_out_and_the_app_swallows_it*",
                                 "*Functional failures: 0*"])


def test_functional_failures_are_reported_apart_from_the_budget(pytester, monkeypatch):
    result = run_live_suite(pytester, monkeypatch, """
from tests.live import budget

def test_1_a_real_failure():
    assert False, "a functional failure"

def test_2_spends_the_budget():
    budget.reserve()
    budget.reserve()
""")
    assert result.ret == 1
    result.assert_outcomes(failed=1, skipped=1)
    result.stdout.fnmatch_lines(["*STOPPED BY THE BUDGET*", "*Functional failures: 1*"])
