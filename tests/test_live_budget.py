"""The live tests' request budget (tests/live/budget.py), checked offline on a temporary counter file: it never
touches the real counter and sends no request."""

import json
import threading
import uuid

import pytest

from tests.live import budget


@pytest.fixture
def counter(tmp_path, monkeypatch):
    path = tmp_path / "budget.json"
    monkeypatch.setattr(budget, "FILE", path)
    monkeypatch.setattr(budget, "LOCK_WAIT", 0.5)
    return path


def start(handler):
    handler.on_chat_model_start({}, [[]], run_id=uuid.uuid4(), metadata={})


def test_the_limit_is_checked_before_each_request_and_the_count_persists(counter, monkeypatch):
    monkeypatch.setattr(budget, "LIMIT", 2)
    handler = budget.LiveBudget()
    start(handler)
    start(handler)
    with pytest.raises(budget.LiveBudgetExhausted):
        start(handler)
    assert json.loads(counter.read_text())["requests"] == 2
    with pytest.raises(budget.LiveBudgetExhausted):  # a new run (a new handler) continues from the file
        start(budget.LiveBudget())


def test_an_existing_count_is_kept(counter, monkeypatch):
    counter.write_text(json.dumps({"requests": 41, "errors": 1, "by_stage": {}}))
    monkeypatch.setattr(budget, "LIMIT", 41)
    with pytest.raises(budget.LiveBudgetExhausted):
        start(budget.LiveBudget())
    assert json.loads(counter.read_text())["requests"] == 41


@pytest.mark.parametrize("content", ["{not json", "[]", '{"requests": "41"}', '{"requests": -1}', ""])
def test_a_corrupted_counter_fails_closed(counter, content):
    counter.write_text(content)
    with pytest.raises(budget.LiveBudgetUnavailable):
        start(budget.LiveBudget())
    assert counter.read_text() == content  # left as it was, for a person to look at


def test_a_held_lock_fails_closed(counter):
    budget._lock_path().write_text("")
    with pytest.raises(budget.LiveBudgetUnavailable):
        start(budget.LiveBudget())
    assert not counter.exists()


def test_concurrent_runs_never_exceed_the_limit(counter, monkeypatch):
    monkeypatch.setattr(budget, "LIMIT", 20)
    monkeypatch.setattr(budget, "LOCK_WAIT", 10.0)
    granted, refused = [], []

    def run():  # each thread is a separate run: its own handler, only the file lock in common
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
    assert json.loads(counter.read_text())["requests"] == 20
    assert not budget._lock_path().exists() and not list(counter.parent.glob("*.tmp"))
