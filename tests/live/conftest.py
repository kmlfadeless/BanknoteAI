"""Live runs stop cleanly when the request budget is spent, and say so apart from functional failures.

The application may swallow a refused model call (a failed hypothesis call is not fatal there), so a test during
which the budget ran out is not judged: it is reported as stopped by the budget, never as a functional failure.
Every later test is skipped. The run ends with its own usage and exit code 10 when the budget stopped it and nothing
failed functionally (exit code 1 when something did).
"""

import pytest

from tests.live import budget

BUDGET_EXIT = 10
_stopped: list[str] = []
_BEFORE = pytest.StashKey[object]()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    if budget.EXHAUSTED:
        pytest.skip(f"live budget exhausted: {budget.EXHAUSTED}")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    if call.when == "setup":
        item.stash[_BEFORE] = budget.EXHAUSTED  # was the budget already spent when this test started?
    outcome = yield
    report = outcome.get_result()
    if call.when == "call" and budget.EXHAUSTED and item.stash.get(_BEFORE, None) is None:
        report.outcome = "skipped"  # ran out during this test: its result says nothing about the application
        report.longrepr = (str(item.path), item.location[1] or 0, f"stopped by the live budget: {budget.EXHAUSTED}")
        _stopped.append(item.nodeid)
        item.session.shouldstop = f"live budget exhausted: {budget.EXHAUSTED}"


def pytest_terminal_summary(terminalreporter):
    if not budget.RUN["requests"] and not budget.EXHAUSTED:
        return
    terminalreporter.section("live LLM budget")
    terminalreporter.write_line(budget.run_report())
    if budget.EXHAUSTED:
        terminalreporter.write_line(f"STOPPED BY THE BUDGET (not a functional failure): {budget.EXHAUSTED}")
        for nodeid in _stopped:
            terminalreporter.write_line(f"  interrupted: {nodeid}")
    failed = terminalreporter.stats.get("failed", [])
    terminalreporter.write_line(f"Functional failures: {len(failed)}")


def pytest_sessionfinish(session, exitstatus):
    if budget.EXHAUSTED:  # the budget ended the run: 1 if something failed functionally, else BUDGET_EXIT
        session.exitstatus = 1 if session.testsfailed else BUDGET_EXIT
