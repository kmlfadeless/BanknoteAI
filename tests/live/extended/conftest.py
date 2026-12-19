"""Only explicit extended items get report rows, including unstarted budget skips."""
import pytest

from app.services.redaction import redact_obj
from tests.live import budget
from .report import pending, summary, write_report


def pytest_collection_finish(session):
    for item in session.items:
        if getattr(item, "originalname", None) == "test_extended" and item.module.__name__ == "tests.live.extended.cases":
            item.extended_row = pending(item.callspec.params["case"])


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    result = yield
    report = result.get_result()
    if hasattr(item, "extended_row") and report.failed and item.extended_row["status"] != "FAIL":
        if not item.extended_row["issues"]:
            item.extended_row.update(status="ERROR", issues=["pytest " + call.when + " failed"],
                                     error={"category": "evaluation", "stage": "pytest " + call.when,
                                            "exception": None})


def pytest_sessionfinish(session, exitstatus):
    if session.config.option.collectonly:
        return
    rows = [item.extended_row for item in session.items if hasattr(item, "extended_row")]
    if not rows:
        return
    from .cases import MODEL

    for row in rows:
        if row["status"] == "SKIPPED" and not row["issues"]:
            row["issues"] = ["budget stop" if budget.EXHAUSTED else "not executed"]
    rows = redact_obj(rows)
    path = write_report(rows, redact_obj(MODEL))
    terminal = session.config.pluginmanager.getplugin("terminalreporter")
    if terminal:
        terminal.section("Extended evaluation")
        for line in summary(rows):
            terminal.write_line(line)
        terminal.write_line(str(path.relative_to(session.config.rootpath)))
