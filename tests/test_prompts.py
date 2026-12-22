"""The prompt loader (app/agent/prompts.py), the active version in logs and traces, and the comparison of versions.
That version 1.0.0 is what the Python constants were: tests/test_prompt_inputs.py."""

import shutil

import pytest

from app.agent import prompts, vision
from app.agent.service import ChatService, create_chat_service
from tests.live.extended.compare import compare

RELEASED = sorted(p.stem[1:] for p in prompts.FOLDER.glob("v*.yaml"))


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A folder of its own with version 1.0.0; the cache holds nothing of it afterwards."""
    shutil.copy(prompts.FOLDER / "v1.0.0.yaml", tmp_path)
    monkeypatch.setattr(prompts, "FOLDER", tmp_path)
    prompts.load.cache_clear()
    yield tmp_path
    prompts.load.cache_clear()


def new_version(folder, number, *changes):
    text = (folder / "v1.0.0.yaml").read_text(encoding="utf-8")
    for old, new in [("version: 1.0.0", f"version: {number}"), *changes]:
        assert text.count(old) >= 1, old
        text = text.replace(old, new, 1)
    (folder / f"v{number}.yaml").write_text(text, encoding="utf-8")


def test_every_released_version_is_valid():
    assert prompts.DEFAULT_VERSION in RELEASED
    for number in RELEASED:
        texts = prompts.load(number)
        assert set(prompts.PLACEHOLDERS) <= set(texts) and not any("<<" in text for text in texts.values())


def test_the_version_comes_from_the_environment_and_is_read_once(folder, monkeypatch):
    monkeypatch.delenv("PROMPT_VERSION", raising=False)
    assert prompts.version() == "1.0.0"
    monkeypatch.setenv("PROMPT_VERSION", "")  # an empty line in .env
    assert prompts.version() == "1.0.0"
    new_version(folder, "1.1.0", ("Write 1-3 sentences per item.", "Write 1-2 sentences per item."))
    monkeypatch.setenv("PROMPT_VERSION", "1.1.0")
    assert prompts.HISTORY_INTRO == "Write 1-2 sentences per item."
    (folder / "v1.1.0.yaml").unlink()
    assert prompts.HISTORY_INTRO == "Write 1-2 sentences per item."  # cached
    monkeypatch.setenv("PROMPT_VERSION", "1.0.0")
    assert prompts.HISTORY_INTRO == "Write 1-3 sentences per item."


def test_a_shared_text_changes_in_every_prompt_that_uses_it(folder, monkeypatch):
    new_version(folder, "2.0.0", ("Always write to the customer in English", "Write to the customer in English"))
    monkeypatch.setenv("PROMPT_VERSION", "2.0.0")
    for text in (prompts.QA_SYSTEM, prompts.CLARIFY_SYSTEM, prompts.HISTORY_SYSTEM, prompts.REVIEW_AGENT,
                 prompts.SEARCH_AGENT):
        assert prompts.CUSTOMER_LANGUAGE in text and "Always write to the customer" not in text


@pytest.mark.parametrize("change, message", [
    (("version: 1.1.0", "version: 1.2.0"), "not the file name's"),
    (("  HISTORY_INTRO: |-", "  HISTORY_INTRODUCTION: |-"), "HISTORY_INTRO, HISTORY_INTRODUCTION"),
    (("  HISTORY_INTRO: |-", "  HISTORY_DETAIL: |-"), "written twice: HISTORY_DETAIL"),
    (("Write 1-3 sentences per item.", ""), "HISTORY_INTRO has no text"),
    (("Write 1-3 sentences per item.", "Write {n} sentences."), "HISTORY_INTRO is used as it is"),
    (("for a customer who {task}", "for a customer"), "RANKING_AGENT uses the placeholders []"),
    (("for a customer who {task}", "for a customer who {tsak}"), "['tsak']"),
    (("for a customer who {task}", "for a customer who {task"), "RANKING_AGENT: "),
    (("<<CARD_ONLY>>", "<<CARDS_ONLY>>"), "unknown shared text <<CARDS_ONLY>>"),
    (("shared:", "common:"), "expected exactly"),
    (("prompts:", "prompts: ["), "v1.1.0.yaml"),
])
def test_a_broken_version_is_refused_with_what_to_fix(folder, change, message):
    new_version(folder, "1.1.0", change)
    with pytest.raises(prompts.PromptError) as error:
        prompts.load("1.1.0")
    assert message in str(error.value)


@pytest.mark.parametrize("number", ["9.9.9", "1.0", "latest", "../prompts/v1.0.0"])
def test_an_unknown_version_stops_the_start_and_names_the_available_ones(monkeypatch, number):
    monkeypatch.setenv("PROMPT_VERSION", number)
    with pytest.raises(prompts.PromptError, match=r"unknown PROMPT_VERSION .*available: .*1\.0\.0"):
        create_chat_service("key", "model", "https://or.example")


def test_an_unknown_name_is_an_ordinary_attribute_error():
    with pytest.raises(AttributeError):
        _ = prompts.QA_SYSTM


# --- Logs and traces ------------------------------------------------------------------------------------------------
def test_the_developer_log_names_the_active_version_and_the_one_each_turn_ran_with(chat, folder, monkeypatch):
    new_version(folder, "1.1.0")
    monkeypatch.setenv("PROMPT_VERSION", "1.0.0")
    chat.start()
    monkeypatch.setenv("PROMPT_VERSION", "1.1.0")  # the app was started again with another version
    chat.say("something old", intent="describe", criteria_update={"era": "old"})
    log = chat.service.developer_log(chat.id)
    assert log["settings"]["prompt_version"] == "1.1.0"
    assert [t["prompt_version"] for t in log["turns"]] == ["1.0.0", "1.0.0", "1.1.0"]


def test_langsmith_runs_carry_the_version(monkeypatch):
    monkeypatch.setenv("PROMPT_VERSION", "1.0.0")
    assert ChatService._trace_config("c-1")["metadata"] == {"thread_id": "c-1", "prompt_version": "1.0.0"}
    seen = []
    monkeypatch.setattr("langsmith.trace", lambda name, **run: seen.append(run["metadata"]))
    vision._metadata_run("vision_read_photo", {"metadata": {"thread_id": "c-1"}}, {})
    vision._metadata_run("vision_read_photo", None, {})
    assert seen == [{"prompt_version": "1.0.0", "thread_id": "c-1"}, {"prompt_version": "1.0.0"}]


# --- Comparing versions ---------------------------------------------------------------------------------------------
def report(version, model="m", rubric=5, **statuses):
    return {"model": model, "rubric_version": rubric, "prompt_version": version, "scenarios": [
        {"id": name, "fingerprint": "f", "status": status, "requests": 2, "tokens_in": 90, "tokens_out": 10,
         "cost_usd": 0.01} for name, status in statuses.items()]}


def test_versions_are_compared_on_the_scenarios_all_of_them_ran():
    text = "\n".join(compare([report("1.0.0", A1="PASS", A2="FAIL", A3="PASS"), report("1.0.0", A1="PASS", A2="PASS"),
                              report("1.1.0", A1="PASS", A2="PASS", A3="SKIPPED", A4="PASS")]))
    assert "2 identical scenarios compared, 2 left out" in text
    assert "1.0.0: PASS 3/4 judged, 4 rows (FAIL 1, PASS 3), 8 calls, 400 tokens, $0.0400" in text
    assert "1.1.0: PASS 2/2 judged" in text
    assert "A2: 1.0.0 FAIL PASS | 1.1.0 PASS" in text and "A1:" not in text


def test_a_changed_scenario_another_model_or_rubric_is_not_compared():
    changed = report("1.1.0", A1="PASS", A2="PASS")
    changed["scenarios"][0]["fingerprint"] = "other input"
    assert "1 identical scenarios compared, 2 left out" in "\n".join(compare([report("1.0.0", A1="PASS", A2="PASS"),
                                                                              changed]))
    for other in (report("1.1.0", model="n", A1="PASS"), report("1.1.0", rubric=4, A1="PASS"),
                  report("1.0.0", A1="PASS")):
        with pytest.raises(SystemExit):
            compare([report("1.0.0", A1="PASS"), other])
