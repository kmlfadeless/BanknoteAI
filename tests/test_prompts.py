"""The prompt loader (app/agent/prompts.py), the active version in logs and traces, and the comparison of versions.
That version 1.0.0 is what the Python constants were: tests/test_prompt_inputs.py."""

import shutil
from contextlib import nullcontext

import pytest

import config
from app.agent import prompts, vision
from app.agent.service import ChatService
from tests.live.extended.compare import compare

RELEASED = prompts.available()


def use(monkeypatch, number):
    """Makes a version the active one."""
    selected = config.PromptSettings.model_construct(version=number)
    monkeypatch.setattr(config, "SETTINGS", config.SETTINGS.model_copy(update={"prompts": selected}))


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
    assert config.load_settings(local=False).prompts.version in RELEASED
    for number in RELEASED:
        texts = prompts.load(number)
        assert set(prompts.contract(number)) <= set(texts) and not any("<<" in text for text in texts.values())


def test_the_version_comes_from_the_configuration_and_is_read_once(folder, monkeypatch):
    use(monkeypatch, "1.0.0")
    assert prompts.version() == "1.0.0"
    new_version(folder, "1.1.0", ("Write 1-3 sentences per item.", "Write 1-2 sentences per item."))
    use(monkeypatch, "1.1.0")
    assert prompts.HISTORY_INTRO == "Write 1-2 sentences per item."
    (folder / "v1.1.0.yaml").unlink()
    assert prompts.HISTORY_INTRO == "Write 1-2 sentences per item."  # cached
    use(monkeypatch, "1.0.0")
    assert prompts.HISTORY_INTRO == "Write 1-3 sentences per item."


def test_a_shared_text_changes_in_every_prompt_that_uses_it(folder, monkeypatch):
    new_version(folder, "2.0.0", ("Always write to the customer in English", "Write to the customer in English"))
    use(monkeypatch, "2.0.0")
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
    (("for a customer who {task}", "for a customer who {task:{missing}}"), "write {task} without a format"),
    (("for a customer who {task}", "for a customer who {task:>9q}"), "write {task} without a format"),
    (("for a customer who {task}", "for a customer who {task!r}"), "write {task} without a format"),
    (("for a customer who {task}", "for a customer who {task}, {task:d}"), "write {task} without a format"),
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
def test_an_unknown_version_is_refused_and_the_available_ones_are_named(number):
    with pytest.raises(prompts.PromptError, match=r"unknown prompt version .*available: .*1\.0\.0"):
        prompts.load(number)


def test_every_accepted_prompt_can_be_filled_in():
    for number in RELEASED:
        for name, fields in prompts.contract(number).items():
            prompts.load(number)[name].format(**dict.fromkeys(fields.split(), "x"))


# --- Versions stay as they are when the code asks for more ----------------------------------------------------------
def test_an_older_version_needs_no_edit_when_a_newer_one_gets_placeholders(folder, monkeypatch):
    before = dict(prompts.load("1.0.0"))
    monkeypatch.setattr(prompts, "CONTRACTS", prompts.CONTRACTS | {
        "1.10.0": {"RANKING_AGENT": "task tone", "HISTORY_INTRO": "length"},  # one more; a first one
        "1.11.0": {"RANKING_AGENT": "tone"}})  # one dropped again
    new_version(folder, "1.10.0", ("for a customer who {task}", "for a customer who {task}, {tone}"),
                ("Write 1-3 sentences per item.", "Write {length} per item."))
    new_version(folder, "1.11.0", ("for a customer who {task}", "in a {tone} way"),
                ("Write 1-3 sentences per item.", "Write {length} per item."))
    new_version(folder, "1.9.0")  # older than the new contract: 1.10.0 is later than 1.9.0, not a decimal number
    prompts.load.cache_clear()
    assert prompts.available() == ["1.0.0", "1.9.0", "1.10.0", "1.11.0"]
    assert dict(prompts.load("1.0.0")) == before and prompts.load("1.9.0")
    # The code gives every version all values; an older one uses what it knows, so its model input does not change.
    values = {"task": "wants a note.", "tone": "calm", "length": "two lines"}
    first = prompts.load("1.0.0")
    assert first["RANKING_AGENT"].format(**values) == before["RANKING_AGENT"].format(task="wants a note.")
    assert first["HISTORY_INTRO"].format(**values) == before["HISTORY_INTRO"]  # no braces: formatting changes nothing
    assert "calm" in prompts.load("1.10.0")["RANKING_AGENT"].format(**values)
    assert "wants a note" not in prompts.load("1.11.0")["RANKING_AGENT"].format(**values)


def test_a_newer_version_must_use_the_placeholders_of_its_time(folder, monkeypatch):
    monkeypatch.setattr(prompts, "CONTRACTS", prompts.CONTRACTS | {"1.1.0": {"RANKING_AGENT": "task tone"}})
    new_version(folder, "1.1.0")
    with pytest.raises(prompts.PromptError, match=r"RANKING_AGENT uses the placeholders \['task'\]"):
        prompts.load("1.1.0")


def test_an_unknown_name_is_an_ordinary_attribute_error():
    with pytest.raises(AttributeError):
        _ = prompts.QA_SYSTM


# --- Logs and traces ------------------------------------------------------------------------------------------------
def test_the_developer_log_names_the_active_version_and_the_one_each_turn_ran_with(chat, folder, monkeypatch):
    new_version(folder, "1.1.0")
    use(monkeypatch, "1.0.0")
    chat.start()
    use(monkeypatch, "1.1.0")  # the app was started again with another version
    chat.say("something old", intent="describe", criteria_update={"era": "old"})
    log = chat.service.developer_log(chat.id)
    assert log["settings"]["prompt_version"] == "1.1.0"
    assert [t["prompt_version"] for t in log["turns"]] == ["1.0.0", "1.0.0", "1.1.0"]


def test_langsmith_runs_carry_the_version(monkeypatch):
    use(monkeypatch, "1.0.0")
    assert ChatService._trace_config("c-1")["metadata"] == {"thread_id": "c-1", "prompt_version": "1.0.0"}
    seen = []
    monkeypatch.setattr("langsmith.trace", lambda name, **run: seen.append(run["metadata"]) or nullcontext())
    for caller in ({"metadata": {"thread_id": "c-1"}}, None):
        with vision._metadata_run("vision_read_photo", caller, {}):
            pass
    assert seen == [{"prompt_version": "1.0.0", "thread_id": "c-1"}, {"prompt_version": "1.0.0"}]


# --- Comparing versions ---------------------------------------------------------------------------------------------
def report(version, model="m", rubric=5, **statuses):
    return {"model": model, "rubric_version": rubric, "prompt_version": version, "scenarios": [
        {"id": name, "fingerprint": "0123456789abcdef", "status": status, "requests": 2, "tokens_in": 90, "tokens_out": 10,
         "cost_usd": 0.01} for name, status in statuses.items()]}


def test_versions_are_compared_on_the_scenarios_all_of_them_ran():
    text = "\n".join(compare([report("1.0.0", A1="PASS", A2="FAIL", A3="PASS"), report("1.0.0", A1="PASS", A2="PASS"),
                              report("1.1.0", A1="PASS", A2="PASS", A3="SKIPPED", A4="PASS")]))
    assert "2 identical scenarios compared, 2 left out" in text
    assert "1.0.0: mean PASS rate per scenario 75.0%, PASS 3/4 judged, 4 rows (FAIL 1, PASS 3), 8 calls, 400 tokens, $0.0400" in text
    assert "1.1.0: mean PASS rate per scenario 100.0%, PASS 2/2 judged" in text
    assert "A2: 1.0.0 PASS 1/2, FAIL 1/2 | 1.1.0 PASS 1/1" in text and "A1:" not in text


def repeated(version, passed, runs, name="A1"):
    return [report(version, **{name: "PASS" if i < passed else "FAIL"}) for i in range(runs)]


def test_the_same_statuses_at_another_rate_are_a_different_result():
    text = "\n".join(compare(repeated("1.0.0", 9, 10) + repeated("1.1.0", 1, 10)))
    assert "A1: 1.0.0 PASS 9/10, FAIL 1/10 | 1.1.0 PASS 1/10, FAIL 9/10" in text and "none" not in text
    # The same rate from another number of runs is not a difference.
    assert compare(repeated("1.0.0", 5, 10) + repeated("1.1.0", 1, 2))[-1] == "  none"


def test_the_largest_change_comes_first_and_every_scenario_weighs_the_same():
    lines = compare(repeated("1.0.0", 9, 10) + repeated("1.1.0", 8, 10)
                    + repeated("1.0.0", 0, 1, "B1") + repeated("1.1.0", 1, 1, "B1"))
    assert [line.split(":")[0].strip() for line in lines[-2:]] == ["B1", "A1"]
    assert "1.0.0: mean PASS rate per scenario 45.0%, PASS 9/11 judged" in "\n".join(lines)


@pytest.mark.parametrize("value", [None, "", "f", "unknown", 5])
def test_scenarios_without_a_reliable_fingerprint_are_left_out(value):
    first, second = report("1.0.0", A1="PASS", A2="PASS"), report("1.1.0", A1="FAIL", A2="PASS")
    for old in (first, second):  # the same unusable value on both sides does not make the inputs equal
        old["scenarios"][0]["fingerprint"] = value
    text = "\n".join(compare([first, second]))
    assert "1 identical scenarios compared" in text and "2 rows left out: no valid fingerprint" in text
    assert "A1" not in text
    for old in (first, second):
        del old["scenarios"][0]["fingerprint"], old["scenarios"][1]
    assert compare([first, second])[-1] == "  nothing compared"


def test_a_changed_scenario_another_model_or_rubric_is_not_compared():
    changed = report("1.1.0", A1="PASS", A2="PASS")
    changed["scenarios"][0]["fingerprint"] = "f" * 16
    assert "1 identical scenarios compared, 2 left out" in "\n".join(compare([report("1.0.0", A1="PASS", A2="PASS"),
                                                                              changed]))
    for other in (report("1.1.0", model="n", A1="PASS"), report("1.1.0", rubric=4, A1="PASS"),
                  report("1.0.0", A1="PASS")):
        with pytest.raises(SystemExit):
            compare([report("1.0.0", A1="PASS"), other])
