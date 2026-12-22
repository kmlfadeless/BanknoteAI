"""config.yaml and config.local.yaml (config.py): what production gets, local overrides, and invalid settings."""

import logging
import os
from pathlib import Path

import pytest

import config

ROOT = Path(config.__file__).parent
YAML = (ROOT / "config.yaml").read_text(encoding="utf-8")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "config.yaml").write_text(YAML, encoding="utf-8")
    return tmp_path


def test_the_production_values():
    """Changing one of these changes production with the next deployment: on purpose, here and in config.yaml."""
    assert config.load_settings(local=False).model_dump() == {
        "prompts": {"version": "1.0.0"},
        "limits": {"numista": {"monthly": 2000, "safety_reserve": 100, "customer_daily": 300},
                   "model_calls": {"customer_daily": 150}, "shop_searches": {"customer_daily": 100},
                   "live_tests": {"daily": 100, "per_run": 50}}}


def test_a_local_file_overrides_only_what_it_names(folder):
    (folder / "config.local.yaml").write_text("limits:\n  live_tests: {daily: 7}\n", encoding="utf-8")
    limits = config.load_settings(folder).limits
    assert (limits.live_tests.daily, limits.live_tests.per_run, limits.numista.monthly) == (7, 50, 2000)
    assert config.load_settings(folder, local=False).limits.live_tests.daily == 100
    (folder / "config.local.yaml").write_text("# nothing yet\n", encoding="utf-8")
    assert config.load_settings(folder) == config.load_settings(folder, local=False)


@pytest.mark.parametrize("old, new, message", [
    ("monthly: 2000", "monthly: many", "limits.numista.monthly"),
    ("monthly: 2000", "monthly: -1", "limits.numista.monthly"),
    ("monthly: 2000", "monthly: 1.5", "limits.numista.monthly"),
    ("monthly: 2000", "monthly: true", "limits.numista.monthly"),
    ("monthly: 2000", "monthly: 50", "safety_reserve is larger than monthly"),
    ("monthly: 2000", "montly: 2000", "limits.numista.montly"),
    ("    per_run: 50\n", "", "limits.live_tests.per_run"),
    ("    per_run: 50\n", "    per_run: 50\n    per_run: 60\n", "written twice: per_run"),
    ("version: 1.0.0", "version: 1.0", "prompts.version"),
    ("prompts:\n", "prompts: [\n", "config.yaml"),
])
def test_an_invalid_file_is_refused_with_the_setting_to_fix(folder, old, new, message):
    assert old in YAML
    (folder / "config.yaml").write_text(YAML.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(config.ConfigError) as error:
        config.load_settings(folder)
    assert message in str(error.value)


@pytest.mark.parametrize("text", ["limits: 5", "- a", "limits: {numista: {daily: 5}}", "prompt: {version: 1.0.0}"])
def test_an_invalid_local_file_is_named(folder, text):
    (folder / "config.local.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(config.ConfigError, match=r"^config\.local\.yaml: "):
        config.load_settings(folder)


def test_a_missing_file_is_refused(tmp_path):
    with pytest.raises(config.ConfigError, match=r"^config\.yaml"):
        config.load_settings(tmp_path)


def test_the_suite_does_not_use_the_developers_local_file():
    assert os.environ["BANKNOTEAI_NO_LOCAL_CONFIG"] == "1"
    assert config.SETTINGS == config.load_settings(local=False)


def test_the_former_variables_are_ignored_with_a_warning(monkeypatch, caplog):
    from app import create_app

    class Testing(config.Config):
        TESTING, OPENROUTER_API_KEY = True, ""

    monkeypatch.setenv("NUMISTA_USER_DAILY_LIMIT", "1")
    with caplog.at_level(logging.WARNING, "app"):
        create_app(Testing)
    assert "ignored environment variables, now set in config.yaml: NUMISTA_USER_DAILY_LIMIT" in caplog.text


def test_an_unknown_prompt_version_stops_the_start(monkeypatch):
    from app import create_app
    from app.agent.prompts import PromptError

    wrong = config.SETTINGS.model_copy(update={"prompts": config.PromptSettings(version="9.9.9")})
    monkeypatch.setattr("app.SETTINGS", wrong)
    with pytest.raises(PromptError, match=r"unknown prompt version '9\.9\.9'"):
        create_app(type("Testing", (config.Config,), {"TESTING": True, "OPENROUTER_API_KEY": ""}))


def test_local_settings_never_reach_git_or_an_image():
    if not (ROOT / ".gitignore").is_file():
        pytest.skip("not a working copy")
    for name in (".gitignore", ".dockerignore"):
        assert "config.local.yaml" in (ROOT / name).read_text(encoding="utf-8").splitlines()
