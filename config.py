"""Configuration. Two places:
- `SETTINGS`: config.yaml (versions and limits, the same for everyone), with config.local.yaml over it when there is one;
- `Config`: environment variables (keys, addresses and switches of one machine), documented in .env.example.
Both are read when this module is imported; an invalid config file raises ConfigError, so the app does not start."""

import os
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

# Loads .env when present (local / PyCharm). In Docker and production the
# variables are already in the environment, and existing values are not overridden.
if os.environ.get("BANKNOTEAI_NO_DOTENV") != "1":  # the offline test harness never reads the .env
    load_dotenv()

ROOT = Path(__file__).resolve().parent


class ConfigError(ValueError):
    """config.yaml or config.local.yaml cannot be used; the message says what to fix."""


class UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML that refuses a name written twice (YAML itself keeps the last one silently)."""

    def construct_mapping(self, node, deep=False):
        names = [key.value for key, _ in node.value]
        if twice := {name for name in names if names.count(name) > 1}:
            raise yaml.YAMLError(f"written twice: {', '.join(sorted(twice))}")
        return super().construct_mapping(node, deep)


def read_yaml(path: Path):
    return yaml.load(path.read_text(encoding="utf-8"), UniqueKeyLoader)  # noqa: S506 (a SafeLoader)


Count = Annotated[int, Field(ge=0)]


class _Section(BaseModel):
    """Every setting is required and unknown ones are refused, so a misspelt name never falls back to a default."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class PromptSettings(_Section):
    version: Annotated[str, Field(pattern=r"^\d+\.\d+\.\d+$")]


class NumistaLimits(_Section):
    monthly: Count
    safety_reserve: Count
    customer_daily: Count

    @model_validator(mode="after")
    def _reserve_within_the_month(self):
        if self.safety_reserve > self.monthly:
            raise ValueError("safety_reserve is larger than monthly")
        return self


class CustomerLimit(_Section):
    customer_daily: Count


class LiveTestLimits(_Section):
    daily: Count
    per_run: Count


class Limits(_Section):
    numista: NumistaLimits
    model_calls: CustomerLimit
    shop_searches: CustomerLimit
    live_tests: LiveTestLimits


class Settings(_Section):
    prompts: PromptSettings
    limits: Limits


def _merged(base, over):
    if not (isinstance(base, dict) and isinstance(over, dict)):
        return over
    return base | {key: _merged(base[key], value) if key in base else value for key, value in over.items()}


def load_settings(folder: Path = ROOT, local: bool = True) -> Settings:
    """config.yaml, with config.local.yaml over it (local=False: without it, as in production)."""
    data, name = {}, "config.yaml"
    try:
        data = read_yaml(folder / name)
        if local and (folder / "config.local.yaml").is_file():
            name = "config.local.yaml"
            data = _merged(data, read_yaml(folder / name) or {})
        return Settings.model_validate(data)
    except ValidationError as error:
        problems = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'file'}: {e['msg']}" for e in error.errors())
        raise ConfigError(f"{name}: {problems}") from None
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(f"{name}: {error}") from None


# The tests set BANKNOTEAI_NO_LOCAL_CONFIG: their results must not depend on a developer's own limits.
SETTINGS = load_settings(local=os.environ.get("BANKNOTEAI_NO_LOCAL_CONFIG") != "1")

# Environment variables that became settings of config.yaml: no longer read, the app only warns (app/__init__.py).
RETIRED_VARIABLES = ("PROMPT_VERSION", "LIVE_LLM_DAILY_LIMIT", "LIVE_LLM_RUN_LIMIT", "LLM_USER_DAILY_LIMIT",
                     "OFFERS_USER_DAILY_LIMIT", "NUMISTA_MONTHLY_LIMIT", "NUMISTA_SAFETY_RESERVE",
                     "NUMISTA_USER_DAILY_LIMIT")


class Config:
    # Flask's key for signing the session cookie (Flask reads it as SECRET_KEY). Required in production: without it
    # the app does not start; in debug mode and tests a development key is used (app/__init__.py).
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY", "")
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"

    # Session cookie: HTTPS-only outside local development
    SESSION_COOKIE_SECURE = not DEBUG
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    # Signed in for 30 days after the last visit (renewed on every request). Without an expiry date the cookie
    # lasted only as long as the browser's session, which phones end whenever they close the browser in the background.
    PERMANENT_SESSION_LIFETIME = timedelta(days=30)

    # Google sign-in
    GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "")
    GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "")

    # AI model through OpenRouter (OpenAI-compatible API). No key = chat disabled.
    OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
    LLM_MODEL = os.environ.get("LLM_MODEL", "google/gemini-3.8-flash")
    LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    # Models a customer may choose (app/services/models.py): "id|Label|tools,structured" separated by ";". The
    # default model above is always allowed. Check the ids on openrouter.ai/models before deploying.
    LLM_MODEL_CHOICES = os.environ.get("LLM_MODEL_CHOICES",
                                       "anthropic/claude-haiku-5.5|Claude Haiku 5.5|tools,structured")

    # Catalog: Numista API (free key from numista.com). No key = made-up demo items.
    NUMISTA_API_KEY = os.environ.get("NUMISTA_API_KEY", "")
    # Requests already used this month outside the app's counter ("2026-12:300"). The limits are in config.yaml.
    NUMISTA_USAGE_OFFSET = os.environ.get("NUMISTA_USAGE_OFFSET", "")

    # Museum pictures and records after Commons (app/integrations/open_sources.py), used only when the key is set.
    SMITHSONIAN_API_KEY = os.environ.get("SMITHSONIAN_API_KEY", "")  # Smithsonian Open Access (api.data.gov key)

    # Shop offers (app/services/offers.py), optional: the goals agent's Tavily tool. Without it the agent still has
    # OpenRouter's web search (the key above). The daily shop limit per customer is in config.yaml.
    TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

    # Accounts that may download a chat's developer log (comma separated emails).
    DEVELOPER_EMAILS = {e.strip().lower() for e in os.environ.get("DEVELOPER_EMAILS", "").split(",") if e.strip()}

    # PostgreSQL: customers, chats, messages, Found list, graph checkpoints. Empty = everything in memory.
    DATABASE_URL = os.environ.get("DATABASE_URL", "")

    # Shown on the legal pages (privacy policy, terms of service)
    APP_NAME = "BanknoteAI"
    OPERATOR_NAME = "Kostiantyn Lozhkin"
    CONTACT_EMAIL = "kostiantyn@lozhkin.dev"
    LEGAL_UPDATED = "25 December 2026"
    # The operator's legal notice (Impressum, § 5 DDG) on the portfolio, which covers this app and its Android app:
    # linked, not copied, so no postal address is kept in this repository.
    LEGAL_NOTICE_URL = "https://lozhkin.dev/legal-notice/"
    PUBLIC_URL = "https://banknote.lozhkin.dev"

    # Wikimedia Commons pictures (no key): its API etiquette asks for a User-Agent with the app's name and a
    # contact (unnamed clients are throttled sooner). The operator's public contact, as on the legal pages.
    COMMONS_USER_AGENT = f"{APP_NAME}/1.0 ({PUBLIC_URL}; {CONTACT_EMAIL})"
