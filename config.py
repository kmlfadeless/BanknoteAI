import os

from dotenv import load_dotenv

# Loads .env when present (local / PyCharm). In Docker and production the
# variables are already in the environment, and existing values are not overridden.
if os.environ.get("BANKNOTEAI_NO_DOTENV") != "1":  # the offline test harness never reads the .env
    load_dotenv()


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-insecure-key")
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"

    # Session cookie: HTTPS-only outside local development
    SESSION_COOKIE_SECURE = not DEBUG
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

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
    # Role defaults (empty: LLM_MODEL).
    LLM_MODEL_ANALYSIS = os.environ.get("LLM_MODEL_ANALYSIS", "")
    LLM_MODEL_SEARCH = os.environ.get("LLM_MODEL_SEARCH", "")
    LLM_MODEL_QA = os.environ.get("LLM_MODEL_QA", "")
    # Hidden reasoning per call (OpenRouter "reasoning.effort": minimal, low, medium, high; empty: the model default).
    LLM_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT", "low")
    # Cost when the provider reports none: "model=input/output USD per million tokens;..." and its version (date).
    LLM_PRICES = os.environ.get("LLM_PRICES", "")
    LLM_PRICE_TABLE_VERSION = os.environ.get("LLM_PRICE_TABLE_VERSION", "")

    # Catalog: Numista API (free key from numista.com). No key = made-up demo items.
    NUMISTA_API_KEY = os.environ.get("NUMISTA_API_KEY", "")
    # The subscription's monthly requests, a reserve never used by the app, a per-customer daily limit, and the
    # requests already used this month outside the counter ("2026-12:300"). Every attempt is counted (fail closed).
    NUMISTA_MONTHLY_LIMIT = os.environ.get("NUMISTA_MONTHLY_LIMIT", "2000")
    NUMISTA_SAFETY_RESERVE = os.environ.get("NUMISTA_SAFETY_RESERVE", "100")
    NUMISTA_USER_DAILY_LIMIT = os.environ.get("NUMISTA_USER_DAILY_LIMIT", "40")
    NUMISTA_USAGE_OFFSET = os.environ.get("NUMISTA_USAGE_OFFSET", "")

    # Identification from the customer's photos (app/domain/images.py): prepared, not implemented yet. Both stay
    # false; while false the photo button says "Coming soon" and photo submissions are refused.
    ENABLE_IMAGE_RECOGNITION = os.environ.get("ENABLE_IMAGE_RECOGNITION", "false").lower() == "true"
    ENABLE_OCR = os.environ.get("ENABLE_OCR", "false").lower() == "true"

    # Trusted tool plugins (module names in app/plugins, comma separated).
    TOOL_PLUGINS = os.environ.get("TOOL_PLUGINS", "calendar_years")

    # Wikimedia Commons pictures (no key). Its API etiquette asks for a User-Agent with the app's name and a contact,
    # e.g. "BanknoteAI/1.0 (https://example.org; admin@example.org)"; empty = a generic one (throttled sooner).
    COMMONS_USER_AGENT = os.environ.get("COMMONS_USER_AGENT", "")

    # Fallback open-licence pictures and museum records after Commons (app/integrations/open_sources.py). Each source
    # is used only when its credentials are set; the "Pictures" switch in the search settings turns them all off.
    SMITHSONIAN_API_KEY = os.environ.get("SMITHSONIAN_API_KEY", "")  # Smithsonian Open Access (api.data.gov key)
    EUROPEANA_API_KEY = os.environ.get("EUROPEANA_API_KEY", "")
    OPENVERSE_CLIENT_ID = os.environ.get("OPENVERSE_CLIENT_ID", "")
    OPENVERSE_CLIENT_SECRET = os.environ.get("OPENVERSE_CLIENT_SECRET", "")

    # Accounts that may download a chat's developer log (comma separated emails).
    DEVELOPER_EMAILS = {e.strip().lower() for e in os.environ.get("DEVELOPER_EMAILS", "").split(",") if e.strip()}

    # PostgreSQL: customers, chats, messages, Found list, graph checkpoints. Empty = everything in memory.
    DATABASE_URL = os.environ.get("DATABASE_URL", "")

    # Shown on the legal pages (privacy policy, terms of service)
    APP_NAME = "BanknoteAI"
    OPERATOR_NAME = "Kostiantyn Lozhkin"
    CONTACT_EMAIL = "kostiantyn@lozhkin.dev"
    LEGAL_UPDATED = "17 December 2026"
