import os
from datetime import timedelta

from dotenv import load_dotenv

# Loads .env when present (local / PyCharm). In Docker and production the
# variables are already in the environment, and existing values are not overridden.
if os.environ.get("BANKNOTEAI_NO_DOTENV") != "1":  # the offline test harness never reads the .env
    load_dotenv()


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
    # The subscription's monthly requests, a reserve never used by the app, a per-customer daily limit, and the
    # requests already used this month outside the counter ("2026-12:300"). Every attempt is counted (fail closed).
    NUMISTA_MONTHLY_LIMIT = os.environ.get("NUMISTA_MONTHLY_LIMIT", "2000")
    NUMISTA_SAFETY_RESERVE = os.environ.get("NUMISTA_SAFETY_RESERVE", "100")
    NUMISTA_USER_DAILY_LIMIT = os.environ.get("NUMISTA_USER_DAILY_LIMIT", "40")
    NUMISTA_USAGE_OFFSET = os.environ.get("NUMISTA_USAGE_OFFSET", "")
    # AI model calls one customer may cause per UTC day (protects the OpenRouter key; one search is a few calls).
    LLM_USER_DAILY_LIMIT = os.environ.get("LLM_USER_DAILY_LIMIT", "150")
    # Shop searches (Tavily and OpenRouter web search requests together) one customer may make per UTC day.
    OFFERS_USER_DAILY_LIMIT = os.environ.get("OFFERS_USER_DAILY_LIMIT", "100")

    # Museum pictures and records after Commons (app/integrations/open_sources.py), used only when the key is set.
    SMITHSONIAN_API_KEY = os.environ.get("SMITHSONIAN_API_KEY", "")  # Smithsonian Open Access (api.data.gov key)

    # Shop offers (app/services/offers.py), optional: the goals agent's Tavily tool. Without it the agent still has
    # OpenRouter's web search (the key above). The daily shop limit per customer is OFFERS_USER_DAILY_LIMIT above.
    TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

    # Accounts that may download a chat's developer log (comma separated emails).
    DEVELOPER_EMAILS = {e.strip().lower() for e in os.environ.get("DEVELOPER_EMAILS", "").split(",") if e.strip()}

    # PostgreSQL: customers, chats, messages, Found list, graph checkpoints. Empty = everything in memory.
    DATABASE_URL = os.environ.get("DATABASE_URL", "")

    # Shown on the legal pages (privacy policy, terms of service)
    APP_NAME = "BanknoteAI"
    OPERATOR_NAME = "Kostiantyn Lozhkin"
    CONTACT_EMAIL = "kostiantyn@lozhkin.dev"
    LEGAL_UPDATED = "21 December 2026"
    # The operator's legal notice (Impressum, § 5 DDG) on the portfolio, which covers this app and its Android app:
    # linked, not copied, so no postal address is kept in this repository.
    LEGAL_NOTICE_URL = "https://lozhkin.dev/legal-notice/"
    PUBLIC_URL = "https://banknote.lozhkin.dev"

    # Wikimedia Commons pictures (no key): its API etiquette asks for a User-Agent with the app's name and a
    # contact (unnamed clients are throttled sooner). The operator's public contact, as on the legal pages.
    COMMONS_USER_AGENT = f"{APP_NAME}/1.0 ({PUBLIC_URL}; {CONTACT_EMAIL})"
