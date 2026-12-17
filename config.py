import os

from dotenv import load_dotenv

# Loads .env when present (local / PyCharm). In Docker and production the
# variables are already in the environment, and existing values are not overridden.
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

    # Shown on the legal pages (privacy policy, terms of service)
    APP_NAME = "BanknoteAI"
    OPERATOR_NAME = "Kostiantyn Lozhkin"
    CONTACT_EMAIL = "kostiantyn@lozhkin.dev"
    LEGAL_UPDATED = "17 December 2026"
