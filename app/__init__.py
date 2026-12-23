import io
import logging
import os

from flask import Flask, Request
from werkzeug.middleware.proxy_fix import ProxyFix

from app.domain.images import MAX_UPLOAD
from config import RETIRED_VARIABLES, SETTINGS, Config


# Keys that are no secret: .env.example's and the ones of this repository's own runs.
PUBLIC_KEYS = {"change-me", "changeme", "dev-insecure-key", "secret", "test"}
MIN_KEY_LENGTH = 32


def check_secrets(settings: dict) -> None:
    """Production does not start with a session key or a database password that others know or could guess: with the key
    anyone could sign a session cookie for any account. The message never shows the value."""
    key = settings.get("SECRET_KEY") or ""
    if not key:
        raise RuntimeError("FLASK_SECRET_KEY is not set")
    if key.strip().lower() in PUBLIC_KEYS or len(key.strip()) < MIN_KEY_LENGTH:
        raise RuntimeError(f"FLASK_SECRET_KEY is a placeholder or shorter than {MIN_KEY_LENGTH} characters: set a long "
                           "random string (see .env.example)")
    if ":change-me@" in (settings.get("DATABASE_URL") or ""):
        raise RuntimeError("DATABASE_URL has the placeholder password of .env.example")


class UploadRequest(Request):
    """Uploads stay in memory. Werkzeug would write a larger one to a temporary file, but /tmp is memory in production too,
    and only 64 MB: a few simultaneous uploads filled it. The size of a request is limited (MAX_CONTENT_LENGTH)."""

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()


def create_app(config_class: type = Config) -> Flask:
    app = Flask(__name__)
    app.request_class = UploadRequest
    app.config.from_object(config_class)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
    if not (app.debug or app.testing):
        check_secrets(app.config)
    elif not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = "dev-insecure-key"  # noqa: S105 (debug and tests only)

    # In production the app runs behind a reverse proxy that terminates HTTPS.
    # This makes Flask build https:// URLs (needed for the Google callback URL).
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)  # type: ignore[method-assign]  # Flask's own way

    from app.auth import bp as auth_bp, oauth
    from app.chat import bp as chat_bp
    from app.routes import bp as main_bp

    oauth.init_app(app)
    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(chat_bp)

    # Logs, exception tracebacks and LangSmith traces are redacted (app/services/redaction.py): before any request.
    from app.services import redaction

    redaction.install_logging(("", "gunicorn.error", "gunicorn.access", "werkzeug", app.logger.name))
    redaction.install_tracing()

    from app.agent import prompts

    prompts.load(SETTINGS.prompts.version)  # an unknown version or a broken prompt file stops the start
    if ignored := [name for name in RETIRED_VARIABLES if os.environ.get(name)]:
        logging.getLogger(__name__).warning("ignored environment variables, now set in config.yaml: %s",
                                            ", ".join(ignored))

    # The chat (LangGraph agent) needs an AI model key; without one the chat pages say it is not configured.
    if app.config["OPENROUTER_API_KEY"]:
        from app.agent.service import create_chat_service

        app.extensions["chat_service"] = create_chat_service(
            api_key=app.config["OPENROUTER_API_KEY"],
            model=app.config["LLM_MODEL"],
            base_url=app.config["LLM_BASE_URL"],
            numista_api_key=app.config["NUMISTA_API_KEY"], database_url=app.config["DATABASE_URL"],
            commons_user_agent=app.config["COMMONS_USER_AGENT"],
            open_source_settings={k: app.config[k] for k in ("SMITHSONIAN_API_KEY",)},
            offer_settings={k: app.config[k] for k in ("TAVILY_API_KEY",)},
            limits=SETTINGS.limits, numista_usage_offset=app.config["NUMISTA_USAGE_OFFSET"],
            model_choices=app.config["LLM_MODEL_CHOICES"],
            counter_secret=app.config["SECRET_KEY"],
        )

    from app.services.models import parse_choices

    makers = {"google": "Google", "anthropic": "Anthropic", "openai": "OpenAI", "mistralai": "Mistral AI",
              "meta-llama": "Meta"}
    default_model = app.config.get("LLM_MODEL", "")
    # The AI models a customer may choose (the legal pages name them): from the configuration, the default first.
    ai_models = sorted(({"label": c.label, "maker": makers.get(c.id.split("/")[0], c.id.split("/")[0]),
                         "default": c.id == default_model}
                        for c in parse_choices(app.config.get("LLM_MODEL_CHOICES"), default_model)),
                       key=lambda m: not m["default"])

    @app.context_processor
    def inject_site_info():
        keys = ("APP_NAME", "OPERATOR_NAME", "CONTACT_EMAIL", "LEGAL_UPDATED", "LEGAL_NOTICE_URL")
        return {k.lower(): app.config[k] for k in keys} | {"ai_models": ai_models}

    return app
