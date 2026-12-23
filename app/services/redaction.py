"""Central redaction of secrets and personal identifiers in everything we write down for diagnosis: developer JSON
exports, application and gunicorn logs (also exception tracebacks), LangSmith traces, and the tool inputs and
outputs recorded for diagnostics.

What is removed: API keys and provider credentials, OAuth access / refresh / ID tokens, authorization codes and
state parameters, Authorization headers and cookies, session identifiers, database connection strings and
passwords, the values of secret environment variables, e-mail addresses. Token COUNTS (tokens_in, tokens_out),
model names, costs and durations are diagnostics, not credentials, and stay.

Redaction is a safety net under the main rule, which is to export explicit allowlisted fields only (see
app/agent/devlog.py) and never whole internal objects. It recognises known formats and named fields; it cannot
promise to find an arbitrary unknown secret in free text.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

MASK = "[REDACTED]"
EMAIL_MASK = "[email]"

# Recognisable credentials in free text (also when a customer pastes one into the chat).
_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"), r"\1 " + MASK),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), MASK),                      # OpenRouter / OpenAI style keys
    (re.compile(r"\blsv2_[A-Za-z0-9_]{16,}"), MASK),                     # LangSmith keys
    (re.compile(r"\bya29\.[A-Za-z0-9._-]{10,}"), MASK),                  # Google OAuth access tokens
    (re.compile(r"\b1//[A-Za-z0-9._-]{10,}"), MASK),                     # Google OAuth refresh tokens
    (re.compile(r"\bGOCSPX-[A-Za-z0-9_-]{10,}"), MASK),                  # Google OAuth client secrets
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"), MASK),                      # Google API keys
    (re.compile(r"\b4/0[A-Za-z0-9._-]{10,}"), MASK),                     # Google OAuth authorization codes
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), MASK),  # JWT (ID tokens)
    (re.compile(r"\b(postgres(?:ql)?|mysql|redis|rediss|amqp|mongodb(?:\+srv)?)(\+\w+)?://[^\s'\"<>]+"),
     r"\1://" + MASK),
    # Query parameters (OAuth callbacks: ?code=...&state=...).
    (re.compile(r"(?i)([?&;](?:code|state|token|access_token|refresh_token|id_token|key|api_key|apikey|"
                r"client_secret|password|session|sid|auth)=)[^&\s\"'#]+"), r"\1" + MASK),
    # Cookie headers: every cookie of the line, not only the first.
    (re.compile(r"(?im)\b((?:set-)?cookie\"?\s*:\s*)[^\r\n]+"), r"\1" + MASK),
    # name=value / "name": "value" / name: 'two words' / OPENROUTER_API_KEY=value (any prefix of a secret's name).
    (re.compile(r"(?i)\b([\w-]*?(?:api[_-]?key|secret|password|passwd|pwd|token|credentials?|session(?:_?id)?|"
                r"authorization|private[_-]?key|access[_-]?key))(\"?\s*[:=]\s*)(\"[^\"\n]*\"|'[^'\n]*'|"
                r"[^\s\"',;&]{4,})"), r"\1\2" + MASK),
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"), EMAIL_MASK),
    # Validation errors (pydantic, e.g. a model's structured answer that did not fit) quote the rejected input,
    # which can be the customer's words or the model's reply: the error's type and field stay, the input does not.
    (re.compile(r"(input_value=)(?:'(?:[^'\\\n]|\\.)*'|\"(?:[^\"\\\n]|\\.)*\"|\{[^\n]*?\}(?=, input_type)|"
                r"\[[^\n]*?\](?=, input_type)|[^,\]\n]+)"), r"\1" + MASK),
]

# Dictionary keys whose values are never exported, whatever they look like. Names are normalised first
# (refreshToken, Refresh-Token and REFRESH_TOKEN are one name), and a name ENDING in a credential word is masked too
# (numista_api_key, secret_key, githubToken). Counts are not credentials: tokens_in, total_tokens, token_count stay.
SENSITIVE_KEYS = frozenset({
    "authorization", "proxy_authorization", "cookie", "cookies", "set_cookie", "headers", "session", "sessionid",
    "database_url", "dsn", "oauth_state", "user_id", "email", "google_id", "sub", "picture", "given_name",
    "family_name", "apikey",
})
_CREDENTIAL_ENDINGS = ("token", "secret", "password", "passwd", "pwd", "credential", "credentials", "api_key",
                       "secret_key", "private_key", "access_key", "session_id", "cookie")


def _key_name(key: str) -> str:
    """"refreshToken" / "Refresh-Token" / "REFRESH_TOKEN" -> "refresh_token"."""
    key = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key.strip())
    return re.sub(r"[\s.-]+", "_", key).lower()


def sensitive_key(key: object) -> bool:
    if not isinstance(key, str):
        return False
    name = _key_name(key)
    return name in SENSITIVE_KEYS or any(name == e or name.endswith("_" + e) for e in _CREDENTIAL_ENDINGS)
_SECRET_ENV = re.compile(r"(KEY|SECRET|TOKEN|PASSWORD|PASSWD|DATABASE_URL|DSN|CREDENTIAL)", re.I)


def _env_secrets() -> list[str]:
    """The values of secret environment variables (read when redacting: no copy is kept)."""
    values = [v for k, v in os.environ.items() if _SECRET_ENV.search(k) and v and len(v) >= 8]
    return sorted(set(values), key=len, reverse=True)


def redact(text: str) -> str:
    if not text:
        return text
    for value in _env_secrets():
        if value in text:
            text = text.replace(value, MASK)
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_obj(value: Any, _depth: int = 0) -> Any:
    """A copy with every string redacted and sensitive keys masked (dicts, lists, tuples; other values kept)."""
    if _depth > 40:
        return MASK
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: (MASK if sensitive_key(k) and v not in (None, "", [], {}) else redact_obj(v, _depth + 1))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(redact_obj(v, _depth + 1) for v in value)
    return value


# --- Logging --------------------------------------------------------------------------------------------------------
class RedactingFormatter(logging.Formatter):
    """Wraps a handler's formatter: the final line (message, arguments, traceback) is redacted."""

    def __init__(self, inner: logging.Formatter | None) -> None:
        super().__init__()
        self.inner = inner or logging.Formatter()

    def format(self, record: logging.LogRecord) -> str:
        return redact(self.inner.format(record))


def _wrap(handler: logging.Handler) -> None:
    if not isinstance(handler.formatter, RedactingFormatter):
        handler.setFormatter(RedactingFormatter(handler.formatter))


_TRACEBACKS = logging.Formatter()


def _install_record_factory() -> None:
    """Every log record, from any logger and for any handler (also ones created later, and Python's last-resort
    handler), is redacted when it is created: the message with its arguments, the traceback and the stack."""
    previous = logging.getLogRecordFactory()
    if getattr(previous, "redacting", False):
        return

    def factory(*args, **kwargs):
        record = previous(*args, **kwargs)
        try:
            record.msg, record.args = redact(record.getMessage()), None
            if record.exc_info and record.exc_info[0] is not None and not record.exc_text:
                record.exc_text = redact(_TRACEBACKS.formatException(record.exc_info))
            if record.stack_info:
                record.stack_info = redact(record.stack_info)
        except Exception:  # never lose a log line because of redaction: mask it instead
            record.msg, record.args = MASK, None
        return record

    vars(factory)["redacting"] = True
    logging.setLogRecordFactory(factory)


def install_logging(logger_names: tuple[str, ...] = ("", "gunicorn.error", "gunicorn.access", "werkzeug")) -> None:
    """Redacts every log record when it is created, and wraps the existing handlers of these loggers (the app's,
    gunicorn's) so their final lines are redacted too. Idempotent."""
    _install_record_factory()
    for name in logger_names:
        for handler in logging.getLogger(name).handlers:
            _wrap(handler)


# --- LangSmith ------------------------------------------------------------------------------------------------------
def install_tracing() -> bool:
    """When LangSmith tracing is on: the shared client redacts every traced input, output, metadata and error (its
    message and traceback) before sending. Must run before the first traced call (app start). Returns whether tracing is on."""
    if os.environ.get("LANGSMITH_TRACING", os.environ.get("LANGCHAIN_TRACING_V2", "")).lower() != "true":
        return False
    from langsmith import run_trees

    run_trees.get_cached_client(hide_inputs=redact_obj, hide_outputs=redact_obj, hide_metadata=redact_obj,
                                 anonymizer=redact_obj)  # the only setting that covers a run's error
    return True


@contextmanager
def metadata_run(name: str, inputs: dict, metadata: dict | None = None) -> Iterator[Any]:
    """A LangSmith run that only says a step happened: counts in, counts out (`add_outputs`), its time and, when it fails,
    the type of the error. Its message and traceback may quote what the step must not trace (a photo's reading, catalog
    names). What runs inside is not traced at all."""
    from langsmith import trace, tracing_context

    failed = None
    with trace(name, run_type="chain", inputs=inputs, tags=["metadata_only"], metadata=metadata or {}) as span:
        try:
            with tracing_context(enabled=False):
                yield span
        except Exception as error:
            failed = error
            span.end(error=type(error).__name__)
    if failed is not None:
        raise failed
