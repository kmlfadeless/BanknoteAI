"""Sign-in for the Android app (RFC 8252: the phone's browser, a one-time code, PKCE).

1. The app makes a random verifier and opens `/app/login?challenge=<S256 of it>` in the phone's browser (Google
   allows its sign-in only there, never in an app's web view).
2. After Google, the website issues a one-time code for that challenge (2 minutes) and hands it to the app through
   the `banknoteai://signed-in?code=...` link.
3. The app sends the code with its verifier to `/api/app/token` and gets an app token: only the app that started
   the sign-in has the verifier, so a code seen by anyone else is useless.
4. The app sends the token as `Authorization: Bearer <token>` with every `/api/` call.

Only a SHA-256 hash of a token is stored, never the token itself. A token lasts 90 days after its last use; signing
out in the app revokes it, removing the account revokes all of the customer's tokens. A code is for the account that
signed in: once that is removed it is worth nothing, also when the customer has made a new one since
(`ChatService.app_token_for_code`).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets
import threading
from datetime import UTC, datetime, timedelta

CODE_LIFETIME = timedelta(minutes=2)
TOKEN_LIFETIME = timedelta(days=90)  # after the last use
CHALLENGE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{43}$")  # base64url of a SHA-256, no padding
VERIFIER_PATTERN = re.compile(r"^[A-Za-z0-9._~-]{43,128}$")  # RFC 7636


def challenge_of(verifier: str) -> str:
    """The PKCE S256 challenge of a verifier."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _account(user: dict) -> dict:
    """What a token signs in as: the same fields as the website's session."""
    return {"id": user["id"], "email": user.get("email"), "name": user.get("name") or user.get("email"),
            "picture": None}


class SignInCodes:
    """One-time codes between the browser and the app. In memory: they live 2 minutes, and the app runs as one
    process (Dockerfile); a restart during a sign-in only means signing in again."""

    def __init__(self, now=lambda: datetime.now(UTC)) -> None:
        self._now = now
        self._codes: dict[str, tuple[dict, str, datetime]] = {}
        self._lock = threading.Lock()

    def issue(self, user: dict, challenge: str) -> str:
        if not CHALLENGE_PATTERN.match(challenge or ""):
            raise ValueError("bad challenge")
        code = secrets.token_urlsafe(32)
        with self._lock:
            now = self._now()
            self._codes = {k: v for k, v in self._codes.items() if v[2] > now}
            self._codes[_hash(code)] = (_account(user) | {"since": user.get("since")}, challenge, now + CODE_LIFETIME)
        return code

    def redeem(self, code: str, verifier: str) -> dict | None:
        """The account for a valid code and its verifier, once; None otherwise (a wrong verifier also spends it). `since`
        says which account it was: whether that one still exists is for the caller to check."""
        if not code or not VERIFIER_PATTERN.match(verifier or ""):
            return None
        with self._lock:
            entry = self._codes.pop(_hash(code), None)
        if entry is None:
            return None
        user, challenge, expires = entry
        if expires <= self._now() or not hmac.compare_digest(challenge, challenge_of(verifier)):
            return None
        return user

    def forget_user(self, user_id: str) -> None:
        with self._lock:
            self._codes = {k: v for k, v in self._codes.items() if v[0]["id"] != user_id}


class InMemoryAppTokens:
    def __init__(self, now=lambda: datetime.now(UTC)) -> None:
        self._now = now
        self._tokens: dict[str, tuple[dict, datetime]] = {}
        self._lock = threading.Lock()

    def issue(self, user: dict) -> str:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._tokens[_hash(token)] = (_account(user), self._now() + TOKEN_LIFETIME)
        return token

    def user_for(self, token: str) -> dict | None:
        if not token:
            return None
        key = _hash(token)
        with self._lock:
            entry = self._tokens.get(key)
            if entry is None:
                return None
            if entry[1] <= self._now():
                del self._tokens[key]
                return None
            self._tokens[key] = (entry[0], self._now() + TOKEN_LIFETIME)
            return dict(entry[0])

    def revoke(self, token: str) -> None:
        with self._lock:
            self._tokens.pop(_hash(token or ""), None)

    def revoke_user(self, user_id: str) -> None:
        with self._lock:
            self._tokens = {k: v for k, v in self._tokens.items() if v[0]["id"] != user_id}

    def purge_expired(self) -> None:
        """Expired sign-ins and the name and email kept with them (the service's janitor, every few minutes)."""
        with self._lock:
            now = self._now()
            self._tokens = {k: v for k, v in self._tokens.items() if v[1] > now}


class PostgresAppTokens:
    """Table app_tokens (app/db.py): the token's hash, the account, and when it expires."""

    def __init__(self, pool, now=lambda: datetime.now(UTC)) -> None:
        self._pool = pool
        self._now = now

    def issue(self, user: dict) -> str:
        token, account = secrets.token_urlsafe(32), _account(user)
        with self._pool.connection() as conn:
            conn.execute("INSERT INTO app_tokens (token_hash, user_id, name, email, expires_at) "
                         "VALUES (%s, %s, %s, %s, %s)",
                         (_hash(token), account["id"], account["name"], account["email"],
                          self._now() + TOKEN_LIFETIME))
        return token

    def user_for(self, token: str) -> dict | None:
        if not token:
            return None
        now = self._now()
        with self._pool.connection() as conn:
            row = conn.execute("UPDATE app_tokens SET expires_at = %s, last_used_at = %s "
                               "WHERE token_hash = %s AND expires_at > %s RETURNING user_id, name, email",
                               (now + TOKEN_LIFETIME, now, _hash(token), now)).fetchone()
        if row is None:
            return None
        return {"id": row["user_id"], "email": row["email"], "name": row["name"], "picture": None}

    def revoke(self, token: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM app_tokens WHERE token_hash = %s OR expires_at <= %s",
                         (_hash(token or ""), self._now()))

    def revoke_user(self, user_id: str) -> None:
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM app_tokens WHERE user_id = %s", (user_id,))

    def purge_expired(self) -> None:
        """Expired sign-ins and the name and email kept with them (the service's janitor, every few minutes)."""
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM app_tokens WHERE expires_at <= %s", (self._now(),))


AppTokens = InMemoryAppTokens | PostgresAppTokens
