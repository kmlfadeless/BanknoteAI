"""The Android app's one-tap Google sign-in (Credential Manager on the phone, docs/mobile-app.md).

1. The app asks the website for a nonce (`POST /api/app/google/nonce`): random, single use, 10 minutes.
2. The phone's Google account sheet returns an ID token for the website's Google client (the app passes it as
   serverClientId) with that nonce in it.
3. The app sends the ID token to `POST /api/app/google`. Here it must be signed by one of Google's current keys,
   issued by Google, for our client, not expired, with a verified email and an unused nonce from step 1. Then the
   app gets the same app token as after the browser sign-in (app/services/app_tokens.py).

The ID token is checked and dropped: it is never stored or logged.
"""

from __future__ import annotations

import re
import secrets
import threading
import time
from collections.abc import Callable
from typing import cast

import requests
from joserfc import jwt
from joserfc.errors import InvalidKeyIdError, JoseError
from joserfc.jwk import KeySet, KeySetSerialization

GOOGLE_KEYS_URL = "https://www.googleapis.com/oauth2/v3/certs"
ISSUERS = ("accounts.google.com", "https://accounts.google.com")
NONCE_SECONDS = 600
MAX_NONCES = 10_000  # nonces are handed out without sign-in: a bound on the memory they take
LEEWAY_SECONDS = 60  # the phone's clock may be a little off
_MAX_TOKEN = 4096
_CACHE_AGE = re.compile(r"max-age=(\d+)")


class InvalidIdToken(Exception):
    """Shown to the app as is: never contains the token or its claims."""


def fetch_google_keys() -> tuple[dict, int]:
    """Google's public keys (JWKS) and how many seconds they may be cached (Cache-Control)."""
    response = requests.get(GOOGLE_KEYS_URL, timeout=10)
    response.raise_for_status()
    found = _CACHE_AGE.search(response.headers.get("Cache-Control", ""))
    return response.json(), int(found.group(1)) if found else 3600


class GoogleKeys:
    """Google's keys, fetched when needed and kept as long as Google allows (they change every few days)."""

    def __init__(self, fetch: Callable[[], tuple[dict, int]] = fetch_google_keys, clock=time.time) -> None:
        self._fetch, self._clock = fetch, clock
        self._keys: KeySet | None = None
        self._until = 0.0
        self._lock = threading.Lock()

    def get(self, refresh: bool = False) -> KeySet:
        with self._lock:
            if refresh or self._keys is None or self._clock() >= self._until:
                data, max_age = self._fetch()
                self._keys = KeySet.import_key_set(cast(KeySetSerialization, data))
                self._until = self._clock() + max_age
            return self._keys


class Nonces:
    """Single-use nonces in memory (the app runs as one process; a restart only means trying again)."""

    def __init__(self, clock=time.time) -> None:
        self._clock = clock
        self._nonces: dict[str, float] = {}
        self._lock = threading.Lock()

    def issue(self) -> str:
        nonce = secrets.token_urlsafe(32)
        with self._lock:
            now = self._clock()
            for old in [n for n, until in self._nonces.items() if until <= now]:
                del self._nonces[old]
            if len(self._nonces) >= MAX_NONCES:
                del self._nonces[next(iter(self._nonces))]  # the oldest
            self._nonces[nonce] = now + NONCE_SECONDS
        return nonce

    def use(self, nonce: object) -> bool:
        if not isinstance(nonce, str):
            return False
        with self._lock:
            until = self._nonces.pop(nonce, None)
        return until is not None and until > self._clock()


class GoogleIdTokens:
    def __init__(self, client_id: str, keys: GoogleKeys | None = None, nonces: Nonces | None = None,
                 clock=time.time) -> None:
        self.client_id = client_id
        self.keys = keys or GoogleKeys()
        self.nonces = nonces or Nonces(clock)
        self._clock = clock

    def verify(self, id_token: object) -> dict:
        """The Google account in a valid ID token, as the website's session keeps it; InvalidIdToken otherwise."""
        if not self.client_id:
            raise InvalidIdToken("Google sign-in is not configured.")
        if not isinstance(id_token, str) or not id_token or len(id_token) > _MAX_TOKEN:
            raise InvalidIdToken("The Google sign-in is not valid. Please try again.")
        claims = self._signed_claims(id_token)
        now = self._clock()
        audience = claims.get("aud")
        audiences = audience if isinstance(audience, list) else [audience]
        checks = (
            claims.get("iss") in ISSUERS,
            self.client_id in audiences,
            isinstance(claims.get("exp"), int | float) and claims["exp"] > now - LEEWAY_SECONDS,
            isinstance(claims.get("iat"), int | float) and claims["iat"] < now + LEEWAY_SECONDS,
            isinstance(claims.get("sub"), str) and bool(claims["sub"]),
        )
        if not all(checks):
            raise InvalidIdToken("The Google sign-in is not valid or has expired. Please try again.")
        if claims.get("email_verified") is not True or not claims.get("email"):
            raise InvalidIdToken("This Google account has no verified email address.")
        if not self.nonces.use(claims.get("nonce")):  # last: a token that fails earlier keeps its nonce unused
            raise InvalidIdToken("The Google sign-in has expired. Please try again.")
        return {"id": claims["sub"], "email": claims["email"], "name": claims.get("name") or claims["email"],
                "picture": claims.get("picture")}

    def _signed_claims(self, id_token: str) -> dict:
        try:
            try:
                return self._decode(id_token, self.keys.get())
            except InvalidKeyIdError:  # signed with a key we do not have yet: Google has rotated its keys
                return self._decode(id_token, self.keys.get(refresh=True))
        except InvalidKeyIdError as error:
            raise InvalidIdToken("The Google sign-in is not valid. Please try again.") from error
        except (requests.RequestException, ValueError) as error:  # Google's keys could not be fetched or read
            raise InvalidIdToken("Google could not be reached. Please try again.") from error

    @staticmethod
    def _decode(id_token: str, keys: KeySet) -> dict:
        try:
            return dict(jwt.decode(id_token, keys, algorithms=["RS256"]).claims)
        except InvalidKeyIdError:
            raise
        except (JoseError, TypeError, ValueError) as error:
            raise InvalidIdToken("The Google sign-in is not valid. Please try again.") from error
