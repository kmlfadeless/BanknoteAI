"""The app's one-tap Google sign-in: a nonce, then Google's ID token for an app token. Google is replaced by a key
pair made here: its ID tokens are signed with it, and its key list is served from memory (no network)."""

import time

import pytest
import requests
from joserfc import jwt
from joserfc.jwk import KeySet, RSAKey

from app import create_app
from app.services.google_id import MAX_NONCES, GoogleIdTokens, GoogleKeys, InvalidIdToken, Nonces
from config import Config

CLIENT = "web-client.apps.googleusercontent.com"
GOOGLE = RSAKey.generate_key(2048, parameters={"kid": "google-1", "alg": "RS256", "use": "sig"})
OTHER = RSAKey.generate_key(2048, parameters={"kid": "google-1", "alg": "RS256", "use": "sig"})


class Clock:
    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


class FakeGoogle:
    """Google's key list, served from memory; counts the fetches."""

    def __init__(self, *keys):
        self.keys, self.fetches = list(keys), 0

    def __call__(self):
        self.fetches += 1
        return KeySet(self.keys).as_dict(private=False), 3600


def id_token(nonce, key=GOOGLE, now=1_800_000_000, kid="google-1", **changes):
    claims = {"iss": "https://accounts.google.com", "aud": CLIENT, "azp": "android-client", "sub": "google-ann",
              "email": "ann@example.org", "email_verified": True, "name": "Ann", "iat": int(now),
              "exp": int(now) + 3600, "nonce": nonce} | changes
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode({"alg": "RS256", "kid": kid}, claims, key)


@pytest.fixture
def checks():
    clock, google = Clock(), FakeGoogle(GOOGLE)
    return GoogleIdTokens(CLIENT, GoogleKeys(google, clock), Nonces(clock), clock), clock, google


def test_a_valid_id_token_gives_the_google_account_once(checks):
    ids, clock, _ = checks
    nonce = ids.nonces.issue()
    token = id_token(nonce, now=clock.now)
    assert ids.verify(token) == {"id": "google-ann", "email": "ann@example.org", "name": "Ann", "picture": None}
    with pytest.raises(InvalidIdToken, match="expired"):  # the nonce was used
        ids.verify(token)


@pytest.mark.parametrize("changes", [
    {"aud": "someone-elses-client"}, {"iss": "https://evil.example"}, {"exp": 1_800_000_000 - 120},
    {"iat": 1_800_000_000 + 600}, {"sub": ""}, {"sub": None},
])
def test_tokens_for_another_client_from_another_issuer_or_out_of_time_are_refused(checks, changes):
    ids, clock, _ = checks
    nonce = ids.nonces.issue()
    with pytest.raises(InvalidIdToken, match="not valid"):
        ids.verify(id_token(nonce, now=clock.now, **changes))
    assert ids.nonces.use(nonce)  # a refused token does not use up the nonce


def test_unverified_emails_unknown_nonces_and_forged_signatures_are_refused(checks):
    ids, clock, _ = checks
    with pytest.raises(InvalidIdToken, match="no verified email"):
        ids.verify(id_token(ids.nonces.issue(), email_verified=False))
    with pytest.raises(InvalidIdToken, match="expired"):
        ids.verify(id_token("a-nonce-we-never-gave"))
    with pytest.raises(InvalidIdToken, match="expired"):
        ids.verify(id_token(None))
    with pytest.raises(InvalidIdToken, match="not valid"):  # the same kid, but not Google's key
        ids.verify(id_token(ids.nonces.issue(), key=OTHER))
    for garbage in ("", "not.a.token", None, 5, "x" * 5000):
        with pytest.raises(InvalidIdToken, match="not valid"):
            ids.verify(garbage)


def test_a_nonce_lasts_ten_minutes_and_their_number_is_bounded(checks):
    ids, clock, _ = checks
    nonce = ids.nonces.issue()
    clock.now += 601
    with pytest.raises(InvalidIdToken, match="expired"):
        ids.verify(id_token(nonce, now=clock.now))
    nonces = Nonces(clock)
    first = nonces.issue()
    for _ in range(MAX_NONCES):
        nonces.issue()
    assert not nonces.use(first) and len(nonces._nonces) == MAX_NONCES


def test_googles_keys_are_cached_and_fetched_again_when_google_rotates_them(checks):
    ids, clock, google = checks
    ids.verify(id_token(ids.nonces.issue(), now=clock.now))
    ids.verify(id_token(ids.nonces.issue(), now=clock.now))
    assert google.fetches == 1
    new = RSAKey.generate_key(2048, parameters={"kid": "google-2", "alg": "RS256", "use": "sig"})
    google.keys.append(new)
    assert ids.verify(id_token(ids.nonces.issue(), key=new, kid="google-2", now=clock.now))["id"] == "google-ann"
    assert google.fetches == 2
    with pytest.raises(InvalidIdToken, match="not valid"):  # a kid Google does not have, even after a fetch
        ids.verify(id_token(ids.nonces.issue(), kid="unknown", now=clock.now))
    clock.now += 3601
    ids.verify(id_token(ids.nonces.issue(), now=clock.now))
    assert google.fetches == 4


def test_google_out_of_reach_is_a_clear_error():
    def down():
        raise requests.ConnectionError("no network")
    ids = GoogleIdTokens(CLIENT, GoogleKeys(down), Nonces())
    with pytest.raises(InvalidIdToken, match="could not be reached"):
        ids.verify(id_token(ids.nonces.issue(), now=time.time()))


# --- The endpoints -----------------------------------------------------------------------------------------------------
class AppConfig(Config):
    TESTING = True
    OPENROUTER_API_KEY = ""
    GOOGLE_CLIENT_ID = CLIENT


@pytest.fixture
def app(chat):
    app = create_app(AppConfig)
    app.extensions["chat_service"] = chat.service
    app.extensions["google_id_tokens"] = GoogleIdTokens(CLIENT, GoogleKeys(FakeGoogle(GOOGLE)))
    return app


def test_the_app_signs_in_with_the_id_token_and_uses_its_app_token(app, chat):
    phone = app.test_client()
    response = phone.post("/api/app/google/nonce")
    assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    token = id_token(response.get_json()["nonce"], now=time.time())
    response = phone.post("/api/app/google", json={"id_token": token})
    assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    assert response.get_json()["user"] == {"name": "Ann", "email": "ann@example.org"}
    bearer = {"Authorization": f"Bearer {response.get_json()['token']}"}
    assert phone.get("/api/app/me", headers=bearer).get_json()["user"]["email"] == "ann@example.org"
    new = phone.post("/api/chats/new", headers=bearer).get_json()["id"]
    assert chat.service.owns("google-ann", new)  # the same account as the website's Google sign-in (sub)
    again = phone.post("/api/app/google", json={"id_token": token})
    assert again.status_code == 400 and again.get_json() == {"error": "The Google sign-in has expired. Please try "
                                                                      "again."}
    assert "Set-Cookie" not in response.headers  # the app gets a token, never the website's cookie


def test_without_a_google_client_the_one_tap_sign_in_is_off(chat):
    class Off(AppConfig):
        GOOGLE_CLIENT_ID = ""
    app = create_app(Off)
    app.extensions["chat_service"] = chat.service
    assert app.test_client().post("/api/app/google/nonce").status_code == 503
    assert app.test_client().post("/api/app/google", json={"id_token": "x"}).status_code == 503
