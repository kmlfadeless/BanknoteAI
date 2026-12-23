import time

from authlib.integrations.flask_client import OAuth
from authlib.integrations.base_client.errors import OAuthError
from flask import (Blueprint, abort, current_app, flash, g, jsonify, make_response, redirect, render_template,
                   request, session, url_for)

from app.services.app_tokens import CHALLENGE_PATTERN
from app.services.google_id import GoogleIdTokens, InvalidIdToken

bp = Blueprint("auth", __name__)

oauth = OAuth()
oauth.register(
    name="google",
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)

# The Android app's sign-in (app/services/app_tokens.py): the browser hands the one-time code to the app here.
APP_LINK = "banknoteai://signed-in"
APP_SIGN_IN_SECONDS = 600  # an app sign-in started in the browser must finish within 10 minutes


def current_user() -> dict | None:
    """The signed-in customer: from the app's token on an /api/ call, otherwise from the website's session."""
    if "app_user" in g:
        return g.app_user
    return session.get("user")


def _service():
    return current_app.extensions.get("chat_service")


@bp.before_app_request
def _website_account():
    """The website's session is only a signed cookie: it is good while its account exists. After "Remove my account" the
    other browsers are signed out too, also when the customer has signed in again since (another account: `since`).
    Sessions from before this check are taken over with their account."""
    user, service = session.get("user"), _service()
    if user is None or service is None or request.endpoint == "static" or request.headers.get("Authorization") is not None:
        return
    since = service.account_since(user["id"])
    if since is None or user.get("since", since) != since:
        session.clear()
    elif "since" not in user:
        session["user"] = {**user, "since": since}


SAFE_METHODS = ("GET", "HEAD", "OPTIONS")


@bp.before_app_request
def _same_origin():
    """Cross-site request forgery: a state-changing request signed in by the session cookie must come from this
    site's own pages. SameSite=Lax already keeps the cookie off cross-site requests, but other *.lozhkin.dev sites
    count as the same "site"; the browser's Origin and Sec-Fetch-Site headers tell them apart. Requests without
    these headers (the Android app, which signs in with a Bearer token, never the cookie) are not affected."""
    if request.method in SAFE_METHODS or request.headers.get("Authorization") is not None:
        return None
    fetch_site = request.headers.get("Sec-Fetch-Site")
    origin = request.headers.get("Origin")
    if fetch_site in ("cross-site", "same-site") or (origin is not None and origin != request.host_url.rstrip("/")):
        if request.path.startswith("/api/"):
            return jsonify(error="This request did not come from this website."), 403
        abort(403)
    return None


@bp.before_app_request
def _app_token():
    """A request with an Authorization header comes from the app: it must carry a valid token and may only reach
    /api/. Cookies are not used for it then."""
    header = request.headers.get("Authorization")
    if header is None:
        return None
    scheme, _, token = header.partition(" ")
    service = _service()
    user = None
    if scheme.lower() == "bearer" and service is not None and request.path.startswith("/api/"):
        user = service.app_tokens.user_for(token.strip())
    if user is None:
        return jsonify(error="Please sign in again."), 401
    g.app_user = user
    return None


def _google():
    if not current_app.config["GOOGLE_CLIENT_ID"]:
        abort(503, "Google sign-in is not configured.")
    redirect_uri = url_for("auth.callback", _external=True)
    return oauth.google.authorize_redirect(redirect_uri)


@bp.route("/login")
def login():
    session.pop("app_challenge", None)  # a plain website sign-in
    return _google()


@bp.route("/app/login")
def app_login():
    """Opened by the Android app in the phone's browser, with the PKCE challenge of its verifier."""
    challenge = request.args.get("challenge", "")
    if not CHALLENGE_PATTERN.match(challenge):
        abort(400, "This sign-in link is not valid. Please start again in the app.")
    if _service() is None:
        abort(503, "The assistant is not configured.")
    session["app_challenge"] = {"challenge": challenge, "at": time.time()}
    return _google()


@bp.route("/auth/google/callback")
def callback():
    try:
        token = oauth.google.authorize_access_token()
    except OAuthError:
        # e.g. the user pressed "Cancel" on Google's consent screen
        session.pop("app_challenge", None)
        flash("Sign-in was cancelled or failed. Please try again.")
        return redirect(url_for("main.index"))

    info = token["userinfo"]
    pending = session.get("app_challenge")
    session.clear()
    session.permanent = True  # PERMANENT_SESSION_LIFETIME (config.py)
    session["user"] = {
        "id": info["sub"],
        "email": info.get("email"),
        "name": info.get("name") or info.get("email"),
        "picture": info.get("picture"),
    }
    service = _service()
    if service is not None:
        service.remember_user(info["sub"], session["user"]["name"], session["user"]["email"])
        session["user"]["since"] = service.account_since(info["sub"])
    if pending and service is not None and time.time() - pending.get("at", 0) < APP_SIGN_IN_SECONDS:
        code = service.sign_in_codes.issue(session["user"], pending["challenge"])
        response = make_response(render_template("app_signed_in.html", link=f"{APP_LINK}?code={code}"))
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response
    return redirect(url_for("main.index"))


@bp.route("/api/app/token", methods=["POST"])
def app_token():
    """The app exchanges the one-time code and its verifier for an app token."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    body = request.get_json(silent=True) or {}
    user = service.sign_in_codes.redeem(str(body.get("code") or ""), str(body.get("verifier") or ""))
    if user is None:
        return jsonify(error="The sign-in has expired. Please sign in again."), 400
    service.remember_user(user["id"], user.get("name"), user.get("email"))
    response = jsonify(token=service.app_tokens.issue(user), user={"name": user["name"], "email": user["email"]})
    response.headers["Cache-Control"] = "no-store"
    return response


def _google_ids() -> GoogleIdTokens:
    """The one-tap sign-in's checks (app/services/google_id.py), for the website's Google client."""
    return current_app.extensions.setdefault("google_id_tokens",
                                             GoogleIdTokens(current_app.config["GOOGLE_CLIENT_ID"]))


@bp.route("/api/app/google/nonce", methods=["POST"])
def app_google_nonce():
    """A single-use nonce for the phone's Google account sheet (10 minutes)."""
    if _service() is None or not current_app.config["GOOGLE_CLIENT_ID"]:
        return jsonify(error="Google sign-in is not configured."), 503
    response = jsonify(nonce=_google_ids().nonces.issue())
    response.headers["Cache-Control"] = "no-store"
    return response


@bp.route("/api/app/google", methods=["POST"])
def app_google():
    """The app's one-tap sign-in: Google's ID token (with a nonce from above) for an app token."""
    service = _service()
    if service is None or not current_app.config["GOOGLE_CLIENT_ID"]:
        return jsonify(error="Google sign-in is not configured."), 503
    body = request.get_json(silent=True) or {}
    try:
        user = _google_ids().verify(body.get("id_token"))
    except InvalidIdToken as error:
        return jsonify(error=str(error)), 400
    service.remember_user(user["id"], user.get("name"), user.get("email"))
    response = jsonify(token=service.app_tokens.issue(user), user={"name": user["name"], "email": user["email"]})
    response.headers["Cache-Control"] = "no-store"
    return response


@bp.route("/api/app/me")
def app_me():
    """Who the app's token signs in as (the app checks its saved token with it)."""
    user = current_user()
    if user is None:
        return jsonify(error="Please sign in."), 401
    return jsonify(user={"name": user["name"], "email": user["email"]})


@bp.route("/api/app/logout", methods=["POST"])
def app_logout():
    """Signs the app out: its token stops working."""
    if "app_user" not in g:
        return jsonify(error="Please sign in."), 401
    _, _, token = request.headers.get("Authorization", "").partition(" ")
    _service().app_tokens.revoke(token.strip())
    return jsonify(ok=True)


@bp.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("main.index"))
