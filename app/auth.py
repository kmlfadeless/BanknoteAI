from authlib.integrations.flask_client import OAuth
from authlib.integrations.base_client.errors import OAuthError
from flask import Blueprint, abort, current_app, flash, redirect, session, url_for

bp = Blueprint("auth", __name__)

oauth = OAuth()
oauth.register(
    name="google",
    server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
    client_kwargs={"scope": "openid email profile"},
)


@bp.route("/login")
def login():
    if not current_app.config["GOOGLE_CLIENT_ID"]:
        abort(503, "Google sign-in is not configured.")
    redirect_uri = url_for("auth.callback", _external=True)
    return oauth.google.authorize_redirect(redirect_uri)


@bp.route("/auth/google/callback")
def callback():
    try:
        token = oauth.google.authorize_access_token()
    except OAuthError:
        # e.g. the user pressed "Cancel" on Google's consent screen
        flash("Sign-in was cancelled or failed. Please try again.")
        return redirect(url_for("main.index"))

    info = token["userinfo"]
    session.clear()
    session["user"] = {
        "id": info["sub"],
        "email": info.get("email"),
        "name": info.get("name") or info.get("email"),
        "picture": info.get("picture"),
    }
    return redirect(url_for("main.index"))


@bp.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("main.index"))
