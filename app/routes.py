from flask import Blueprint, render_template

bp = Blueprint("main", __name__)


@bp.route("/")
def index():
    return render_template("index.html")


@bp.route("/privacy")
def privacy():
    return render_template("privacy.html")


@bp.route("/terms")
def terms():
    return render_template("terms.html")


@bp.route("/mobile-app")
def mobile_app():
    return render_template("mobile_app.html")


@bp.route("/health")
def health():
    return {"status": "ok"}
