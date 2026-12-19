from functools import wraps

from datetime import UTC, datetime

from flask import (Blueprint, Response, abort, current_app, jsonify, redirect, render_template, request, session,
                   url_for)

from app.agent import devlog
from app.services import failures
from app.agent.service import ChatStateError
from app.domain.images import MAX_BYTES, MAX_IMAGES

bp = Blueprint("chat", __name__)


def _service():
    return current_app.extensions.get("chat_service")


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user"):
            return redirect(url_for("auth.login"))
        return view(*args, **kwargs)

    return wrapped


@bp.route("/chat")
@login_required
def chats():
    """The latest chat (the chat list is beside it), or a new one for a first visit."""
    if _service() is None:
        return render_template("chat_unavailable.html"), 503
    latest = _service().latest_chat(session["user"]["id"])
    return redirect(url_for("chat.show_chat", chat_id=latest) if latest else url_for("chat.new_chat"))


@bp.route("/chat/new")
@login_required
def new_chat():
    if _service() is None:
        return render_template("chat_unavailable.html"), 503
    user = session["user"]
    _service().remember_user(user["id"], user.get("name"), user.get("email"))
    return redirect(url_for("chat.show_chat", chat_id=_service().new_chat(user["id"])))


@bp.route("/chat/<chat_id>")
@login_required
def show_chat(chat_id):
    service = _service()
    if service is None:
        return render_template("chat_unavailable.html"), 503
    user_id = session["user"]["id"]
    if not service.owns(user_id, chat_id):
        abort(404)
    return render_template("chat.html", chat_id=chat_id, view=service.view(chat_id), chats=service.chats(user_id),
                           developer=_is_developer(), photos=service.photos_available(user_id),
                           store_photos=service.stores_photos(user_id))


@bp.route("/api/chat/<chat_id>/delete", methods=["POST"])
@login_required
def delete_chat(chat_id):
    """Deletes the chat; {"keep_found": true} keeps its items in Found."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    keep_found = bool((request.get_json(silent=True) or {}).get("keep_found")) if request.is_json else False
    return _run(lambda: service.delete_chat(session["user"]["id"], chat_id, keep_found)
                or {"redirect": url_for("chat.chats")})


@bp.route("/api/found/remove", methods=["POST"])
@login_required
def remove_from_found():
    """Removes an item ({"chat_id", "item_id"} or {"chat_id", "numista_id"}) or a whole entry ({"chat_id"})."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    chat_id, numista_id = _json_field("chat_id"), _json_field("numista_id") or None
    item_id = _json_field("item_id") or None  # also for an AI suggestion, which has no N#
    if not chat_id:
        return jsonify(error="No entry given."), 400
    service.remove_from_found(session["user"]["id"], chat_id, None if item_id else numista_id, item_id)
    return jsonify(ok=True)


def _is_developer() -> bool:
    email = (session.get("user") or {}).get("email") or ""
    return bool(email) and email.lower() in current_app.config["DEVELOPER_EMAILS"]


@bp.route("/chat/<chat_id>/log")
@login_required
def chat_log(chat_id):
    """Developers only: the chat's developer log as a JSON file (our own data only, see app/agent/devlog.py)."""
    service = _service()
    if service is None or not _is_developer() or not service.owns(session["user"]["id"], chat_id):
        abort(404)
    name = f"chat-{chat_id[:8]}-{datetime.now(UTC):%Y%m%d-%H%M}.json"
    return Response(devlog.to_json(service.developer_log(chat_id)), mimetype="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


# JSON only: a cross-site form cannot send application/json without a CORS preflight, and the session cookie is
# SameSite=Lax, so other sites cannot post messages in the customer's name.
@bp.route("/api/chat/<chat_id>/messages", methods=["POST"])
@login_required
def send_message(chat_id):
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    text = _json_field("text")
    if not text.strip():
        return jsonify(error="Empty message."), 400
    return _run(lambda: service.send(session["user"]["id"], chat_id, text))


@bp.route("/api/chat/<chat_id>/kind", methods=["POST"])
@login_required
def choose_kind(chat_id):
    """The "Banknote" / "Coin" buttons."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    return _run(lambda: service.choose_kind(session["user"]["id"], chat_id, _json_field("kind")))


@bp.route("/api/chat/<chat_id>/method", methods=["POST"])
@login_required
def choose_method(chat_id):
    """The "By photo" (not available yet) / "By description" buttons."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    return _run(lambda: service.choose_method(session["user"]["id"], chat_id, _json_field("method")))


@bp.route("/api/chat/<chat_id>/period", methods=["POST"])
@login_required
def choose_period(chat_id):
    """The "Modern" / "Old" / "I don't know" buttons."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    return _run(lambda: service.choose_period(session["user"]["id"], chat_id, _json_field("period")))


@bp.route("/api/chat/<chat_id>/mine", methods=["POST"])
@login_required
def mark_mine(chat_id):
    """"This is mine" under a listed item ({"number": 2}): Found keeps only that item."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.mark_mine(session["user"]["id"], chat_id, body.get("number"), body.get("revision")))


@bp.route("/api/chat/<chat_id>/verify", methods=["POST"])
@login_required
def verify_candidate(chat_id):
    """"Check in catalog" under an AI suggestion ({"number": 2, "revision": 3}): one targeted catalog lookup."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.verify(session["user"]["id"], chat_id, body.get("number"), body.get("revision")))


@bp.route("/api/chat/<chat_id>/more", methods=["POST"])
@login_required
def more_search(chat_id):
    """"One more search" under a list ({"revision": 3}): exactly one more catalog request."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.more_search(session["user"]["id"], chat_id, body.get("revision")))


@bp.route("/api/chat/<chat_id>/details", methods=["POST"])
@login_required
def item_details(chat_id):
    """"More details" opened under a listed item ({"number": 2}): one catalog request the first time."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.details(chat_id, body.get("number"), session["user"]["id"], body.get("revision")))


@bp.route("/api/chat/<chat_id>/pictures", methods=["POST"])
@login_required
def enrich_pictures(chat_id):
    """{"revision": 3}: Commons pictures for the list the page shows (asked after the list is on screen)."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.enrich_pictures(session["user"]["id"], chat_id, body.get("revision")))


@bp.route("/api/chat/<chat_id>/photo", methods=["POST"])
@login_required
def submit_photo(chat_id):
    """One or two photos of the upload step (multipart field "photos"). Read in memory only: never saved."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    if (request.content_length or 0) > MAX_IMAGES * MAX_BYTES + 256 * 1024:
        return jsonify(error="Please send at most two photos of up to 8 MB each."), 413
    files = request.files.getlist("photos")
    if len(files) > MAX_IMAGES:
        return jsonify(error="Please send one or two photos."), 400
    photos = [f.read(MAX_BYTES + 1) for f in files]  # one byte more: a larger file is refused, not cut
    return _run(lambda: service.submit_photos(session["user"]["id"], chat_id, photos))


@bp.route("/api/chat/<chat_id>/progress")
@login_required
def progress(chat_id):
    """What the running request is doing (the waiting animation asks about once a second)."""
    service = _service()
    if service is None or not service.owns(session["user"]["id"], chat_id):
        abort(404)
    return jsonify(service.progress.of(chat_id))


@bp.route("/api/chat/<chat_id>/figures", methods=["POST"])
@login_required
def printing_figures(chat_id):
    """"Printing figures" under a card's "More details" ({"number": 1}): one catalog request, only on this click."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(session["user"]["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.printing_figures(chat_id, body.get("number"), session["user"]["id"],
                                                 body.get("revision")))


def _json_field(name: str) -> str:
    return str((request.get_json(silent=True) or {}).get(name, "")) if request.is_json else ""


def _run(action):
    try:
        return jsonify(action())
    except ChatStateError as error:
        return jsonify(error=str(error)), 409
    except Exception as error:  # the page always gets JSON it can show; the details go to the (redacted) server log
        current_app.logger.exception("Chat request failed: %s", request.path)
        failures.record((request.view_args or {}).get("chat_id"), request.url_rule.rule if request.url_rule
                        else "", error)
        return jsonify(error="The assistant ran into a problem. Please try again in a moment."), 500


@bp.route("/found")
@login_required
def found():
    service = _service()
    entries = service.found(session["user"]["id"]) if service else []
    return render_template("found.html", entries=entries)


@bp.route("/settings/search")
@login_required
def search_settings():
    """Search settings: the AI model and "Save my photos". Changes apply from the next message."""
    service = _service()
    if service is None:
        return render_template("chat_unavailable.html"), 503
    user_id = session["user"]["id"]
    return render_template("search_settings.html", models=service.model_view(user_id),
                           store_photos=service.stores_photos(user_id), photos=service.photos_available(user_id))


def _confirmed(word: str) -> bool:
    """The account actions need {"confirm": "<word>"} as JSON: sent by the page after its dialog, never by a plain
    form (a cross-site form cannot send JSON without the browser asking first)."""
    return request.is_json and (request.get_json(silent=True) or {}).get("confirm") == word


@bp.route("/api/account/clear", methods=["POST"])
@login_required
def clear_account():
    """Clear all data in the account (confirmed in the page's dialog). The account stays."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not _confirmed("clear"):
        return jsonify(error="Please confirm."), 400
    service.clear_account(session["user"]["id"])
    return jsonify(redirect=url_for("chat.search_settings"))


@bp.route("/api/account/remove", methods=["POST"])
@login_required
def remove_account():
    """Remove the account and all its data (confirmed in the page's dialog), then sign out."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not _confirmed("remove"):
        return jsonify(error="Please confirm."), 400
    service.remove_account(session["user"]["id"])
    session.clear()
    return jsonify(redirect=url_for("main.index"))


@bp.route("/api/settings/photos", methods=["POST"])
@login_required
def save_photo_setting():
    """{"store": true | false}: keep the photos this customer uploads from now on (off by default)."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    on = (request.get_json(silent=True) or {}).get("store") if request.is_json else None
    return _run(lambda: service.set_store_photos(session["user"]["id"], on))


@bp.app_context_processor
def photo_menu():
    """"My photos" is in the menu only while the customer has at least one saved photo."""
    service = _service() if session.get("user") else None
    return {"has_photos": bool(service and service.has_photos(session["user"]["id"]))}


@bp.route("/photos")
@login_required
def my_photos():
    """The customer's saved photos ("Save my photos"), each with a Remove button."""
    service = _service()
    photos = service.my_photos(session["user"]["id"]) if service else []
    return render_template("photos.html", photos=photos)


@bp.route("/api/photos/<photo_id>/remove", methods=["POST"])
@login_required
def remove_photo(photo_id):
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    return _run(lambda: service.remove_photo(session["user"]["id"], photo_id))


@bp.route("/api/chat/<chat_id>/photos/<photo_id>")
@login_required
def saved_photo(chat_id, photo_id):
    """A photo the customer saved with this chat (their own only)."""
    service = _service()
    jpeg = service.photo(session["user"]["id"], chat_id, photo_id) if service else None
    if jpeg is None:
        abort(404)
    return Response(jpeg, mimetype="image/jpeg", headers={"Cache-Control": "private, max-age=3600",
                                                          "X-Content-Type-Options": "nosniff"})


@bp.route("/api/settings/model", methods=["POST"])
@login_required
def save_model_choice():
    """{"model": "<allowed id>"}: the model for this customer's next messages (only allowlisted ids)."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    model_id = (request.get_json(silent=True) or {}).get("model") if request.is_json else None
    try:
        return jsonify(service.choose_model(session["user"]["id"], model_id))
    except ChatStateError as error:
        return jsonify(error=str(error)), 400


@bp.route("/api/chat/<chat_id>/usage")
@login_required
def chat_usage(chat_id):
    """This chat's usage so far (the owner only): messages, model calls, tokens, cost, catalog requests."""
    service = _service()
    if service is None or not service.owns(session["user"]["id"], chat_id):
        abort(404)
    return jsonify(service.usage_of(chat_id))


@bp.route("/help")
@login_required
def help_page():
    return render_template("help.html")
