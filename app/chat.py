import re
from functools import wraps

from datetime import UTC, datetime

from flask import (Blueprint, Response, abort, current_app, jsonify, redirect, render_template, request, session,
                   url_for)

from app.agent import devlog, replies
from app.auth import current_user
from app.services import failures, offers, timezones
from app.agent.service import SIGN_IN_AGAIN, ChatStateError, SignedOut, plain_text
from app.domain.images import MAX_IMAGES, MAX_UPLOAD

bp = Blueprint("chat", __name__)
CHATS_PER_PAGE = 10  # the chat list: shown first, then loaded this many at a time as it is scrolled


def _page_arg() -> int | None:
    """?page=N (from 1); None when not given (the whole list: app versions without pagination)."""
    value = request.args.get("page")
    if value is None:
        return None
    try:
        return max(1, int(value))
    except ValueError:
        return 1


def _service():
    return current_app.extensions.get("chat_service")


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not current_user():
            # A script of the page (or the app) gets an answer it can show, never a redirect to Google's page.
            if request.path.startswith("/api/") or request.accept_mimetypes.best == "application/json":
                return jsonify(error=SIGN_IN_AGAIN), 401
            return redirect(url_for("auth.login"))
        return view(*args, **kwargs)

    return wrapped


@bp.route("/chat")
@login_required
def chats():
    """The latest chat (the chat list is beside it), or a new one for a first visit."""
    if _service() is None:
        return render_template("chat_unavailable.html"), 503
    latest = _service().latest_chat(current_user()["id"])
    return redirect(url_for("chat.show_chat", chat_id=latest) if latest else url_for("chat.new_chat"))


@bp.route("/chat/new")
@login_required
def new_chat():
    if _service() is None:
        return render_template("chat_unavailable.html"), 503
    try:
        return redirect(url_for("chat.show_chat", chat_id=_service().new_chat(current_user()["id"])))
    except SignedOut:  # the account was removed at this moment
        return redirect(url_for("auth.login"))


@bp.route("/chat/<chat_id>")
@login_required
def show_chat(chat_id):
    service = _service()
    if service is None:
        return render_template("chat_unavailable.html"), 503
    user_id = current_user()["id"]
    if not service.owns(user_id, chat_id):
        abort(404)
    first = service.chats_page(user_id, CHATS_PER_PAGE)  # the rest of the list is loaded as it is scrolled
    return render_template("chat.html", chat_id=chat_id, view=service.view(chat_id), chats=first["chats"],
                           chats_next=first["next"], chat_title=service.chat_title(user_id, chat_id),
                           developer=_is_developer(), photos=service.photos_available(user_id),
                           store_photos=service.stores_photos(user_id))


@bp.route("/chat/list")
@login_required
def chat_list_page():
    """The chat list's next entries for the website (?before=<cursor>, ?current=<open chat>): the same HTML as the
    first ones, and the cursor of the page after them. Our own stored data only."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    try:
        data = service.chats_page(current_user()["id"], CHATS_PER_PAGE, request.args.get("before"))
    except ChatStateError as error:
        return jsonify(error=str(error)), 400
    html = render_template("_chat_items.html", chats=data["chats"], chat_id=request.args.get("current"))
    return jsonify(html=html, next=data["next"])


@bp.route("/api/chat/<chat_id>/delete", methods=["POST"])
@login_required
def delete_chat(chat_id):
    """Deletes the chat; {"keep_found": true} keeps its items in Found."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    keep_found = bool((request.get_json(silent=True) or {}).get("keep_found")) if request.is_json else False
    return _run(lambda: service.delete_chat(current_user()["id"], chat_id, keep_found)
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
    service.remove_from_found(current_user()["id"], chat_id, None if item_id else numista_id, item_id)
    return jsonify(ok=True)


def _is_developer() -> bool:
    email = (current_user() or {}).get("email") or ""
    return bool(email) and email.lower() in current_app.config["DEVELOPER_EMAILS"]


@bp.route("/chat/<chat_id>/log")
@login_required
def chat_log(chat_id):
    """Developers only: the chat's developer log as a JSON file (our own data only, see app/agent/devlog.py)."""
    service = _service()
    if service is None or not _is_developer() or not service.owns(current_user()["id"], chat_id):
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
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    text = _json_field("text")
    if not text.strip():
        return jsonify(error="Empty message."), 400
    return _run(lambda: service.send(current_user()["id"], chat_id, text))


@bp.route("/api/chat/<chat_id>/kind", methods=["POST"])
@login_required
def choose_kind(chat_id):
    """The "Banknote" / "Coin" buttons."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    wants = (request.get_json(silent=True) or {}).get("wants") if request.is_json else None
    return _run(lambda: service.choose_kind(current_user()["id"], chat_id, _json_field("kind"), wants))


@bp.route("/api/chat/<chat_id>/method", methods=["POST"])
@login_required
def choose_method(chat_id):
    """The app's "By photo" / "By description" buttons (the website takes photos and words together)."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    return _run(lambda: service.choose_method(current_user()["id"], chat_id, _json_field("method")))


@bp.route("/api/chat/<chat_id>/period", methods=["POST"])
@login_required
def choose_period(chat_id):
    """The "Modern" / "Old" / "I don't know" buttons."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    return _run(lambda: service.choose_period(current_user()["id"], chat_id, _json_field("period")))


@bp.route("/api/chat/<chat_id>/mine", methods=["POST"])
@login_required
def mark_mine(chat_id):
    """"This is mine" under a listed item ({"number": 2}): Found keeps only that item."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.mark_mine(current_user()["id"], chat_id, body.get("number"), body.get("revision")))


@bp.route("/api/chat/<chat_id>/not-mine", methods=["POST"])
@login_required
def not_mine(chat_id):
    """"This is not mine" under the only item of a list ({"number": 1, "revision": 3}): it leaves Found."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.not_mine(current_user()["id"], chat_id, body.get("number"), body.get("revision")))


@bp.route("/api/chat/<chat_id>/show-held", methods=["POST"])
@login_required
def show_held(chat_id):
    """The skip button while the assistant's question is open: the kept results, no new catalog request."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    return _run(lambda: service.show_held(current_user()["id"], chat_id))


@bp.route("/api/chat/<chat_id>/verify", methods=["POST"])
@login_required
def verify_candidate(chat_id):
    """"Check in catalog" under an AI suggestion ({"number": 2, "revision": 3}): one targeted catalog lookup."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.verify(current_user()["id"], chat_id, body.get("number"), body.get("revision")))


@bp.route("/api/chat/<chat_id>/more", methods=["POST"])
@login_required
def more_search(chat_id):
    """"One more search" under a list ({"revision": 3}): exactly one more catalog request."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.more_search(current_user()["id"], chat_id, body.get("revision")))


@bp.route("/api/chat/<chat_id>/details", methods=["POST"])
@login_required
def item_details(chat_id):
    """"More details" opened under a listed item ({"number": 2}): one catalog request the first time."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.details(chat_id, body.get("number"), current_user()["id"], body.get("revision")))


@bp.route("/api/chat/<chat_id>/offers", methods=["POST"])
@login_required
def item_offers(chat_id):
    """"Where to buy" under a listed result ({"number": 1, "revision": 3}): a run of the goals agent, which chooses
    the shop search; the reply is a chat turn (messages, and the offers in "goals")."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.where_to_buy(current_user()["id"], chat_id, body.get("number"), body.get("revision")))


@bp.route("/api/chat/<chat_id>/history", methods=["POST"])
@login_required
def item_history(chat_id):
    """"History" under a listed result ({"number": 1, "revision": 3}): a run of the goals agent (a chat turn)."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.item_history(current_user()["id"], chat_id, body.get("number"), body.get("revision")))


@bp.route("/api/chat/<chat_id>/pictures", methods=["POST"])
@login_required
def enrich_pictures(chat_id):
    """{"revision": 3}: Commons pictures for the list the page shows (asked after the list is on screen)."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.enrich_pictures(current_user()["id"], chat_id, body.get("revision")))


@bp.route("/api/chat/<chat_id>/photo", methods=["POST"])
@login_required
def submit_photo(chat_id):
    """One or two photos (multipart field "photos"), alone or with the customer's words (field "text", optional). Read in
    memory only: saved only with "Save my photos"."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    if (request.content_length or 0) > MAX_UPLOAD:
        return jsonify(error="Please send at most two photos of up to 8 MB each."), 413
    files = request.files.getlist("photos")
    if len(files) > MAX_IMAGES:
        return jsonify(error="Please send one or two photos."), 400
    photos = []
    for f in files:  # `read` would copy: the request's own buffer is taken over, so a waiting upload is held once
        photos.append(f.stream.getvalue())
        f.close()
    return _run(lambda: service.submit_photos(current_user()["id"], chat_id, photos,
                                              request.form.get("text", "")))


@bp.route("/api/chat/<chat_id>/progress")
@login_required
def progress(chat_id):
    """What the running request is doing (the waiting animation asks about once a second)."""
    service = _service()
    if service is None or not service.owns(current_user()["id"], chat_id):
        abort(404)
    return jsonify(service.progress.of(chat_id))


@bp.route("/api/chat/<chat_id>/figures", methods=["POST"])
@login_required
def printing_figures(chat_id):
    """"Printing figures" under a card's "More details" ({"number": 1}): one catalog request, only on this click."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    if not service.owns(current_user()["id"], chat_id):
        abort(404)
    body = (request.get_json(silent=True) or {}) if request.is_json else {}
    return _run(lambda: service.printing_figures(chat_id, body.get("number"), current_user()["id"],
                                                 body.get("revision")))


def _json_field(name: str) -> str:
    return plain_text(str((request.get_json(silent=True) or {}).get(name, ""))) if request.is_json else ""


@bp.before_request
def _no_nul():
    """A NUL character in an address or a query is no id of ours, and PostgreSQL refuses it with an error."""
    if "\0" in request.path or any("\0" in value for value in request.args.values()):
        abort(404)


# Android apps before 0.3.0 decide "Save to Found" (a thematic list) from the button's label: any label other than
# "This is mine" meant saving. They keep that label, so the confirmation still works there; newer apps and the
# website read `saving` and show "Confirm match".
_LEGACY_APP = re.compile(r"^BanknoteAI-Android/0\.[0-2]\.")


def _for_client(reply: dict) -> dict:
    if not isinstance(reply, dict) or not _LEGACY_APP.match(request.headers.get("User-Agent", "")):
        return reply
    for message in reply.get("messages") or []:
        picker = message.get("picker") if isinstance(message, dict) else None
        if picker and not picker.get("saving") and picker.get("mine_label") == replies.MINE_LABEL:
            picker["mine_label"] = "This is mine"
    return reply


def _run(action):
    try:
        return jsonify(_for_client(action()))
    except ChatStateError as error:
        return jsonify(error=str(error)), 409
    except Exception as error:  # the page always gets JSON it can show; the details go to the (redacted) server log
        # The route pattern, not the path: no chat or photo id in the log.
        current_app.logger.exception("Chat request failed: %s %s", request.method,
                                     request.url_rule.rule if request.url_rule else "?")
        failures.record((request.view_args or {}).get("chat_id"), request.url_rule.rule if request.url_rule
                        else "", error)
        return jsonify(error="The assistant ran into a problem. Please try again in a moment."), 500


@bp.route("/found")
@login_required
def found():
    service = _service()
    if service is None:
        return render_template("found.html", entries=[], page=1, pages=1, total=0)
    data = service.found_page(current_user()["id"], _page_arg() or 1)
    return render_template("found.html", entries=data["entries"], page=data["page"], pages=data["pages"],
                           total=data["total"])


@bp.route("/settings/search")
@login_required
def search_settings():
    """Settings: the AI model, "Save my photos", the timezone and the account."""
    service = _service()
    if service is None:
        return render_template("chat_unavailable.html"), 503
    user_id = current_user()["id"]
    return render_template("search_settings.html", models=service.model_view(user_id),
                           store_photos=service.stores_photos(user_id), photos=service.photos_available(user_id),
                           timezone=service.timezone_of(user_id), timezones=timezones.names(),
                           country=service.country_of(user_id), countries=offers.choices())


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
    service.clear_account(current_user()["id"])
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
    service.remove_account(current_user()["id"])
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
    return _run(lambda: service.set_store_photos(current_user()["id"], on))


@bp.app_template_filter("local_time")
def local_time(value):
    """A stored (UTC) time in the signed-in customer's timezone: "19 Dec 2026, 19:05 CET"."""
    service, user = _service(), current_user()
    return timezones.show(value, service.timezone_of(user["id"]) if service and user else None)


@bp.route("/api/settings/timezone", methods=["POST"])
@login_required
def save_timezone():
    """{"timezone": "Europe/Berlin"}: the zone of the times shown on the website and in the app."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    zone = (request.get_json(silent=True) or {}).get("timezone") if request.is_json else None
    try:
        return jsonify(service.set_timezone(current_user()["id"], zone))
    except ChatStateError as error:
        return jsonify(error=str(error)), 400


@bp.route("/api/settings/country", methods=["POST"])
@login_required
def save_country():
    """{"country": "CZ"}: the customer's profile country (shop offers are searched there; Germany by default)."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    code = (request.get_json(silent=True) or {}).get("country") if request.is_json else None
    try:
        return jsonify(service.set_country(current_user()["id"], code))
    except ChatStateError as error:
        return jsonify(error=str(error)), 400


@bp.app_context_processor
def photo_menu():
    """"My photos" is in the menu only while the customer has at least one saved photo."""
    service = _service() if current_user() else None
    return {"has_photos": bool(service and service.has_photos(current_user()["id"]))}


@bp.route("/photos")
@login_required
def my_photos():
    """The customer's saved photos ("Save my photos"), each with a Remove button."""
    service = _service()
    if service is None:
        return render_template("photos.html", photos=[], page=1, pages=1, total=0)
    data = service.photos_page(current_user()["id"], _page_arg() or 1)
    return render_template("photos.html", photos=data["photos"], page=data["page"], pages=data["pages"],
                           total=data["total"])


@bp.route("/api/photos/<photo_id>/remove", methods=["POST"])
@login_required
def remove_photo(photo_id):
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    return _run(lambda: service.remove_photo(current_user()["id"], photo_id))


@bp.route("/api/chat/<chat_id>/photos/<photo_id>")
@login_required
def saved_photo(chat_id, photo_id):
    """A photo the customer saved with this chat (their own only); ?size=thumb: a small version for lists."""
    service = _service()
    thumb = request.args.get("size") == "thumb"
    jpeg = service.photo(current_user()["id"], chat_id, photo_id, thumb) if service else None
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
        return jsonify(service.choose_model(current_user()["id"], model_id))
    except ChatStateError as error:
        return jsonify(error=str(error)), 400


@bp.route("/api/chat/<chat_id>/usage")
@login_required
def chat_usage(chat_id):
    """This chat's usage so far (the owner only): messages, model calls, tokens, cost, catalog requests."""
    service = _service()
    if service is None or not service.owns(current_user()["id"], chat_id):
        abort(404)
    return jsonify(service.usage_of(chat_id))


# --- What the pages show, as JSON: for the Android app (docs/mobile-app.md); the website renders the same data. ---
def _iso(row: dict, key: str) -> dict:
    value = row.get(key)
    return row | {key: value.isoformat() if hasattr(value, "isoformat") else value}


@bp.route("/api/chats")
@login_required
def api_chats():
    """The chat list, last active first. ?limit=N (1-50): one page, and "next" for ?before=<next> to get the
    following page; without limit: all chats ("next" null), as app versions without paging expect."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    user_id = current_user()["id"]
    limit = request.args.get("limit")
    try:
        if limit is None:
            data = {"chats": service.chats(user_id), "next": None}
        else:
            data = service.chats_page(user_id, min(max(int(limit), 1), 50), request.args.get("before"))
    except ValueError:
        return jsonify(error="limit must be a number."), 400
    except ChatStateError as error:
        return jsonify(error=str(error)), 400
    return jsonify(chats=[_iso(c, "updated_at") for c in data["chats"]], next=data["next"])


@bp.route("/api/chats/new", methods=["POST"])
@login_required
def api_new_chat():
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    try:
        return jsonify(id=service.new_chat(current_user()["id"]))
    except SignedOut as error:
        return jsonify(error=str(error)), 401


@bp.route("/api/chat/<chat_id>")
@login_required
def api_chat(chat_id):
    """What the chat page shows: the messages and the phase (as the page's view), and whether
    the app offers "By photo"."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    user_id = current_user()["id"]
    if not service.owns(user_id, chat_id):
        abort(404)
    title = service.chat_title(user_id, chat_id)
    return jsonify(_for_client(service.view(chat_id) | {"id": chat_id, "title": title,
                                                        "photos": service.photos_available(user_id),
                                                        "store_photos": service.stores_photos(user_id)}))


@bp.route("/api/found")
@login_required
def api_found():
    """Found: ?page=N (from 1), 20 items a page, entries with only that page's items; without page: all."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    page = service.found_page(current_user()["id"], _page_arg())
    dumped = []
    for entry in page["entries"]:
        data = entry.model_dump(mode="json", exclude={"user_id"})
        for item, saved in zip(data["items"], entry.items):  # each picture's source, named as on the page
            for picture, model in zip(item["pictures"], saved.pictures):
                picture["source_name"] = model.source_name
        dumped.append(data)
    return jsonify(entries=dumped, page=page["page"], pages=page["pages"], per_page=page["per_page"],
                   total=page["total"])


@bp.route("/api/photos")
@login_required
def api_photos():
    """My photos: ?page=N (from 1), 20 a page, each with url and thumb_url (small version); without page: all."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    data = service.photos_page(current_user()["id"], _page_arg())
    return jsonify(photos=[_iso(p, "created_at") for p in data["photos"]], page=data["page"], pages=data["pages"],
                   per_page=data["per_page"], total=data["total"])


@bp.route("/api/settings")
@login_required
def api_settings():
    """The settings: the AI model choices, "Save my photos", whether photos are offered at all, and the timezone (an
    IANA name; the app converts the times itself)."""
    service = _service()
    if service is None:
        return jsonify(error="The assistant is not configured."), 503
    user_id = current_user()["id"]
    return jsonify(models=service.model_view(user_id), store_photos=service.stores_photos(user_id),
                   photos=service.photos_available(user_id), has_photos=service.has_photos(user_id),
                   timezone=service.timezone_of(user_id), country=service.country_of(user_id),
                   countries=offers.choices())


@bp.route("/help")
@login_required
def help_page():
    return render_template("help.html")
