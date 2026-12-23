"""The /api/ compatibility baseline (stage 1): which routes exist, who calls them (the Android app, the website's
pages), and the fields and types both clients read from real Flask responses. Offline and synthetic: the Demo
Republic catalog, made-up pictures and a made-up Google key; no catalog record, no credential.

Contract assertions, not snapshots: a field may be added freely; a field a client reads may not disappear or change
its type. `pytest --export-api-fixtures` also writes the responses, with fixed ids and times, to tests/fixtures/api/
for the app's own tests.
"""

import io
import json
import re
from pathlib import Path

import pytest

from app import create_app
from app.auth import oauth
from app.services.google_id import GoogleIdTokens, GoogleKeys
from config import Config
from tests import api_consumers
from tests.conftest import sign_in
from tests.test_app_google_sign_in import CLIENT, GOOGLE, FakeGoogle, id_token
from tests.test_app_sign_in import VERIFIER, browser_sign_in
from tests.test_graph import LIST, OUR_50
from tests.test_photos import BACK, FRONT, FakeAnalyzer, photo
from tests.test_pictures import DEMO_FILES

FIXTURES = Path(__file__).parent / "fixtures" / "api"
ANN = {"id": "user-1", "email": "ann@example.org", "name": "Ann"}

# The routes as declared in app/auth.py and app/chat.py at the reviewed snapshot (f4b2e9e). A change here is a
# change of the contract: both clients must be checked.
API_ROUTES = {
    ("POST", "/api/app/token"), ("POST", "/api/app/google/nonce"), ("POST", "/api/app/google"),
    ("GET", "/api/app/me"), ("POST", "/api/app/logout"),
    ("GET", "/api/chats"), ("POST", "/api/chats/new"), ("GET", "/api/chat/<chat_id>"),
    ("POST", "/api/chat/<chat_id>/delete"), ("POST", "/api/chat/<chat_id>/messages"),
    ("POST", "/api/chat/<chat_id>/kind"), ("POST", "/api/chat/<chat_id>/method"),
    ("POST", "/api/chat/<chat_id>/period"), ("POST", "/api/chat/<chat_id>/mine"),
    ("POST", "/api/chat/<chat_id>/not-mine"), ("POST", "/api/chat/<chat_id>/show-held"),
    ("POST", "/api/chat/<chat_id>/offers"), ("POST", "/api/chat/<chat_id>/history"), ("POST", "/api/settings/country"),
    ("POST", "/api/chat/<chat_id>/verify"), ("POST", "/api/chat/<chat_id>/more"),
    ("POST", "/api/chat/<chat_id>/details"), ("POST", "/api/chat/<chat_id>/figures"),
    ("POST", "/api/chat/<chat_id>/pictures"), ("POST", "/api/chat/<chat_id>/photo"),
    ("GET", "/api/chat/<chat_id>/progress"), ("GET", "/api/chat/<chat_id>/usage"),
    ("GET", "/api/chat/<chat_id>/photos/<photo_id>"),
    ("GET", "/api/found"), ("POST", "/api/found/remove"), ("GET", "/api/photos"),
    ("POST", "/api/photos/<photo_id>/remove"), ("GET", "/api/settings"), ("POST", "/api/settings/model"),
    ("POST", "/api/settings/photos"), ("POST", "/api/settings/timezone"),
    ("POST", "/api/account/clear"), ("POST", "/api/account/remove"),
}
# Kept although no page script calls them: the app's reads and sign-in, and the chat's usage (no client yet).
NOT_IN_WEBSITE_SCRIPTS = {
    ("POST", "/api/app/token"), ("POST", "/api/app/google/nonce"), ("POST", "/api/app/google"),
    ("GET", "/api/app/me"), ("POST", "/api/app/logout"), ("GET", "/api/chats"), ("POST", "/api/chats/new"),
    ("GET", "/api/chat/<chat_id>"), ("GET", "/api/found"), ("GET", "/api/photos"), ("GET", "/api/settings"),
    ("GET", "/api/chat/<chat_id>/usage"),
    ("POST", "/api/chat/<chat_id>/method"),  # the app asks for photo or description; the website takes both together
}


def api_routes(app) -> set[tuple[str, str]]:
    return {(m, r.rule) for r in app.url_map.iter_rules() if r.rule.startswith("/api/")
            for m in r.methods - {"HEAD", "OPTIONS"}}


class ContractConfig(Config):
    TESTING = True
    OPENROUTER_API_KEY = ""
    GOOGLE_CLIENT_ID = CLIENT


@pytest.fixture
def app(chat, monkeypatch):
    app = create_app(ContractConfig)
    app.extensions["chat_service"] = chat.service
    app.extensions["google_id_tokens"] = GoogleIdTokens(CLIENT, GoogleKeys(FakeGoogle(GOOGLE)))
    google = oauth.create_client("google")
    monkeypatch.setattr(google, "authorize_redirect", lambda uri: __import__("flask").redirect("https://x.example"))
    monkeypatch.setattr(google, "authorize_access_token", lambda: {"userinfo": {"sub": "user-1", **{
        k: ANN[k] for k in ("email", "name")}}})
    return app


@pytest.fixture
def browser(app):
    """The website: the session cookie."""
    client = app.test_client()
    sign_in(client, dict(ANN))
    return client


class Phone:
    """The app: no cookies, a Bearer token on every call (as banknoteai/api.py sends it)."""

    def __init__(self, app, token):
        self.client, self.headers = app.test_client(use_cookies=False), {"Authorization": f"Bearer {token}"}

    def get(self, path, **kwargs):
        return self.client.get(path, headers=self.headers, **kwargs)

    def post(self, path, **kwargs):
        return self.client.post(path, headers=self.headers, **kwargs)


@pytest.fixture
def phone(app):
    code = browser_sign_in(app)
    response = app.test_client(use_cookies=False).post("/api/app/token", json={"code": code, "verifier": VERIFIER})
    return Phone(app, response.get_json()["token"])


# --- Exporting the responses as fixtures (fixed ids and times) ------------------------------------------------------
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)?")


def normalized(data, names: dict[str, str]):
    """The same response with the random ids replaced by fixed names and every time by one fixed time."""
    if isinstance(data, dict):
        return {normalized(k, names): normalized(v, names) for k, v in data.items()}
    if isinstance(data, list):
        return [normalized(v, names) for v in data]
    if isinstance(data, str):
        for value, name in sorted(names.items(), key=lambda kv: -len(kv[0])):
            data = data.replace(value, name)
        return _TIME.sub("2026-01-01T00:00:00+00:00", data)
    return data


@pytest.fixture
def export(request):
    """export(name, response json, ids): written to tests/fixtures/api/<name>.json with --export-api-fixtures."""
    on = request.config.getoption("--export-api-fixtures")

    def write(name, data, names):
        if on:
            FIXTURES.mkdir(parents=True, exist_ok=True)
            (FIXTURES / f"{name}.json").write_text(json.dumps(normalized(data, names), indent=1, sort_keys=True,
                                                              ensure_ascii=False) + "\n", encoding="utf-8")
        return data
    return write


# --- Contract checks: required fields and their types ----------------------------------------------------------------
def has(data: dict, **types):
    """Each named field is there with that type (a tuple of types: any of them)."""
    assert isinstance(data, dict), data
    for name, kind in types.items():
        assert name in data, f"missing {name!r} in {sorted(data)}"
        assert isinstance(data[name], kind), f"{name!r} is {type(data[name]).__name__}, not {kind}"


OPT_STR = (str, type(None))


def check_message(message):
    has(message, role=str, text=str)
    assert message["role"] in ("user", "assistant")
    if "photos" in message:
        assert all(re.fullmatch(r"/api/chat/[^/]+/photos/[^/]+", p) for p in message["photos"])
    if "picker" in message:
        check_picker(message["picker"])
    if "card" in message:
        has(message["card"], cards=list, footer=str)
        for card in message["card"]["cards"]:
            has(card, number=int, numista_id=str, url=OPT_STR, images=list, rows=list, about=str, note=str)
            assert all(isinstance(r, list) and len(r) == 2 for r in card["rows"])


def check_picker(picker):
    has(picker, intro=str, footer=str, items=list, mine_buttons=bool, revision=int, mine_label=str, more_search=bool)
    for item in picker["items"]:
        has(item, number=int, numista_id=str, url=OPT_STR, images=list, ids=str, note=str, status=str, source=str,
            ai=bool, checkable=bool)
        assert "title" in item and isinstance(item["title"], str)  # catalog data or our own
        for key in ("links", "fallbacks"):
            if key in item:
                assert isinstance(item[key], list)
        for credit in item.get("credits") or []:
            has(credit, page=str, author=str, licence=str, source=str)
        for museum in item.get("museum") or []:
            has(museum, source=str, url=str)


def check_view(view):
    """GET /api/chat/<id>: the page's view, its title and the photo switches."""
    has(view, id=str, title=OPT_STR, messages=list, phase=OPT_STR, kind=OPT_STR, found_count=int, mine=list,
        photo_offered=bool, photos=bool, store_photos=bool)
    for message in view["messages"]:
        check_message(message)


def check_turn(reply):
    """A button's or a message's reply (service._run)."""
    has(reply, messages=list, phase=OPT_STR, kind=OPT_STR, found_count=int, mine=list, more_search=bool,
        photo_offered=bool, user_text=OPT_STR, chat_title=OPT_STR, usage=dict)
    assert "user_photos" in reply
    has(reply["usage"], message=dict, chat=dict)
    has(reply["usage"]["message"], catalog_requests=int)
    for message in reply["messages"]:
        check_message(message)
        assert message["role"] == "assistant"


def check_details(details, figures: str):
    """"More details": figures "missing" (no key: an AI suggestion or expired data), "null" (not asked yet), "empty"
    (asked, none known) or "populated"."""
    has(details, more=list, about=str, expired=bool)
    assert all(isinstance(r, list) and len(r) == 2 for r in details["more"])
    if figures == "missing":
        assert "figures" not in details
    else:
        has(details, figures_label=str)
        expected = {"null": type(None), "empty": str, "populated": str}[figures]
        assert isinstance(details["figures"], expected)
        assert (details["figures"] == "") == (figures == "empty")


def error(response, status):
    assert response.status_code == status, (response.status_code, response.get_data(as_text=True)[:200])
    has(response.get_json(), error=str)


# --- Routes and consumers --------------------------------------------------------------------------------------------
def test_the_api_routes_are_the_baseline(app):
    missing = API_ROUTES - api_routes(app)  # a new route is fine; a baseline route must stay as it is
    assert not missing, f"baseline /api/ routes removed or changed their method: {sorted(missing)}"


def test_every_call_the_app_builds_is_a_route(app):
    calls = api_consumers.load_android_calls()
    pairs = {(m, p) for m, p, _ in calls}
    assert len(pairs) == len(calls)
    assert pairs | set(api_consumers.INDIRECT) <= api_routes(app)
    unused = API_ROUTES - pairs - set(api_consumers.INDIRECT)  # of the baseline routes
    assert unused == {("GET", "/api/chat/<chat_id>/usage")}  # kept: no client reads it yet


def test_the_app_calls_listed_are_those_of_its_source():
    """Only where the app's checkout is beside this one (not in the test container)."""
    source = api_consumers.ROOT.parent / "BanknoteAI-mobile" / "banknoteai" / "api.py"
    if not source.exists():
        pytest.skip("BanknoteAI-mobile is not checked out beside this repository")
    found = api_consumers.android_calls(source.read_text(encoding="utf-8"))
    assert [list(c) for c in found] == [list(c) for c in api_consumers.load_android_calls()]


def test_every_url_of_the_website_pages_is_a_route(app):
    calls = api_consumers.website_calls(app)
    pairs = {(m, p) for m, p, _ in calls}
    page_routes = {(m, r.rule) for r in app.url_map.iter_rules() for m in r.methods - {"HEAD", "OPTIONS"}}
    assert {c for c in pairs if c[1].startswith("/api/")} <= api_routes(app)
    # Website-only: the chat list's next entries as HTML (the app uses GET /api/chats?limit&before instead).
    assert {c for c in pairs if not c[1].startswith("/api/")} == {("GET", "/chat/list")} <= page_routes
    assert API_ROUTES - pairs == NOT_IN_WEBSITE_SCRIPTS  # of the baseline routes


# --- Sign-in: cookie and Bearer; both app sign-ins ------------------------------------------------------------------
def test_the_browser_sign_in_gives_a_token_for_the_api_only(app, export):
    code = browser_sign_in(app)
    raw = app.test_client(use_cookies=False)
    response = raw.post("/api/app/token", json={"code": code, "verifier": VERIFIER})
    assert response.status_code == 200 and response.headers["Cache-Control"] == "no-store"
    data = response.get_json()
    has(data, token=str, user=dict)
    has(data["user"], name=str, email=str)
    export("app_token", data, {data["token"]: "app-token-1"})
    phone = Phone(app, data["token"])
    me = phone.get("/api/app/me")
    assert me.status_code == 200 and me.get_json() == {"user": {"name": "Ann", "email": "ann@example.org"}}
    export("app_me", me.get_json(), {})
    assert phone.get("/found").status_code == 401  # a token reaches only /api/
    error(raw.get("/api/app/me", headers={"Authorization": "Bearer made-up"}), 401)
    error(raw.get("/api/app/me", headers={"Authorization": "Basic abc"}), 401)
    assert phone.post("/api/app/logout").get_json() == {"ok": True}
    error(phone.get("/api/chats"), 401)  # revoked


def test_the_one_tap_sign_in_gives_the_same_token(app, export):
    raw = app.test_client(use_cookies=False)
    nonce = raw.post("/api/app/google/nonce")
    assert nonce.status_code == 200 and nonce.headers["Cache-Control"] == "no-store"
    has(nonce.get_json(), nonce=str)
    export("app_google_nonce", nonce.get_json(), {nonce.get_json()["nonce"]: "nonce-1"})
    token = id_token(nonce.get_json()["nonce"], now=__import__("time").time())
    signed = raw.post("/api/app/google", json={"id_token": token})
    assert signed.status_code == 200
    data = signed.get_json()
    has(data, token=str, user=dict)
    has(data["user"], name=str, email=str)
    export("app_google", data, {data["token"]: "app-token-1"})
    assert Phone(app, data["token"]).get("/api/chats").status_code == 200
    error(raw.post("/api/app/google", json={"id_token": token}), 400)  # the nonce was used


def test_a_cookie_and_a_token_reach_the_same_reads_and_a_header_never_falls_back_to_the_cookie(app, browser, phone):
    for path in ("/api/chats", "/api/found", "/api/photos", "/api/settings"):
        by_cookie, by_token = browser.get(path), phone.get(path)
        assert by_cookie.status_code == by_token.status_code == 200
        assert by_cookie.get_json().keys() == by_token.get_json().keys()
    error(browser.get("/api/chats", headers={"Authorization": "Bearer made-up"}), 401)
    assert app.test_client().get("/api/chats").status_code == 401  # neither: an answer the page can show
    error(browser.post("/api/app/logout"), 401)  # signing out is for a token only


# --- Chats: list, new, reopen ---------------------------------------------------------------------------------------
def test_new_chat_list_and_reopening(chat, browser, phone, export):
    new = phone.post("/api/chats/new")
    has(new.get_json(), id=str)
    assert new.get_json()["id"] == chat.id  # a chat that has not started is reopened, not made again
    names = {chat.id: "chat-1"}
    export("chats_new", new.get_json(), names)
    listed = phone.get("/api/chats").get_json()
    has(listed, chats=list)
    for row in listed["chats"]:
        has(row, id=str, title=OPT_STR, updated_at=OPT_STR, found_count=int)
    export("chats", listed, names)
    view = phone.get(f"/api/chat/{chat.id}").get_json()
    check_view(view)
    assert view["phase"] == "choose_kind" and view["messages"]
    export("chat_new_view", view, names)
    assert browser.get(f"/api/chat/{chat.id}").get_json() == view  # the same view for the website


# --- A whole chat through the app: buttons, list, details, figures, pictures, mine, Found -----------------------------
def listed_chat(chat, phone, period="unknown"):
    base = f"/api/chat/{chat.id}"
    kind = phone.post(f"{base}/kind", json={"kind": "banknote"})
    assert kind.status_code == 200
    check_turn(kind.get_json())
    era = phone.post(f"{base}/period", json={"period": period})
    assert era.status_code == 200, era.get_json()
    check_turn(era.get_json())
    chat.brain.queue(intent="describe", criteria_update=LIST)
    reply = phone.post(f"{base}/messages", json={"text": "Demo Republic dollars"})
    assert reply.status_code == 200
    check_turn(reply.get_json())
    return kind.get_json(), era.get_json(), reply.get_json()


@pytest.mark.parametrize("period", ["modern", "historical", "old", "unknown"])
def test_every_period_and_its_old_alias_is_accepted(chat, phone, period):
    base = f"/api/chat/{chat.id}"
    phone.post(f"{base}/kind", json={"kind": "banknote"})
    reply = phone.post(f"{base}/period", json={"period": period})
    assert reply.status_code == 200
    check_turn(reply.get_json())
    error(phone.post(f"{base}/period", json={"period": "medieval"}), 409)


def test_a_list_with_pictures_details_figures_mine_and_found(chat, phone, export):
    chat.pictures.files = DEMO_FILES
    names = {chat.id: "chat-1"}
    kind, era, reply = listed_chat(chat, phone)
    export("turn_kind", kind, names)
    export("turn_period", era, names)
    export("turn_list", reply, names)
    [message] = [m for m in reply["messages"] if "picker" in m]
    picker = message["picker"]
    assert reply["phase"] == "results" and picker["mine_label"] == "Confirm match" and picker["mine_buttons"]
    assert [i["number"] for i in picker["items"]] == list(range(1, len(picker["items"]) + 1))  # the picker's order
    assert [i["numista_id"] for i in picker["items"]] == ["N#D1", "N#D2", "N#D3"]
    with_commons = next(i for i in picker["items"] if i.get("credits"))
    assert with_commons["images"] == [p.image for p in DEMO_FILES] and with_commons["links"]
    assert all("status" in i for i in picker["items"])
    base, revision = f"/api/chat/{chat.id}", picker["revision"]

    details = phone.post(f"{base}/details", json={"number": 1, "revision": revision}).get_json()
    check_details(details, "null")
    export("details_figures_null", details, names)
    figures = phone.post(f"{base}/figures", json={"number": 1, "revision": revision}).get_json()
    has(figures, figures=str)
    assert figures["figures"]
    export("figures", figures, names)
    check_details(phone.post(f"{base}/details", json={"number": 1, "revision": revision}).get_json(), "populated")
    chat.catalog.figures = lambda item_id: None  # the catalog knows none for the next one
    phone.post(f"{base}/details", json={"number": 2, "revision": revision})
    phone.post(f"{base}/figures", json={"number": 2, "revision": revision})
    empty = phone.post(f"{base}/details", json={"number": 2, "revision": revision}).get_json()
    check_details(empty, "empty")
    export("details_figures_empty", empty, names)

    # Without the graph's dependencies (never in production: create_chat_service sets them) the answer has no
    # revision; both clients then ignore it, as they ignore an older list's answer.
    assert phone.post(f"{base}/pictures", json={"revision": revision}).get_json() == {"items": {}}
    chat.service.deps = chat.graph_deps
    pictures = phone.post(f"{base}/pictures", json={"revision": revision}).get_json()
    has(pictures, items=dict, revision=int)
    assert pictures["revision"] == revision
    assert pictures["items"] and all(isinstance(k, str) and k.isdigit() for k in pictures["items"])  # "2", not 2
    for found in pictures["items"].values():
        has(found, images=list, links=list, credits=list)
    export("pictures", pictures, names)

    mine = phone.post(f"{base}/mine", json={"number": 2, "revision": revision})
    assert mine.status_code == 200
    check_turn(mine.get_json())
    assert mine.get_json()["mine"] == [2] and mine.get_json()["found_count"] == 1
    export("turn_mine", mine.get_json(), names)

    reopened = phone.get(f"/api/chat/{chat.id}").get_json()
    check_view(reopened)
    assert reopened["mine"] == [2] and reopened["found_count"] == 1
    export("chat_view_results", reopened, names)

    found = phone.get("/api/found").get_json()
    has(found, entries=list)
    [entry] = found["entries"]
    has(entry, chat_id=str, kind=str, exact=bool, items=list, created_at=str, title=OPT_STR, chat_deleted=bool)
    assert "user_id" not in entry
    for item in entry["items"]:
        has(item, numista_id=str, url=OPT_STR, item_id=str, status=str, title=OPT_STR, years=OPT_STR,
            description=OPT_STR, pictures=list, open_sources=list)
        for picture in item["pictures"]:
            has(picture, image=str, page=str, author=str, licence=str, source_name=str)
    export("found", found, names)
    removed = phone.post("/api/found/remove", json={"chat_id": chat.id, "numista_id": "N#D2", "item_id": ""})
    assert removed.get_json() == {"ok": True}
    assert phone.get("/api/found").get_json() == {"entries": [], "page": 1, "pages": 1, "per_page": 20, "total": 0}



def test_the_expired_list_shows_our_own_data_and_details_without_figures(chat, phone, export):
    _, _, reply = listed_chat(chat, phone)
    revision = reply["messages"][-1]["picker"]["revision"]
    chat.clock.now += 7200  # the short-term memory has expired
    view = phone.get(f"/api/chat/{chat.id}").get_json()
    check_view(view)
    asked = phone.post(f"/api/chat/{chat.id}/details", json={"number": 1, "revision": revision}).get_json()
    check_details(asked, "null")  # one catalog request again: the full record, its figures not asked yet
    chat.service._catalog = None  # no catalog to ask (switched off or unreachable): our own data only
    details = phone.post(f"/api/chat/{chat.id}/details", json={"number": 2, "revision": revision}).get_json()
    check_details(details, "missing")
    assert details["expired"] is True
    export("details_expired", details, {chat.id: "chat-1"})


def test_a_stale_list_is_409_and_another_customers_chat_is_404(chat, app, phone):
    _, _, reply = listed_chat(chat, phone)
    revision = reply["messages"][-1]["picker"]["revision"]
    error(phone.post(f"/api/chat/{chat.id}/mine", json={"number": 1, "revision": revision - 1}), 409)
    other = chat.service.new_chat("user-2")
    for method, path, body in [("post", "messages", {"text": "hello"}), ("post", "mine", {"number": 1}),
                               ("post", "details", {"number": 1}), ("get", "progress", None), ("get", "", None)]:
        url = f"/api/chat/{other}/{path}".rstrip("/")
        response = getattr(phone, method)(url, **({"json": body} if body is not None else {}))
        assert response.status_code == 404, (path, response.status_code)  # the same as a chat that does not exist
    assert chat.service.owns("user-2", other)


def test_progress_and_usage(chat, phone, export):
    progress = phone.get(f"/api/chat/{chat.id}/progress").get_json()
    has(progress, running=bool, steps=list, seconds=int)
    export("progress_idle", progress, {})
    usage = phone.get(f"/api/chat/{chat.id}/usage")
    assert usage.status_code == 200 and isinstance(usage.get_json(), dict)


# --- One more search: the reply's button (no revision) and the list's button (its revision) ----------------------------------------------------
def test_one_more_search_from_the_reply_and_from_the_list(chat, phone, export):
    chat.brain.identifications = [OUR_50.model_copy(update={"year_from": 1990, "year_to": 1990})]
    base = f"/api/chat/{chat.id}"
    phone.post(f"{base}/kind", json={"kind": "banknote"})
    chat.brain.queue(intent="describe", criteria_update=LIST)
    offer = phone.post(f"{base}/messages", json={"text": "Demo Republic dollars"}).get_json()
    check_turn(offer)
    assert offer["more_search"] is True
    without_picker = not any("picker" in m for m in offer["messages"])
    export("turn_more_offered", offer, {chat.id: "chat-1"})
    more = phone.post(f"{base}/more", json={})  # the app sends no revision for the reply's own button
    assert more.status_code == 200
    check_turn(more.get_json())
    [picker] = [m["picker"] for m in more.get_json()["messages"] if "picker" in m]
    assert picker["items"][0]["numista_id"] == "N#D3"
    export("turn_more", more.get_json(), {chat.id: "chat-1"})
    under_list = phone.post(f"{base}/more", json={"revision": picker["revision"]})  # the picker's button
    if picker["more_search"]:
        assert under_list.status_code == 200
    else:
        error(under_list, 409)  # nothing left: refused with the reason
    assert without_picker or offer["messages"][-1]["picker"]["more_search"]


# --- AI suggestions: Check in catalog --------------------------------------------------------------------------------
def test_checking_an_ai_suggestion(app, chat, phone, export):
    from tests.test_ai_candidates import ELEPHANTS, elephant_note, rupees
    from tests.test_scenarios import FIXTURE, FixtureCatalog

    catalog = FixtureCatalog(FIXTURE)
    chat.graph_deps.catalog = catalog
    chat.service._catalog = catalog
    base = f"/api/chat/{chat.id}"
    phone.post(f"{base}/kind", json={"kind": "banknote"})
    chat.brain.identifications = [elephant_note("Kenya", 1000, "Shillings"), rupees(10)]
    chat.brain.queue(intent="describe", search_mode="thematic_search", criteria_update=ELEPHANTS)
    reply = phone.post(f"{base}/messages", json={"text": "banknotes with elephants"}).get_json()
    check_turn(reply)
    [picker] = [m["picker"] for m in reply["messages"] if "picker" in m]
    assert picker["mine_label"] == "Save to Found"  # a thematic list saves, it does not pick one
    assert [i["ai"] for i in picker["items"]] == [True, True] and all(i["checkable"] for i in picker["items"])
    export("turn_ai_list", reply, {chat.id: "chat-1"})
    details = phone.post(f"{base}/details", json={"number": 1, "revision": picker["revision"]}).get_json()
    check_details(details, "missing")
    assert details["ai"] is True
    checked = phone.post(f"{base}/verify", json={"number": 2, "revision": picker["revision"]})
    assert checked.status_code == 200
    check_turn(checked.get_json())
    export("turn_verify", checked.get_json(), {chat.id: "chat-1"})
    revision = chat.state()["published_revision"]
    error(phone.post(f"{base}/verify", json={"number": 2, "revision": revision}), 409)  # checked once
    error(phone.post(f"{base}/figures", json={"number": 1, "revision": revision}), 409)  # no record yet


# --- Photos: multipart upload, saved photos by URL ---------------------------------------------------------------------
def test_photos_are_sent_as_multipart_and_saved_photos_are_loaded_by_their_url(chat, app, phone, export):
    chat.service.image_analyzer = FakeAnalyzer(red=FRONT, blue=BACK)
    saved = phone.post("/api/settings/photos", json={"store": True}).get_json()
    assert saved == {"store_photos": True}
    base = f"/api/chat/{chat.id}"
    phone.post(f"{base}/kind", json={"kind": "banknote"})
    phone.post(f"{base}/period", json={"period": "unknown"})
    method = phone.post(f"{base}/method", json={"method": "photo"}).get_json()
    check_turn(method)
    assert method["phase"] == "await_photos"
    files = [(io.BytesIO(photo("red")), "photo1.jpg", "image/jpeg"), (io.BytesIO(photo("blue")), "photo2.jpg",
                                                                        "image/jpeg")]
    answer = phone.post(f"{base}/photo", data={"photos": files}, content_type="multipart/form-data")
    assert answer.status_code == 200
    reply = answer.get_json()
    check_turn(reply)
    assert isinstance(reply["user_text"], str) and len(reply["user_photos"]) == 2
    photo_ids = [p.rsplit("/", 1)[1] for p in reply["user_photos"]]
    names = {chat.id: "chat-1"} | {p: f"photo-{n}" for n, p in enumerate(photo_ids, 1)}
    export("turn_photos", reply, names)
    picture = phone.get(reply["user_photos"][0])  # Api.image: our own path, with the token
    assert picture.status_code == 200 and picture.mimetype == "image/jpeg"
    mine = phone.get("/api/photos").get_json()
    has(mine, photos=list)
    for row in mine["photos"]:
        has(row, id=str, chat_id=str, created_at=OPT_STR, url=str, chat_title=OPT_STR)
        assert row["url"] in reply["user_photos"]
    export("photos", mine, names)
    view = phone.get(f"/api/chat/{chat.id}").get_json()
    assert any(m.get("photos") == reply["user_photos"] for m in view["messages"])
    other = chat.service.new_chat("user-2")
    assert phone.get(f"/api/chat/{other}/photos/{photo_ids[0]}").status_code == 404
    left = phone.post(f"/api/photos/{photo_ids[0]}/remove", json={}).get_json()
    assert left == {"left": 1}
    error(phone.post(f"/api/photos/{photo_ids[0]}/remove", json={}), 409)


# --- Settings ---------------------------------------------------------------------------------------------------------
def test_settings(chat, phone, export):
    settings = phone.get("/api/settings").get_json()
    has(settings, models=dict, store_photos=bool, photos=bool, has_photos=bool, timezone=str)
    has(settings["models"], choices=list, chosen=OPT_STR, default=OPT_STR)
    for choice in settings["models"]["choices"]:
        has(choice, id=str, label=str)
    export("settings", settings, {})
    assert phone.post("/api/settings/timezone", json={"timezone": "Asia/Tokyo"}).get_json() == {"timezone": "Asia/Tokyo"}
    error(phone.post("/api/settings/timezone", json={"timezone": "Mars/Base"}), 400)
    assert phone.post("/api/settings/photos", json={"store": False}).get_json() == {"store_photos": False}
    error(phone.post("/api/settings/photos", json={"store": "yes"}), 409)
    error(phone.post("/api/settings/model", json={"model": "not-a-model"}), 400)
    if settings["models"]["choices"]:
        chosen = phone.post("/api/settings/model", json={"model": settings["models"]["choices"][0]["id"]})
        has(chosen.get_json(), choices=list, chosen=str, default=OPT_STR)


def test_delete_and_account_actions_need_their_confirmation(chat, phone):
    error(phone.post("/api/account/clear", json={}), 400)
    error(phone.post("/api/account/remove", json={"confirm": "clear"}), 400)
    deleted = phone.post(f"/api/chat/{chat.id}/delete", json={"keep_found": False})
    assert deleted.status_code == 200 and "redirect" in deleted.get_json()
    assert phone.post("/api/account/clear", json={"confirm": "clear"}).status_code == 200
    assert phone.post("/api/account/remove", json={"confirm": "remove"}).status_code == 200


# --- The exported fixtures meet the same contract ----------------------------------------------------------------
CHECKS = {"pictures": lambda d: has(d, items=dict, revision=int), "found": lambda d: has(d, entries=list),
          "photos": lambda d: has(d, photos=list), "settings": lambda d: has(d, models=dict, timezone=str),
          "chats": lambda d: has(d, chats=list), "chats_new": lambda d: has(d, id=str),
          "figures": lambda d: has(d, figures=str), "progress_idle": lambda d: has(d, running=bool, steps=list),
          "app_token": lambda d: has(d, token=str, user=dict), "app_google": lambda d: has(d, token=str, user=dict),
          "app_google_nonce": lambda d: has(d, nonce=str), "app_me": lambda d: has(d, user=dict)}


def fixture_check(stem: str):
    if stem.startswith("turn_"):
        return check_turn
    if stem.startswith("chat_"):
        return check_view
    if stem.startswith("details_"):
        return lambda d: has(d, more=list, about=str, expired=bool)
    return CHECKS.get(stem)


def test_the_exported_fixtures_are_synthetic_and_meet_the_contract():
    files = sorted(FIXTURES.glob("*.json"))
    if not [f for f in files if f.name != "android_calls.json"]:
        pytest.skip("no exported fixtures yet (pytest --export-api-fixtures)")
    for file in files:
        text = file.read_text(encoding="utf-8")
        assert not re.search(r"[0-9a-f]{32}", text), f"{file.name}: a random id was not replaced"
        assert all(n.startswith(("N#D", "N#fx-")) for n in re.findall(r"N#[\w-]+", text)), \
            f"{file.name}: only the synthetic catalogs (Demo Republic, the scenario fixture)"
        assert not re.search(r"eyJ[A-Za-z0-9_-]{10,}", text), f"{file.name}: looks like a token"
        if file.name != "android_calls.json":
            check = fixture_check(file.stem)
            assert check is not None, f"{file.name}: no contract check for this fixture"
            check(json.loads(text))


def test_android_apps_before_0_3_keep_the_label_they_read_saving_from():
    """0.2.x apps treat any label but "This is mine" as "Save to Found": they get that label; others get the new one."""
    from app import chat as chat_routes

    reply = {"messages": [{"picker": {"mine_label": "Confirm match", "saving": False}},
                          {"picker": {"mine_label": "Save to Found", "saving": True}}]}
    with _request("BanknoteAI-Android/0.2.0 (+https://x)"):
        old = chat_routes._for_client(json.loads(json.dumps(reply)))
    with _request("BanknoteAI-Android/0.3.0 (+https://x)"):
        new = chat_routes._for_client(json.loads(json.dumps(reply)))
    assert [m["picker"]["mine_label"] for m in old["messages"]] == ["This is mine", "Save to Found"]
    assert [m["picker"]["mine_label"] for m in new["messages"]] == ["Confirm match", "Save to Found"]


def _request(agent):
    from flask import Flask

    return Flask(__name__).test_request_context(headers={"User-Agent": agent})
