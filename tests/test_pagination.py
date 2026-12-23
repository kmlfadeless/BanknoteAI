"""Paginated lists: the chat list (10 at a time, by cursor), Found and My photos (20 a page). Offline, made-up chats,
results and photos; nothing here may reach a catalog, a model or a web search."""

import io
from datetime import UTC, datetime, timedelta

from PIL import Image

from app.agent.chat_store import InMemoryChatStore
from app.agent.schemas import ResultRef
from app.agent.service import ChatStateError, paging, parse_cursor
from app.services.photos import StoredPhoto, thumbnail
from tests.test_api_contract import app, browser, phone  # noqa: F401  (fixtures)

SAME_TIME = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)


def jpeg(width=1280, height=800) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), (120, 90, 40)).save(out, "JPEG")
    return out.getvalue()


def make_chats(store, user_id, count, same_time=False):
    ids = []
    for n in range(count):
        chat_id = f"{user_id}-chat-{n:02d}"
        store.create(chat_id, user_id)
        store.chats[chat_id]["updated_at"] = SAME_TIME if same_time else SAME_TIME + timedelta(minutes=n)
        ids.append(chat_id)
    return ids


def all_pages(fetch, limit=10):
    """Follows the cursor to the end: every page's ids, in order."""
    pages, before = [], None
    while True:
        page = fetch(limit, before)
        pages.append([c["id"] for c in page["chats"]])
        before = page["next"]
        if before is None:
            return pages


# --- Store and service: the chat list -------------------------------------------------------------------------------
def test_chats_with_the_same_time_are_paged_in_a_stable_order_without_repeats():
    store = InMemoryChatStore()
    ids = make_chats(store, "u1", 25, same_time=True)
    make_chats(store, "u2", 3)
    first = store.chats_of("u1", 10)
    rest = store.chats_of("u1", 100, (first[-1]["updated_at"], first[-1]["id"]))
    seen = [c["id"] for c in first + rest]
    assert seen == sorted(ids, reverse=True) and len(set(seen)) == 25  # ties by id: never a repeat or a gap
    assert store.chats_of("u1", 10) == first  # the same request gives the same page


def test_the_chat_list_comes_ten_at_a_time_until_the_end_and_only_the_owners(chat):
    store = chat.chats
    ids = make_chats(store, "user-1", 25)
    make_chats(store, "user-2", 4)
    store.chats.pop(chat.id)  # the fixture's own chat: not part of this list
    pages = all_pages(lambda limit, before: chat.service.chats_page("user-1", limit, before))
    assert [len(p) for p in pages] == [10, 10, 5]
    assert sum(pages, []) == list(reversed(ids))  # last active first
    assert not any(i.startswith("user-2") for i in sum(pages, []))


def test_a_chat_that_moves_to_the_top_meanwhile_is_neither_repeated_nor_skipped(chat):
    store = chat.chats
    store.chats.pop(chat.id)
    ids = make_chats(store, "user-1", 15)
    first = chat.service.chats_page("user-1", 10)
    store.chats[ids[0]]["updated_at"] = SAME_TIME + timedelta(days=1)  # the oldest chat gets a new message
    second = chat.service.chats_page("user-1", 10, first["next"])
    shown = [c["id"] for c in first["chats"] + second["chats"]]
    assert len(shown) == len(set(shown)) == 14 and second["next"] is None  # it is at the top now: on a reload


def test_an_empty_list_and_a_broken_cursor():
    store = InMemoryChatStore()
    assert store.chats_of("nobody", 10) == []
    assert parse_cursor(None) is None and parse_cursor("") is None
    for bad in ("not-a-cursor", "2026-12-21T12:00:00|", "2026-12-21T12:00:00|c1"):  # the last: no timezone
        try:
            parse_cursor(bad)
            raise AssertionError(bad)
        except ChatStateError:
            pass


# --- Pages of Found and My photos ------------------------------------------------------------------------------------
def test_page_boundaries():
    assert paging(0, 1, 20) == (1, 1, 0, 20)  # empty: one empty page
    assert paging(20, 2, 20) == (1, 1, 0, 20)  # exactly one page: beyond it is the last
    assert paging(41, 3, 20) == (3, 3, 40, 20)
    assert paging(41, 9, 20) == (3, 3, 40, 20) and paging(41, 0, 20)[0] == 1
    assert paging(41, None, 20) == (1, 1, 0, None)  # no page asked: all (app versions without paging)


def found_items(chat, user_id, chat_id, count):
    chat.chats.create(chat_id, user_id)
    refs = [ResultRef(id=f"{chat_id}-i{n}", number=n, kind="banknote", numista_id=f"N#{chat_id}-{n}")
            for n in range(1, count + 1)]
    chat.service._store.add(chat_id, user_id, "banknote", refs)


def test_found_is_paged_by_items_and_an_emptied_last_page_shows_the_one_before(chat):
    found_items(chat, "user-1", "c-a", 30)
    found_items(chat, "user-1", "c-b", 15)
    found_items(chat, "user-2", "c-x", 50)
    first = chat.service.found_page("user-1", 1)
    assert (first["page"], first["pages"], first["total"]) == (1, 3, 45)
    assert sum(len(e.items) for e in first["entries"]) == 20
    pages = [chat.service.found_page("user-1", n)["entries"] for n in (1, 2, 3)]
    items = [i.item_id for entries in pages for e in entries for i in e.items]
    assert len(items) == len(set(items)) == 45  # no item on two pages, none missing
    split = [e for e in pages[1] if e.chat_id == "c-a"]
    assert split and split[0].total_items == 30  # a chat across two pages still counts all of its items
    last = chat.service.found_page("user-1", 3)
    for entry in last["entries"]:
        for item in entry.items:
            chat.service._store.remove_from_found("user-1", entry.chat_id, item_id=item.item_id)
    after = chat.service.found_page("user-1", 3)
    assert (after["page"], after["pages"], after["total"]) == (2, 2, 40)
    assert chat.service.found_page("nobody", 1) == {"entries": [], "page": 1, "pages": 1, "per_page": 20,
                                                    "total": 0}


def save_photos(chat, user_id, chat_id, count):
    chat.chats.create(chat_id, user_id)
    for n in range(count):
        chat.service.photos.save(StoredPhoto(f"ph_{chat_id}_{n:02d}", chat_id, user_id, jpeg(64, 40),
                                             created_at=SAME_TIME))  # the same time: ordered by id


def test_my_photos_are_paged_in_a_stable_order_with_small_versions(chat):
    save_photos(chat, "user-1", "c-p", 45)
    save_photos(chat, "user-2", "c-q", 5)
    pages = [chat.service.photos_page("user-1", n) for n in (1, 2, 3)]
    assert [len(p["photos"]) for p in pages] == [20, 20, 5] and pages[0]["total"] == 45
    ids = [p["id"] for page in pages for p in page["photos"]]
    assert ids == sorted(ids) and all(i.startswith("ph_c-p") for i in ids)
    assert pages[0]["photos"][0]["thumb_url"] == pages[0]["photos"][0]["url"] + "?size=thumb"


def test_a_thumbnail_is_small_and_made_from_the_saved_photo():
    with Image.open(io.BytesIO(thumbnail(jpeg(1280, 800)))) as small:
        assert max(small.size) == 320 and small.format == "JPEG"


# --- Through the web app (website and Android) ---------------------------------------------------------------------
def test_the_app_follows_the_cursor_and_older_apps_still_get_every_chat(chat, phone):
    ids = make_chats(chat.chats, "user-1", 23)
    make_chats(chat.chats, "user-2", 3)
    pages, before = [], None
    while True:
        response = phone.get("/api/chats", query_string={"limit": 10, **({"before": before} if before else {})})
        assert response.status_code == 200
        data = response.get_json()
        pages.append([c["id"] for c in data["chats"]])
        before = data["next"]
        if before is None:
            break
    shown = sum(pages, [])
    assert len(shown) == len(set(shown)) == 24 and set(ids) <= set(shown)  # 23 made + the fixture's chat
    everything = phone.get("/api/chats").get_json()
    assert everything["next"] is None and [c["id"] for c in everything["chats"]] == shown
    assert phone.get("/api/chats?limit=10&before=garbage").status_code == 400


def test_the_app_gets_found_and_photos_by_page_and_never_another_customers(chat, phone):
    found_items(chat, "user-1", "c-a", 25)
    found_items(chat, "user-2", "c-x", 30)
    save_photos(chat, "user-1", "c-p", 21)
    save_photos(chat, "user-2", "c-q", 3)
    second = phone.get("/api/found?page=2").get_json()
    assert (second["page"], second["pages"], second["per_page"], second["total"]) == (2, 2, 20, 25)
    assert sum(len(e["items"]) for e in second["entries"]) == 5 and second["entries"][0]["total_items"] == 25
    assert sum(len(e["items"]) for e in phone.get("/api/found").get_json()["entries"]) == 25  # older apps
    photos = phone.get("/api/photos?page=2").get_json()
    assert (photos["page"], photos["pages"], photos["total"], len(photos["photos"])) == (2, 2, 21, 1)
    thumb = phone.get(photos["photos"][0]["thumb_url"])
    assert thumb.status_code == 200 and thumb.mimetype == "image/jpeg"
    assert phone.get("/api/chat/c-q/photos/ph_c-q_00?size=thumb").status_code == 404  # another customer's


def test_the_website_pages_and_the_chat_lists_next_entries(chat, browser):
    make_chats(chat.chats, "user-1", 14)
    found_items(chat, "user-1", "c-a", 41)
    save_photos(chat, "user-1", "c-p", 25)
    page = browser.get(f"/chat/{chat.id}").get_data(as_text=True)
    assert page.count('class="chat-delete"') == 10 and 'id="chats-more"' in page
    cursor = chat.service.chats_page("user-1", 10)["next"]
    more = browser.get("/chat/list", query_string={"before": cursor, "current": chat.id}).get_json()
    # 14 made + the fixture's chat + the chats of the Found items and of the photos: 17, so 7 after the first 10
    assert more["html"].count("data-id=") == 7 and more["next"] is None
    found = browser.get("/found?page=3").get_data(as_text=True)
    assert "Page 3 of 3" in found and 'aria-current="page">3<' in found and 'rel="prev"' in found
    assert "Page 3 of 3" in browser.get("/found?page=99").get_data(as_text=True)  # beyond the last: the last
    photos = browser.get("/photos?page=2").get_data(as_text=True)
    assert "Page 2 of 2" in photos and photos.count("?size=thumb") == 5


def test_an_entry_of_found_knows_its_items_on_the_other_pages(app):
    """found.js removes a whole entry only for its last item: it needs the total, not what this page shows."""
    from pathlib import Path

    from flask import render_template

    from app.agent.schemas import FoundEntry, FoundItem

    entry = FoundEntry(chat_id="c", user_id="u", kind="banknote", exact=False,
                       items=[FoundItem(numista_id="N#7", item_id="numista-7", title="last of five")])
    entry.title, entry.total_items = "My search", 5
    with app.test_request_context("/found"):
        page = render_template("found.html", entries=[entry], page=2, pages=2, total=21)
    script = Path(app.static_folder, "found.js").read_text(encoding="utf-8")
    assert 'data-total="5"' in page and "Number(entry.dataset.total) > 1" in script
