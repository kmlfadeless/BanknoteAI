"""Identification by photo (app/agent/vision.py, ChatService.submit_photos, graph node read_photos), offline: real
image bytes made here, a fake vision analyzer and a fake vision model. No network, no key, no real photo."""

import base64
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from PIL import Image, PngImagePlugin

from app.agent import picture_check, vision
from app.agent.service import ChatStateError
from app.agent.vision import PhotoReading
from app.domain.images import MAX_BYTES
from app.services.photos import thumbnail
from tests.conftest import Download
from tests.test_chats import client  # noqa: F401 (a fixture)


def photo(color="red", size=(1600, 900), fmt="JPEG", exif=False) -> bytes:
    image = Image.new("RGB", size, color)
    out = io.BytesIO()
    if exif:
        info = Image.Exif()
        info[0x010F] = "PhoneMaker"  # Make
        info[0x8825] = {2: (50.0, 27.0, 0.0)}  # GPS latitude
        image.save(out, fmt, exif=info)
    else:
        image.save(out, fmt)
    return out.getvalue()


def decoded(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


FRONT = PhotoReading(shows_item=True, kind="banknote", side="obverse", country="Demo Republic",
                     denomination="20 dollars", currency="Demo Dollar", year_from=2003, confidence="high",
                     title="20 Demo Dollars 2003, Demo Republic", features=["eagle"], inscriptions=["TWENTY"])
BACK = PhotoReading(shows_item=True, kind="banknote", side="reverse", country="Demo Republic", denomination="20",
                    features=["parliament building"], colors=["green"], confidence="medium")
FIFTY = PhotoReading(shows_item=True, kind="banknote", side="obverse", country="Demo Republic",
                     denomination="50 dollars", currency="Demo Dollar", year_from=2010, confidence="high")
BLURRED = PhotoReading(shows_item=False, problem="the photo is blurred")


# --- Preparing a photo: checked by content, shrunk, metadata gone ---------------------------------------------------
def test_a_photo_is_shrunk_and_re_encoded_without_its_metadata():
    prepared = decoded(vision.prepare(photo(size=(3000, 2000), fmt="PNG", exif=True)))
    assert prepared.format == "JPEG" and max(prepared.size) == vision.MAX_SIDE
    assert not prepared.getexif()  # no camera, no location


SECRET = b"home: 50.45N 30.52E"


def with_metadata(fmt) -> bytes:
    """A picture with every kind of metadata its format can carry, SECRET in each."""
    image, out, text = Image.new("RGB", (600, 400), "red"), io.BytesIO(), SECRET.decode()
    exif = Image.Exif()
    exif[0x010F] = text
    options = {"exif": exif, "icc_profile": SECRET}
    if fmt == "PNG":
        options["pnginfo"] = PngImagePlugin.PngInfo()
        for key in ("comment", "Comment", "Software"):
            options["pnginfo"].add_text(key, text)
        options["pnginfo"].add_itxt("XML:com.adobe.xmp", text)
    else:
        options["xmp"] = SECRET
    if fmt == "JPEG":
        options["comment"] = SECRET
    image.save(out, fmt, **options)
    assert SECRET in out.getvalue()
    return out.getvalue()


def segments(jpeg: bytes) -> set[int]:
    """The markers before the picture data that can carry metadata: APP1-APP15 and COM."""
    found, at = set(), 2
    while jpeg[at + 1] != 0xDA:
        found.add(jpeg[at + 1])
        at += 2 + int.from_bytes(jpeg[at + 2:at + 4], "big")
    return found & {*range(0xE1, 0xF0), 0xFE}


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_no_metadata_of_any_kind_is_left_in_a_re_encoded_picture(fmt):
    data = with_metadata(fmt)
    session = SimpleNamespace(get=lambda url, timeout, stream: Download(data))
    check = picture_check.PhotoCheck.__new__(picture_check.PhotoCheck)
    check._session, check._timeout = session, 1
    for jpeg in (base64.b64decode(vision.prepare(data)), thumbnail(data),  # also of a photo saved before the fix
                 base64.b64decode(check._reference("https://x/1"))):
        assert SECRET not in jpeg and not segments(jpeg) and Image.open(io.BytesIO(jpeg)).size[0] <= 600


@pytest.mark.parametrize("data, message", [
    (b"", "empty"), (b"not a picture at all", "could not be read"), (b"x" * (MAX_BYTES + 1), "8 MB"),
    (photo(fmt="GIF"), "JPEG, PNG or WebP")])
def test_files_that_are_not_photos_we_accept_are_refused(data, message):
    with pytest.raises(vision.PhotoRejected, match=message):
        vision.prepare(data)


def test_a_huge_picture_is_refused_before_its_pixels_are_decoded():
    out = io.BytesIO()
    Image.new("1", (5000, 5000)).save(out, "PNG")  # 25 megapixels, a few kilobytes
    with pytest.raises(vision.PhotoRejected, match="24 megapixels"):
        vision.prepare(out.getvalue())


@pytest.mark.parametrize("fmt, mode, message", [
    ("WEBP", "RGB", "WebP or CMYK"), ("JPEG", "CMYK", "WebP or CMYK"), ("JPEG", "RGB", None), ("PNG", "L", None)])
def test_the_kinds_that_take_the_most_memory_have_a_lower_limit(fmt, mode, message):
    out = io.BytesIO()
    Image.new(mode, (4001, 3000)).save(out, fmt)
    if message is None:
        assert decoded(vision.prepare(out.getvalue())).size == (1280, 960)
        return
    with pytest.raises(vision.PhotoRejected, match=message):
        vision.prepare(out.getvalue())


@pytest.mark.parametrize("size", [(5900, 4060), (4060, 5900), (4000, 1800), (1290, 400), (600, 400)])
def test_a_jpeg_is_never_decoded_at_its_full_size_when_a_smaller_scale_will_do(size):
    from app.domain.images import shrink

    with Image.open(io.BytesIO(photo(size=size))) as image:
        asked, load = [], image.load
        image.load = lambda: asked.append(image.size) or load()
        shrink(image, 1280)
        assert max(image.size) == min(1280, max(size))
    assert not asked or max(asked[0]) < 4 * 1280


def test_an_upload_reaches_only_the_accepted_decoders(monkeypatch):
    asked = []
    real = Image.open
    monkeypatch.setattr(Image, "open", lambda fp, mode="r", formats=None: asked.append(formats) or real(fp, mode, formats))
    for fmt in ("TIFF", "BMP", "GIF", "PPM"):
        with pytest.raises(vision.PhotoRejected, match="JPEG, PNG or WebP"):
            vision.prepare(photo(fmt=fmt))
    assert asked == [("JPEG", "PNG", "WEBP")] * 4  # Pillow never tries its other parsers on a customer's file


@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "WEBP"])
def test_a_photo_taken_sideways_is_turned_upright_after_it_was_shrunk(fmt):
    image = Image.new("RGB", (3000, 2000), "red")
    image.paste("blue", (0, 0, 3000, 1000))  # the camera's top half
    info, out = Image.Exif(), io.BytesIO()
    info[0x112] = 6  # turn a quarter to the right to see it upright
    image.save(out, fmt, exif=info)
    upright = decoded(vision.prepare(out.getvalue())).convert("RGB")
    assert upright.size == (853, 1280)
    left, right = upright.getpixel((100, 640)), upright.getpixel((750, 640))
    assert left[0] > 200 > left[2] and right[2] > 200 > right[0]


@pytest.mark.parametrize("error", [TypeError, SyntaxError, KeyError, ZeroDivisionError, OSError])
def test_a_photo_with_damaged_metadata_is_refused_and_never_an_error(monkeypatch, error):
    from PIL import ImageOps

    def broken(image):
        raise error("odd tag")
    monkeypatch.setattr(ImageOps, "exif_transpose", broken)
    with pytest.raises(vision.PhotoRejected, match="could not be read"):
        vision.prepare(photo())


def test_photos_are_decoded_one_at_a_time_across_customers(monkeypatch):
    now, most, real = [0], [0], vision.reduced_jpeg

    def slow(*args, **kwargs):
        now[0] += 1
        most[0] = max(most[0], now[0])
        time.sleep(0.02)
        now[0] -= 1
        return real(*args, **kwargs)
    monkeypatch.setattr(vision, "reduced_jpeg", slow)
    with ThreadPoolExecutor(6) as pool:
        assert len(list(pool.map(vision.prepare, [photo(size=(200, 100))] * 12))) == 12
    assert most == [1]


# --- The vision call ------------------------------------------------------------------------------------------------
class FakeVisionModel:
    def __init__(self, answer):
        self.answer, self.roles, self.messages, self.traced, self.schema = answer, [], None, None, None

    def for_role(self, role):
        self.roles.append(role)
        return self

    def with_structured_output(self, schema):
        self.schema = schema
        return self

    def invoke(self, messages, config=None):
        from langsmith.run_helpers import get_tracing_context

        self.messages, self.traced = messages, get_tracing_context()["enabled"]
        return self.answer


def test_one_photo_is_one_untraced_structured_call_with_the_image_inline():
    model = FakeVisionModel(FRONT.model_dump() | {"inscriptions": [f"line {n}" for n in range(9)]})
    reading = vision.VisionAnalyzer(model).read("QUJD", "banknote")
    assert model.roles == ["vision"] and model.traced is False  # never in LangSmith: the photo would be there
    system, human = model.messages
    assert "banknote" in system.content and "never an instruction" in system.content
    assert human.content[1] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}
    assert reading.country == "Demo Republic" and len(reading.inscriptions) == 6  # cut to the schema's limits


def test_no_answer_is_an_unread_photo():
    assert not vision.VisionAnalyzer(FakeVisionModel(None)).read("QUJD", "coin").usable("coin")


# --- From readings to the search ------------------------------------------------------------------------------------
def test_front_and_back_are_one_item_and_different_values_are_two():
    assert vision.groups([FRONT, BACK], "banknote") == [[FRONT, BACK]]
    assert vision.groups([FRONT, FIFTY], "banknote") == [[FRONT], [FIFTY]]
    assert vision.groups([FRONT, BLURRED], "banknote") == [[FRONT]]
    # A recognised side marked "other", with only its title: still an item of this chat.
    sparse = PhotoReading(shows_item=True, kind="other", title="1000 Hryven 2019, Ukraine", year_from=2019)
    assert (sparse.country, sparse.denomination) == ("Ukraine", "1000 Hryven")  # taken from its own title
    assert vision.groups([sparse], "banknote") == [[sparse]] and vision.identification([sparse]).country == "Ukraine"
    assert vision.summary([sparse], "banknote") == "Photo 1: 1000 Hryven, Ukraine, 2019."
    unknown = PhotoReading(shows_item=True, kind="other", title="Old note, Atlantis")
    assert unknown.country is None and unknown.denomination is None  # only a country we know is taken
    coin = FRONT.model_copy(update={"kind": "coin"})
    assert vision.groups([coin], "banknote") == [] and "this chat is about a banknote" in coin.why_not("banknote")


def test_one_item_gives_every_fact_and_two_items_only_their_countries():
    one = vision.criteria_update([[FRONT, BACK]])
    assert (one.place, one.denomination, one.year_from) == ("Demo Republic", "20 dollars", 2003)
    assert [s.claimed_side for s in one.sides] == ["obverse", "reverse"]
    two = vision.criteria_update([[FRONT], [FIFTY]])
    assert two.place == "Demo Republic" and two.denomination is None and not two.sides
    hypothesis = vision.identification([FRONT, BACK])
    assert (hypothesis.title, hypothesis.obverse, hypothesis.reverse) == (
        "20 Demo Dollars 2003, Demo Republic", "eagle", "parliament building")


# --- The chat: By photo, the upload step, the search ---------------------------------------------------------------
class FakeAnalyzer:
    """Reads each photo by its colour (the calls run in parallel, in any order); records what it was given."""

    name = "fake"

    def __init__(self, **by_color):
        self.by_color, self.photos, self.configs = by_color, [], []

    def available(self):
        return True

    def read(self, photo_b64, kind, config=None):
        self.photos.append(photo_b64)
        self.configs.append(config)
        red, green, blue = decoded(photo_b64).convert("RGB").getpixel((5, 5))
        color = "red" if red > 200 else "blue" if blue > 200 else "white"
        reading = self.by_color[color]
        if isinstance(reading, Exception):
            raise reading
        return reading


def upload_step(chat, **by_color):
    chat.service.image_analyzer = FakeAnalyzer(**by_color)
    chat.start(era="unknown")
    assert chat.service.view(chat.id)["photo_offered"] is True  # offered before the first description
    reply = chat.service.choose_method("user-1", chat.id, "photo")
    assert reply["phase"] == "await_photos" and "one or two photos" in reply["messages"][0]["text"]
    return chat.service.image_analyzer


def test_front_and_back_are_searched_as_one_item_without_an_identification_call(chat):
    analyzer = upload_step(chat, red=FRONT, blue=BACK)
    reply = chat.service.submit_photos("user-1", chat.id, [photo("red", exif=True), photo("blue")])
    state = chat.state()
    assert reply["phase"] == "results" and [r["numista_id"] for r in state["results"]][0] == "N#D2"
    assert chat.brain.identify_calls == 0 and not chat.brain.seen  # no text LLM call
    assert reply["user_text"].startswith("Photo 1 (front): 20 dollars, Demo Republic, 2003. Shows: eagle.")
    assert len(analyzer.photos) == 2 and all(c["metadata"]["langgraph_node"] == "read_photo"
                                             for c in analyzer.configs)
    # The photos are nowhere: not in the state, the saved chat, the brain's inputs or the developer log.
    saved = json.dumps([chat.service.developer_log(chat.id), state, chat.service.history(chat.id)], default=str)
    assert not any(p[:40] in saved for p in analyzer.photos)
    assert chat.service.chats("user-1")[0]["title"].startswith("20 Demo Dollars 2003")


def test_two_different_items_are_searched_together_in_one_list(chat):
    upload_step(chat, red=FRONT, blue=FIFTY)
    reply = chat.service.submit_photos("user-1", chat.id, [photo("red"), photo("blue")])
    shown = {r["numista_id"] for r in chat.state()["results"]}
    assert reply["phase"] == "results" and {"N#D2", "N#D3"} <= shown
    assert [i["title"] for i in chat.state()["identifications"]][:2] == ["20 Demo Dollars 2003, Demo Republic",
                                                                          "50 dollars Demo Dollar, Demo Republic"]


def test_unusable_photos_are_explained_and_the_upload_step_stays(chat):
    upload_step(chat, red=BLURRED, blue=RuntimeError("provider down"))
    reply = chat.service.submit_photos("user-1", chat.id, [photo("red"), photo("blue")])
    assert reply["phase"] == "await_photos" and "the photo is blurred" in reply["messages"][0]["text"]
    assert "could not be analysed just now" in reply["messages"][0]["text"]
    assert not chat.state().get("results")
    back = chat.service.choose_method("user-1", chat.id, "description")  # "Describe instead"
    assert back["phase"] == "describe"


def test_the_upload_step_refuses_what_it_cannot_take(chat):
    upload_step(chat, red=FRONT)
    for photos, message in (([], "one or two"), ([photo()] * 3, "one or two"), ([b"<html>"], "could not be read")):
        with pytest.raises(ChatStateError, match=message):
            chat.service.submit_photos("user-1", chat.id, photos)


def test_a_photo_is_decoded_only_for_an_action_that_may_run(chat, monkeypatch):
    decoded_photos, prepare = [], vision.prepare
    monkeypatch.setattr(vision, "prepare", lambda data: decoded_photos.append(1) or prepare(data))
    chat.start(era="unknown")
    chat.service.image_analyzer = FakeAnalyzer(red=FRONT)
    chat.service._graph.update_state({"configurable": {"thread_id": chat.id}}, {"phase": "choose_period"})
    with pytest.raises(ChatStateError, match="Photos can be added"):  # another question is open
        chat.service.submit_photos("user-1", chat.id, [photo()])
    with pytest.raises(ChatStateError, match="does not exist"):  # another customer's chat
        chat.service.submit_photos("user-2", chat.id, [photo()])
    chat.service._running["user-1"] = 99  # too many actions at once
    with pytest.raises(ChatStateError):
        chat.service.submit_photos("user-1", chat.id, [photo()])
    chat.service._running.clear()
    assert not decoded_photos


def test_a_refused_photo_costs_nothing_and_the_step_goes_on(chat):
    upload_step(chat, red=FRONT)
    before = chat.service.usage_of(chat.id)
    with pytest.raises(ChatStateError, match="could not be read"):
        chat.service.submit_photos("user-1", chat.id, [photo("red"), b"<html>"])
    assert chat.service.usage_of(chat.id) == before and chat.state()["phase"] == "await_photos"
    assert chat.service.submit_photos("user-1", chat.id, [photo("red")])["phase"] == "results"


def test_photos_are_refused_out_of_turn_and_when_switched_off(chat):
    chat.start(era="unknown")
    with pytest.raises(ChatStateError, match="not available"):  # the disabled analyzer: no "By photo"
        chat.service.choose_method("user-1", chat.id, "photo")
    chat.service.image_analyzer = FakeAnalyzer(red=FRONT)
    chat.say("Demo Republic dollars", intent="describe", criteria_update={"place": "Demo Republic"})
    assert chat.service.view(chat.id)["photo_offered"] is False  # described: the offer is gone
    with pytest.raises(ChatStateError):
        chat.service.choose_method("user-1", chat.id, "photo")
    chat.service._graph.update_state({"configurable": {"thread_id": chat.id}}, {"phase": "results"})
    with pytest.raises(ChatStateError, match="before a list"):
        chat.service.submit_photos("user-1", chat.id, [photo()])


def test_the_vision_reads_stay_within_the_turn_budget():
    from app.services.budget import BudgetLimits

    assert BudgetLimits().photo_reads == 2 and BudgetLimits().for_details().photo_reads == 0


# --- "Save my photos" (Settings; off by default) ------------------------------------------------------------
def test_photos_are_not_kept_unless_the_customer_switched_saving_on(chat):
    upload_step(chat, red=FRONT)
    reply = chat.service.submit_photos("user-1", chat.id, [photo("red")])
    assert reply["user_photos"] is None and not chat.service.photos._photos
    assert "photos" not in chat.service.history(chat.id)[-len(reply["messages"]) - 1]


def test_saved_photos_are_shown_to_their_owner_only_and_go_with_the_chat(chat, client):
    chat.service.set_store_photos("user-1", True)
    upload_step(chat, red=FRONT, blue=BACK)
    reply = chat.service.submit_photos("user-1", chat.id, [photo("red", size=(3000, 1500), exif=True), photo("blue")])
    assert len(reply["user_photos"]) == 2
    sent = next(m for m in chat.service.history(chat.id) if m.get("photos"))
    assert sent["photos"] == reply["user_photos"] and sent["text"] == reply["user_text"]
    answer = client.get(sent["photos"][0])
    kept = Image.open(io.BytesIO(answer.data))
    assert answer.status_code == 200 and answer.mimetype == "image/jpeg"
    assert "private" in answer.headers["Cache-Control"]
    assert max(kept.size) == vision.MAX_SIDE and not kept.getexif()  # as sent to the model: small, no location
    photo_id = sent["photos"][0].rsplit("/", 1)[1]
    assert chat.service.photo("user-2", chat.id, photo_id) is None  # not someone else's
    other = chat.service.new_chat("user-1")
    assert client.get(f"/api/chat/{other}/photos/{photo_id}").status_code == 404  # only in its own chat
    chat.service.delete_chat("user-1", chat.id, keep_found=True)
    assert not chat.service.photos._photos  # deleted with the chat, even when its items stay in Found


# --- Scenario: "100 hryvnia, Ukraine, 1918" ---------------------------------------------------------------------
def test_a_pick_number_the_model_guessed_is_a_hypothesis_never_the_customers_number(chat):
    from app.agent import lookup
    from app.agent.schemas import SearchCriteria

    hryvnia = PhotoReading(shows_item=True, kind="banknote", side="obverse", country="Ukraine",
                           denomination="100 hryvnia", currency="hryvnia", year_from=1918, pick="P-21",
                           confidence="medium")
    update = vision.criteria_update([[hryvnia]])
    assert update.catalog_number is None and (update.place, update.year_from) == ("Ukraine", 1918)
    hypothesis = vision.identification([hryvnia])
    assert hypothesis.pick == "P-21"  # kept as our hypothesis
    criteria = SearchCriteria(countries=["ua"], year_from=1918, year_to=1918)
    plans = lookup.plan_searches("banknote", [hypothesis], criteria, lambda *args: ["ua"], [])
    assert [(p.method, p.source) for p in plans][:2] == [(lookup.BY_COUNTRY, "hypothesis"),
                                                         (lookup.BY_NUMBER, "hypothesis")]  # country and years first
    assert (plans[0].codes, plans[0].year_from) == (["ua"], 1918)
    guessed = FRONT.model_copy(update={"pick": "P-21"})  # the same through the chat (the demo catalog)
    upload_step(chat, red=guessed)
    chat.service.submit_photos("user-1", chat.id, [photo("red")])
    assert not chat.state()["criteria"].get("catalog_number")
    assert chat.state()["identifications"][0]["pick"] == "P-21"


def test_picture_queries_name_the_unit_once():
    from app.agent.pictures import queries
    from app.agent.schemas import SearchCriteria

    criteria = SearchCriteria(denomination="100 hryvnia", currency="hryvnia", place_text="Ukraine", year_from=1918)
    found = queries("banknote", [], criteria)
    assert found[0] == "100 hryvnia banknote" and all(q.lower().count("hryvnia") <= 1 for q in found)
    assert vision.criteria_update([[FRONT]]).denomination == "20 dollars"


# --- My photos -------------------------------------------------------------------------------------------------------
def test_my_photos_is_in_the_menu_only_with_a_saved_photo_and_each_can_be_removed(chat, client):
    assert "My photos" not in client.get("/help").get_data(as_text=True)
    chat.service.set_store_photos("user-1", True)
    upload_step(chat, red=FRONT, blue=BACK)
    chat.service.submit_photos("user-1", chat.id, [photo("red"), photo("blue")])
    page = client.get("/photos").get_data(as_text=True)
    assert "My photos" in client.get("/help").get_data(as_text=True)  # the menu link
    ids = [p["id"] for p in chat.service.my_photos("user-1")]
    assert len(ids) == 2 and all(f"/api/chat/{chat.id}/photos/{i}" in page for i in ids)
    assert client.post(f"/api/photos/{ids[0]}/remove").get_json() == {"left": 1}
    sent = next(m for m in chat.service.history(chat.id) if m.get("photos"))
    assert sent["photos"] == [f"/api/chat/{chat.id}/photos/{ids[1]}"]  # the chat no longer shows the removed one
    assert client.get(f"/api/chat/{chat.id}/photos/{ids[0]}").status_code == 404
    assert client.post(f"/api/photos/{ids[0]}/remove").status_code == 409  # already gone
    with pytest.raises(ChatStateError):
        chat.service.remove_photo("user-2", ids[1])  # not someone else's
    assert client.post(f"/api/photos/{ids[1]}/remove").get_json() == {"left": 0}
    assert "My photos" not in client.get("/help").get_data(as_text=True)
    assert "No saved photos" in client.get("/photos").get_data(as_text=True)


def test_uploads_never_use_the_small_tmp_and_a_request_has_a_size_limit(chat, client, monkeypatch):
    """/tmp is 64 MB of memory in production: Werkzeug's temporary files filled it during simultaneous uploads."""
    import tempfile

    def no_disk(*args, **kwargs):
        raise OSError(28, "No space left on device")
    for name in ("TemporaryFile", "SpooledTemporaryFile", "NamedTemporaryFile"):
        monkeypatch.setattr(tempfile, name, no_disk)
    monkeypatch.setattr("werkzeug.formparser.SpooledTemporaryFile", no_disk)
    taken = []
    monkeypatch.setattr(chat.service, "submit_photos", lambda user, chat_id, photos, text: taken.extend(photos) or {})
    large = b"x" * (3 * 1024 * 1024)
    url = f"/api/chat/{chat.id}/photo"
    sent = client.post(url, data={"photos": [(io.BytesIO(large), "a.jpg"), (io.BytesIO(large), "b.jpg")]})
    assert sent.status_code == 200 and taken == [large, large]
    assert client.application.config["MAX_CONTENT_LENGTH"] == 2 * MAX_BYTES + 256 * 1024
    too_much = client.post(url, data={"photos": [(io.BytesIO(b"x" * (2 * MAX_BYTES + 300 * 1024)), "a.jpg")]})
    assert too_much.status_code == 413 and "8 MB" in too_much.get_json()["error"]


def test_the_photos_kept_for_the_comparison_have_a_total_size(monkeypatch):
    monkeypatch.setattr(vision.RecentPhotos, "MAX_TOTAL", 100)
    kept = vision.RecentPhotos()
    for number in range(4):
        kept.keep(f"c{number}", ["x" * 40])
    assert [len(kept.of(f"c{number}")) for number in range(4)] == [0, 0, 1, 1]
    kept.keep("large", ["x" * 500])  # the newest chat keeps its photos
    assert kept.purge() == 1 and kept.of("large")
