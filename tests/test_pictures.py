"""Pictures from Wikimedia Commons (app/agent/pictures.py): searched in parallel to the Numista request with our own
data, matched to the items locally, saved for Found (never Numista's pictures)."""

import pytest
import requests

from app.agent import pictures as pictures_module
from app.agent.pictures import CommonsPictures, fitting, front_and_back, queries, values_in
from app.agent.schemas import CatalogIds, CurrencyOverview, Identification, ItemDetails, Picture, SearchCriteria
from tests.conftest import Download
from tests.test_chats import client, describe  # noqa: F401 (client: a fixture)
from tests.test_overview import overview_chat


def picture(file, side=""):
    return Picture(file=f"File:{file}", image=f"https://upload.wikimedia.org/thumb/{file}",
                   page=f"https://commons.wikimedia.org/wiki/File:{file}", author="A. Photographer",
                   licence="Public domain", side=side)


def note(title, value, years, country="Ukraine", currency="Karbovanets", pick=None):
    return ItemDetails(id=title, kind="banknote", title=title, country=country, years=years, denomination=value,
                       currency=currency, short_description="", obverse="", reverse="",
                       catalog_ids=CatalogIds(pick=pick))


@pytest.mark.parametrize("name, value", [
    ("1,000,000 Karbovantsiv (1995 obverse)", 1_000_000), ("UkraineP93b-5000Karbovantsiv-1995 f", 5000),
    ("10 000 karbovanets 1995 front", 10_000), ("Zimbabwe $10 billion 2008 Reverse", 1e10),
    ("Zimbabwe $20 000 000 000 2008 Reverse", 2e10), ("Soviet Union-1961-Bill-3-Obverse", 3),
])
def test_face_values_in_file_names(name, value):
    assert value in values_in(name)
    assert 93 not in values_in(name)  # a Pick number is not a value


def pictures_for(item, found):
    return front_and_back(fitting(item, found))


def test_the_files_of_the_item_front_first_then_back():
    found = [picture("1,000,000 Karbovantsiv (1995 reverse).jpg", "reverse"),
             picture("1,000,000 Karbovantsiv (1995 obverse).jpg", "obverse"),
             picture("10 000 karbovanets 1995 front.jpg", "obverse"),
             picture("Printing plate of 1000000 karbovantsiv 1995.jpg"),
             picture("1000000 karbovantsiv 1918.jpg", "obverse")]
    item = note("1 000 000 Karbovantsiv", "1 000 000 Karbovantsiv", "1995")
    assert [p.file for p in pictures_for(item, found)] == ["File:1,000,000 Karbovantsiv (1995 obverse).jpg",
                                                           "File:1,000,000 Karbovantsiv (1995 reverse).jpg"]


def test_files_that_only_share_a_number_or_a_neighbouring_year_do_not_fit():
    item = note("5 Karbovantsiv", "5 Karbovantsiv", "1991")
    assert pictures_for(item, [picture("Ukrainian language 5 r.png")]) == []  # the country, but not about money
    assert pictures_for(item, [picture("Ukraine-1992-Bill-5-Obverse.jpg", "obverse")]) == []  # 1992 is not 1991
    [fits] = pictures_for(item, [picture("Ukraine-1991-Bill-5-Obverse.jpg", "obverse")])  # country + "Bill"
    assert fits.side == "obverse"


def test_a_pick_number_decides_and_another_country_does_not_fit():
    found = [picture("UkraineP93b-5000Karbovantsiv-1995 f.jpg", "obverse"),
             picture("UkraineP94-5000Karbovantsiv-1995 f.jpg", "obverse"),
             picture("Belarus 5000 rubles 1995 obverse.jpg", "obverse")]
    item = note("5000 Karbovantsiv", "5000 Karbovantsiv", "1995", pick="P#94")
    assert [p.file for p in pictures_for(item, found)] == ["File:UkraineP94-5000Karbovantsiv-1995 f.jpg"]
    no_pick = note("5000 Rubles", "5000 Rubles", "1995", country="Russia", currency="Ruble")
    assert pictures_for(no_pick, found[2:]) == []  # the value fits, the country and currency do not


def test_queries_are_short_and_built_from_our_own_data():
    one = Identification(title="1 000 000 Karbovantsiv 1995", country="Ukraine", denomination="1 000 000",
                         currency="Ukrainian karbovanets", year_from=1995, description="")
    # The face value in every query of an identification that has one (grouped digits as one word).
    assert queries("banknote", [one], SearchCriteria()) == ["1000000 karbovanets 1995", "1000000 Ukraine banknote"]
    undated = one.model_copy(update={"year_from": None})
    assert queries("banknote", [undated], SearchCriteria()) == ["1000000 karbovanets", "1000000 Ukraine banknote"]
    hryvnia = Identification(title="1000 Hryvnia 2019", country="Ukraine", denomination="1000 hryvnia",
                             currency="Hryvnia", year_from=2019, description="")
    assert queries("banknote", [hryvnia], SearchCriteria()) == ["1000 Hryvnia 2019", "1000 Ukraine banknote"]
    unvalued = one.model_copy(update={"denomination": None})
    assert queries("banknote", [unvalued], SearchCriteria()) == ["karbovanets 1995", "Ukraine banknote 1995"]
    info = CurrencyOverview(country="Ukraine (1991-1996)", currency="Karbovanets", catalog_words=["Karbovantsiv"],
                            year_from=1991, year_to=1996)
    assert queries("banknote", [], SearchCriteria(), info) == ["Karbovantsiv", "Ukraine banknote"]
    assert queries("coin", [], SearchCriteria(place_text="Poland", denomination="2", currency="zloty")) == [
        "2 zloty coin", "Poland coin"]


class FakeSession:
    def __init__(self, answer):
        self.headers, self.answer, self.calls = {}, answer, 0

    def get(self, url, params, timeout):
        self.calls += 1
        if isinstance(self.answer, Exception):
            raise self.answer
        answer = self.answer

        class Response:
            def raise_for_status(self):
                pass

            def json(self):
                return answer
        return Response()


def test_commons_answers_are_read_cached_and_errors_give_no_pictures(monkeypatch):
    monkeypatch.setattr(pictures_module, "RETRY_AFTER", (0, 0))
    page = {"index": 1, "title": "File:Zimbabwe $10 billion 2008 Obverse.jpg", "imageinfo": [{
        "thumburl": "https://upload.wikimedia.org/x.jpg", "url": "https://upload.wikimedia.org/full.jpg",
        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Z.jpg",
        "extmetadata": {"Artist": {"value": "<a href='/u'>Some &amp; One</a>"},
                        "LicenseShortName": {"value": "Public domain"}}}]}
    session = FakeSession({"query": {"search": [{"title": page["title"]}], "pages": [page]}})
    commons = CommonsPictures("test-agent", session=session)
    [found] = commons.search("Zimbabwe banknote 2008")
    assert (found.image, found.author, found.licence, found.side) == (
        "https://upload.wikimedia.org/x.jpg", "Some & One", "Public domain", "obverse")
    assert session.headers["User-Agent"] == "test-agent"
    assert session.calls == 2  # the file names, then the pictures of those chosen
    commons.search("zimbabwe BANKNOTE 2008")
    assert session.calls == 2  # cached
    failing = CommonsPictures(session=FakeSession(requests.HTTPError("429 Too Many Requests")))
    assert failing.search("anything") == []
    busy = FakeSession({"error": {"code": "cirrussearch-too-busy-error"}})
    commons = CommonsPictures(session=busy)
    assert commons.search("anything") == [] and busy.calls == 3  # tried twice more, then no pictures
    assert commons.search("anything") == [] and busy.calls == 6  # not cached: asked again next time


class AskedSession(FakeSession):
    def __init__(self, names, busy=False, files=()):
        super().__init__(None)
        self.names, self.asked, self.busy, self.files = names, [], busy, list(files)

    def get(self, url, params, timeout):
        self.asked.append(params)
        if params.get("list") == "search":
            self.answer = {"error": {"code": "cirrussearch-too-busy-error"}} if self.busy else \
                {"query": {"search": [{"title": n} for n in self.names]}}
        elif params.get("list") == "allimages":  # file names beginning with the prefix (case matters)
            self.answer = {"query": {"allimages": [{"name": f.replace(" ", "_")} for f in self.files
                                                   if f.startswith(params["aiprefix"])]}}
        else:
            self.answer = {"query": {"pages": [  # in another order than asked
                {"title": n, "imageinfo": [{"thumburl": f"https://u/{n}", "descriptionurl": f"https://c/{n}"}]}
                for n in reversed(params["titles"].split("|"))]}}
        return super().get(url, params, timeout)


def test_a_search_reads_200_names_and_asks_pictures_only_of_those_naming_the_face_value():
    names = [f"File:100 hryvnia {chr(97 + i % 26)}{i // 26}.jpg" for i in range(60)] + \
        ["File:10 Ukrainian hryvnia in 2015 Obverse.jpg", "File:Ukraine 10 hryvnia 2004 reverse.jpg"]
    session = AskedSession(names)
    found = CommonsPictures(session=session).search("10 hryvnia")
    search, details = session.asked
    assert search["srlimit"] == "200" and "imageinfo" not in search.values()
    assert details["titles"] == "File:10 Ukrainian hryvnia in 2015 Obverse.jpg|File:Ukraine 10 hryvnia 2004 reverse.jpg"
    assert [p.file for p in found] == details["titles"].split("|")  # in Commons' order
    none = AskedSession(["File:100 hryvnia.jpg"])
    assert CommonsPictures(session=none).search("10 hryvnia") == [] and len(none.asked) == 1
    plain = AskedSession([f"File:Karbovanets {i}.jpg" for i in range(70)])
    assert len(CommonsPictures(session=plain).search("karbovanets 1995")) == 50  # no face value: the first 50


def test_a_busy_search_falls_back_to_the_files_whose_names_begin_like_the_query(monkeypatch):
    monkeypatch.setattr(pictures_module, "RETRY_AFTER", (0, 0))
    files = ["10 hryvnia 1992 front.jpg", "10 hryvnia 2006 back.jpg", "10-Hryvnia-2004-front.jpg",
             "100 hryvnia 2014.jpg", "10 Hryvnia note.jpg"]
    session = AskedSession([], busy=True, files=files)
    found = CommonsPictures(session=session).search("10 Hryvnia")
    assert [a["aiprefix"] for a in session.asked if a.get("list") == "allimages"] == ["10 hryvnia", "10-Hryvnia"]
    assert [p.file for p in found] == ["File:10 hryvnia 1992 front.jpg", "File:10 hryvnia 2006 back.jpg",
                                       "File:10-Hryvnia-2004-front.jpg"]  # 100 hryvnia names another value
    by_prefix = AskedSession([], files=["10UAH2015avers.jpg", "10UAH2015revers.jpg"])
    assert [p.side for p in CommonsPictures(session=by_prefix).by_prefix("10UAH")] == ["obverse", "reverse"]


def test_file_names_match_a_record_by_any_form_of_its_currency_or_its_code():
    record = ItemDetails(id="numista-202676", kind="banknote", title="10 Hryven", country="Ukraine",
                         years="2006-2015", denomination="10", currency="", short_description="", obverse="",
                         reverse="", record="summary")
    files = [picture("Kyiv Fortress 10 hryvnia silver obverse.jpg", "obverse"),  # a coin: never for a banknote
             picture("10 hryvnia note.jpg", ""),  # no year: after the files that name one of the item's years
             picture("10 hryvnia 2006 back.jpg", "reverse"), picture("10UAH2015avers.jpg", "obverse"),
             picture("10 hryvnia 1992 front.jpg", "obverse"), picture("10 RUB 2010.jpg", "")]
    assert [p.file for p in pictures_module.fitting(record, files)] == [
        "File:10 hryvnia 2006 back.jpg", "File:10UAH2015avers.jpg", "File:10 hryvnia note.jpg"]


DEMO_FILES = [picture("Demo Republic 20 dollars 2003 obverse.jpg", "obverse"),
              picture("Demo Republic 20 dollars 2003 reverse.jpg", "reverse")]


def test_a_search_shows_commons_pictures_first_and_found_keeps_them(chat):
    chat.pictures.files = DEMO_FILES
    describe(chat)
    picker = chat.service.view(chat.id)["messages"][-1]["picker"]
    by_number = {i["number"]: i for i in picker["items"]}
    twenty = next(i for i in picker["items"] if i["numista_id"] == "N#D2")
    assert twenty["images"] == [p.image for p in DEMO_FILES] and twenty["credits"][0]["licence"] == "Public domain"
    others = [i for n, i in by_number.items() if i["numista_id"] != "N#D2"]
    assert all("credits" not in i for i in others)  # no Commons picture: Numista's, while the memory has them
    assert chat.pictures.queries  # searched (in parallel with the catalog, see test_devlog)
    chat.service.mark_mine("user-1", chat.id, twenty["number"])
    [entry] = chat.service.found("user-1")
    assert [p.image for p in entry.items[0].pictures] == [p.image for p in DEMO_FILES]


def test_commons_pictures_stay_after_the_short_term_memory_has_expired(chat):
    chat.pictures.files = DEMO_FILES
    describe(chat)
    chat.clock.now += 7200
    picker = chat.service.view(chat.id)["messages"][-1]["picker"]
    assert [len(i["images"]) for i in picker["items"] if i["numista_id"] == "N#D2"] == [2]
    assert all(i["images"] == [] for i in picker["items"] if i["numista_id"] != "N#D2")


def test_found_shows_the_picture_or_no_image(chat, client):
    chat.pictures.files = DEMO_FILES
    describe(chat)
    page = client.get("/found").get_data(as_text=True)
    assert page.count('class="no-image"') == 2 and DEMO_FILES[0].image in page and "A. Photographer, Public domain" in page


def test_an_overview_searches_pictures_alongside_its_one_catalog_request(chat):
    chat.pictures.files = DEMO_FILES
    overview_chat(chat)
    state = chat.state()
    assert state["last_search"]["requests"] == 1 and state["picture_search"]["queries"] == [
        "Demo Dollars", "Demo Republic banknote"]
    with_pictures = [r["numista_id"] for r in state["results"] if r["pictures"]]
    assert with_pictures == ["N#D2"]


def _jpeg(draw, size=(240, 120), background="white"):
    from io import BytesIO

    from PIL import Image, ImageDraw

    image = Image.new("RGB", size, background)
    draw(ImageDraw.Draw(image), size)
    out = BytesIO()
    image.save(out, "JPEG")
    return out.getvalue()


def test_the_same_note_looks_alike_another_one_does_not():
    from app.agent.picture_check import alike, signature

    def blue_note(d, size):
        w, h = size
        d.rectangle([w * .05, h * .1, w * .95, h * .9], fill=(40, 70, 160))
        d.ellipse([w * .15, h * .25, w * .4, h * .75], fill=(230, 220, 180))
        d.rectangle([w * .6, h * .3, w * .85, h * .45], fill=(250, 250, 250))

    def red_note(d, size):
        w, h = size
        d.rectangle([w * .05, h * .1, w * .95, h * .9], fill=(170, 40, 40))
        d.rectangle([w * .55, h * .2, w * .9, h * .8], fill=(240, 200, 60))

    scan = signature(_jpeg(blue_note))
    photo = signature(_jpeg(blue_note, size=(400, 210), background=(200, 200, 200)))  # other size, background
    assert alike(photo, scan) and not alike(signature(_jpeg(red_note)), scan)


def test_a_picture_that_looks_different_is_not_used(chat):
    chat.pictures.files = DEMO_FILES
    chat.graph_deps.pictures_check = lambda found, numista: ([], "0 of 2 look alike")
    describe(chat)
    state = chat.state()
    assert not any(r["pictures"] for r in state["results"])
    assert state["picture_search"]["checked"] == {"N#D2": "0 of 2 look alike"}


def test_the_check_respects_a_refusal_and_pauses_instead_of_retrying():
    from app.agent.picture_check import PictureCheck

    class Refusing:
        def __init__(self):
            self.headers, self.urls = {}, []

        def get(self, url, timeout, stream):
            self.urls.append(url)
            return Download(status=403, **{"cf-mitigated": "challenge"})

    session, now = Refusing(), [0.0]
    check = PictureCheck(session=session, clock=lambda: now[0])
    found = DEMO_FILES[:1]
    assert check(found, ["https://en.numista.com/a.jpg"]) == (found, "not checked (no Numista picture)")
    assert session.urls == ["https://en.numista.com/a.jpg"]  # the Commons picture was not even downloaded
    assert check(found, ["https://en.numista.com/b.jpg"])[1] == "not checked (Numista refuses picture downloads)"
    assert len(session.urls) == 1  # paused: no more tries
    now[0] += 601
    check(found, ["https://en.numista.com/c.jpg"])
    assert len(session.urls) == 2


# --- Lazy enrichment: the list first, the Commons pictures when the page asks -------------------------------------
def test_the_list_is_published_before_the_pictures_and_enriched_once(chat):
    from tests.test_graph import LIST

    chat.graph_deps.lazy_pictures = True
    chat.service.deps = chat.graph_deps
    calls = []
    real = chat.graph_deps.tools["find_pictures"]

    class Counting:
        def invoke(self, args):
            calls.append(args)
            return real.invoke(args)

    chat.graph_deps.tools = {**chat.graph_deps.tools, "find_pictures": Counting()}
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    assert calls == [] and all(not r["pictures"] for r in chat.state()["results"])  # published without pictures
    revision = chat.state()["published_revision"]
    first = chat.service.enrich_pictures("user-1", chat.id, revision)
    assert len(calls) == 1 and first["revision"] == revision
    again = chat.service.enrich_pictures("user-1", chat.id, revision)  # a second click / reload: no new search
    assert len(calls) == 1 and again == first
    from app.agent.service import ChatStateError

    with pytest.raises(ChatStateError):  # an older list's request
        chat.service.enrich_pictures("user-1", chat.id, revision - 1)


def test_an_unverified_picture_never_replaces_a_catalog_picture():
    from app.agent.render import commons_pictures
    from app.agent.schemas import Picture, ResultRef

    unverified = Picture(file="File:x.jpg", image="https://upload.wikimedia.org/x.jpg", page="https://commons/x",
                         check="unverified")
    ref = ResultRef(id="a", number=1, kind="banknote", numista_id="N#1", pictures=[unverified])
    assert commons_pictures(ref, has_catalog_pictures=True) == {}
    assert commons_pictures(ref, has_catalog_pictures=False)["images"] == [unverified.image]
    verified = unverified.model_copy(update={"check": "verified"})
    assert commons_pictures(ref.model_copy(update={"pictures": [verified]}), has_catalog_pictures=True)


# --- The customer's photos vs the open-licence pictures (one vision call) --------------------------------------------
def _photo_checker(asked, keep_side="obverse"):
    def check(photos, found, kind, config=None):
        asked.append((photos, [p.file for p in found], kind))
        kept = [p for p in found if p.side == keep_side]
        return kept, f"{len(kept)} of {len(found)} show the photographed note"
    return check


def test_the_photo_check_confirms_pictures_the_catalog_picture_could_not(chat):
    chat.pictures.files = DEMO_FILES
    chat.graph_deps.pictures_check = lambda found, numista: (found, "not checked (no Numista picture)")
    asked = []
    chat.service.photo_checker = _photo_checker(asked)
    chat.graph_deps.photo_check = chat.service.check_with_photo
    chat.service.recent_photos.keep(chat.id, ["cGhvdG8="])
    describe(chat)
    state = chat.state()
    [d2] = [r for r in state["results"] if r["numista_id"] == "N#D2"]
    assert [(p["side"], p["check"]) for p in d2["pictures"]] == [("obverse", "verified")]
    assert asked == [(["cGhvdG8="], [p.file for p in DEMO_FILES], "banknote")]  # one call for the whole list
    assert state["picture_search"]["photo_check"] == "1 of 2 show the photographed note"


def test_without_photos_in_memory_there_is_no_photo_check(chat):
    chat.pictures.files = DEMO_FILES
    chat.graph_deps.pictures_check = lambda found, numista: (found, "not checked (no Numista picture)")
    asked = []
    chat.service.photo_checker = _photo_checker(asked)
    chat.graph_deps.photo_check = chat.service.check_with_photo
    chat.service.recent_photos.keep(chat.id, ["cGhvdG8="])
    chat.service.recent_photos.forget(chat.id)  # as when the chat is deleted or the hour is over
    describe(chat)
    assert asked == [] and "photo_check" not in chat.state()["picture_search"]


def test_a_comparison_that_failed_is_overruled_by_the_photo_only_for_a_strong_match():
    from types import SimpleNamespace

    from app.agent.schemas import ResultRef
    from app.services.enrichment import _check_with_photo

    item = note("10 Hryven", "10 Hryven", "2015", currency="Hryvnia")
    found = [picture("10 Ukrainian hryvnia in 2015 Obverse.jpg", "obverse"),
             picture("10 Ukrainian hryvnia in 2015 Reverse.jpg", "reverse"),
             picture("100 Ukrainian hryvnia in 2015 Obverse.jpg", "obverse")]  # another value: never asked
    asked = []
    deps = SimpleNamespace(memory=SimpleNamespace(get=lambda chat_id, key: item),
                           photo_check=lambda chat_id, pictures, kind: _photo_checker(asked)(["p"], pictures, kind))
    for confidence, conflicts, verdict, expected in [
            ("strong", [], "0 of 2 look alike", True), ("tentative", [], "0 of 2 look alike", False),
            ("strong", ["years"], "0 of 2 look alike", False), ("weak", [], "not checked (no Numista picture)", True)]:
        asked.clear()
        ref = ResultRef(id="10 Hryven", number=1, kind="banknote", numista_id="N#1", confidence=confidence,
                        conflicts=conflicts)
        _check_with_photo(deps, "chat", [ref], found, {"N#1": verdict}, "banknote")
        assert bool(asked) is expected, (confidence, conflicts, verdict)
        if expected:
            assert asked[0][1] == [p.file for p in found[:2]]
            assert [p.side for p in ref.pictures] == ["obverse"] and ref.pictures[0].check == "verified"


def test_photo_check_sends_small_jpegs_and_a_failure_confirms_nothing():
    import io

    from PIL import Image

    from app.agent.picture_check import PhotoCheck

    png = io.BytesIO()
    Image.new("RGB", (1200, 600), (30, 90, 200)).save(png, "PNG")

    class Session:
        def __init__(self):
            self.headers = {}

        def get(self, url, timeout, stream):
            return Download(png.getvalue()) if "ok" in url else Download(b"<html>", "text/html")

    sent = []

    def same_note(photos, references, kind, config):
        sent.append(references)
        return {1}
    ok = [Picture(file=f"File:{n}", image=f"https://u/ok/{n}", page="https://c/x") for n in ("a.png", "b.png")]
    bad = Picture(file="File:c.png", image="https://u/bad/c.png", page="https://c/x")
    kept, verdict = PhotoCheck(same_note, session=Session())(["photo"], [ok[0], bad, ok[1]], "banknote")
    assert kept == [ok[1]] and verdict == "1 of 2 show the photographed note"  # the unreadable one is not sent
    with Image.open(io.BytesIO(__import__("base64").b64decode(sent[0][0]))) as small:
        assert small.format == "JPEG" and max(small.size) <= 640

    def failing(*args):
        raise TimeoutError
    assert PhotoCheck(failing, session=Session())(["photo"], ok, "banknote") == ([], "not checked (TimeoutError)")
    assert PhotoCheck(same_note, session=Session())([], ok, "banknote") == ([], "")


def test_recent_photos_are_kept_an_hour_at_most():
    from app.agent.vision import RecentPhotos

    now = [0.0]
    recent = RecentPhotos(clock=lambda: now[0])
    recent.keep("chat", ["a", "b"])
    now[0] = 3599
    assert recent.of("chat") == ["a", "b"]
    now[0] = 3600
    assert recent.of("chat") == []


def test_work_after_a_reply_adds_its_usage_but_no_message():
    from app.services.usage import add

    total = add(add({}, {"model_calls": 3}), {"model_calls": 1, "after_reply": True})
    assert total["messages"] == 1 and total["model_calls"] == 4


# --- Downloads are bounded while they arrive --------------------------------------------------------------------------
def downloads(answer, monkeypatch=None):
    """Both ways a picture is downloaded, on one answer: what each made of it."""
    from types import SimpleNamespace

    from app.agent.picture_check import PhotoCheck, PictureCheck
    session = SimpleNamespace(headers={}, get=lambda url, timeout, stream: answer())
    return PictureCheck(session=session)._download("https://u/a"), PhotoCheck(None, session=session)._reference("https://u/a")


def test_a_picture_download_stops_at_its_limit_and_is_closed():
    made = []

    def endless():
        made.append(Download(chunks=(b"x" * 65536 for _ in range(10**6))))  # 64 GB, and no Content-Length
        return made[-1]
    assert downloads(endless) == (None, None)
    assert all(d.read <= 4_000_000 + 65536 and d.closed for d in made) and len(made) == 2


@pytest.mark.parametrize("answer", [
    {"content": b"x", "Content-Length": "4000001"}, {"content": b"<html>", "kind": "text/html"},
    {"content": b"", "status": 404}])
def test_what_is_not_a_picture_of_our_size_is_not_even_read(answer):
    made = []
    assert downloads(lambda: made.append(Download(**answer)) or made[-1]) == (None, None)
    assert [d.read for d in made] == [0, 0] and all(d.closed for d in made)


def test_a_picture_that_trickles_in_is_given_up(monkeypatch):
    from app.agent import picture_check

    now = [0.0]

    def trickle():
        for _ in range(100):
            now[0] += 5  # each part within the read timeout
            yield b"x"
    monkeypatch.setattr(picture_check.time, "monotonic", lambda: now[0])
    made = []
    assert downloads(lambda: made.append(Download(chunks=trickle())) or made[-1]) == (None, None)
    assert all(d.read <= 2 for d in made)


def test_a_small_file_with_a_huge_picture_is_not_decoded():
    import io

    from PIL import Image

    from app.agent.picture_check import design, signature

    out = io.BytesIO()
    Image.new("1", (4000, 3001)).save(out, "PNG")
    assert len(out.getvalue()) < 10_000 and design(out.getvalue()) is None and design(out.getvalue(), True) is None
    with pytest.raises(ValueError, match="too many pixels"):
        signature(out.getvalue())
    assert downloads(lambda: Download(out.getvalue()))[1] is None
