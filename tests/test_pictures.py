"""Pictures from Wikimedia Commons (app/agent/pictures.py): searched in parallel to the Numista request with our own
data, matched to the items locally, saved for Found (never Numista's pictures)."""

import pytest
import requests

from app.agent.pictures import CommonsPictures, pictures_for, queries, values_in
from app.agent.schemas import CatalogIds, CurrencyOverview, Identification, ItemDetails, Picture, SearchCriteria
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


def test_commons_answers_are_read_cached_and_errors_give_no_pictures():
    page = {"index": 1, "title": "File:Zimbabwe $10 billion 2008 Obverse.jpg", "imageinfo": [{
        "thumburl": "https://upload.wikimedia.org/x.jpg", "url": "https://upload.wikimedia.org/full.jpg",
        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Z.jpg",
        "extmetadata": {"Artist": {"value": "<a href='/u'>Some &amp; One</a>"},
                        "LicenseShortName": {"value": "Public domain"}}}]}
    session = FakeSession({"query": {"pages": [page]}})
    commons = CommonsPictures("test-agent", session=session)
    [found] = commons.search("Zimbabwe banknote 2008")
    assert (found.image, found.author, found.licence, found.side) == (
        "https://upload.wikimedia.org/x.jpg", "Some & One", "Public domain", "obverse")
    assert session.headers["User-Agent"] == "test-agent"
    commons.search("zimbabwe BANKNOTE 2008")
    assert session.calls == 1  # cached
    failing = CommonsPictures(session=FakeSession(requests.HTTPError("429 Too Many Requests")))
    assert failing.search("anything") == []
    busy = FakeSession({"error": {"code": "cirrussearch-too-busy-error"}})
    commons = CommonsPictures(session=busy)
    assert commons.search("anything") == [] and busy.calls == 2  # tried once more, then no pictures
    assert commons.search("anything") == [] and busy.calls == 4  # not cached: asked again next time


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

        def get(self, url, timeout):
            self.urls.append(url)

            class Response:
                status_code, headers, content = 403, {"cf-mitigated": "challenge"}, b""
            return Response()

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
