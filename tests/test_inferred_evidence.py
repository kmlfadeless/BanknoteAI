"""Evidence our own models inferred is not treated as observed or verified (synthetic data, offline).

Modelled on a real chat: a photo read correctly as "10 hryven" from one country, plus a Pick number the photo
reader recalled wrongly (catalogue numbers are never printed on the item). The first automatic search used that
number instead of the country's page for the face value read from the photo; every linked record carried the
wrong number; small catalog thumbnails gave photo scores in the noise band, and the ranking ordered by them.
"""

import base64
import io

import pytest
from PIL import Image

from app.agent import lookup, picture_check
from app.agent.ranking_agent import RankJob
from app.agent.schemas import CatalogIds, Identification, ItemDetails, ResultRef, SearchCriteria
from app.agent.search_agent import SearchJob, _brief
from app.services.evaluation import stated_identification
from app.tools.registry import ToolRefused
from tests.test_ranking_agent import CRITERIA, design_score, note, note_picture
NO_YEARS = CRITERIA.model_copy(update={"year_from": None, "year_to": None})  # the customer gave no years

GUESS = Identification(title="10 Hryven, Ukraine", country="Ukraine", denomination="10 hryven", currency="Hryvnia",
                       unit="hryvnia", pick="118", description="Read from the customer's photo.")
OBSERVED = SearchCriteria(countries=["ua"], denomination="10 hryven", currency="Hryvnia")


class CountingCatalog:
    """No records; counts the requests by family."""

    def __init__(self):
        self.calls = []

    def browse(self, kind, codes, country, year_from, year_to, trace, value=None):
        self.calls.append(("browse", value))
        return []

    def find_by_number(self, kind, codes, country, number, trace):
        self.calls.append(("number", number))
        return []

    def search(self, kind, criteria, limit, trace):
        self.calls.append(("search", None))
        return []


def search_job(criteria=OBSERVED, candidates=(GUESS,), observed=None, **extra):
    catalog = CountingCatalog()
    plans = lookup.plan_searches("banknote", list(candidates), criteria, lambda *_: ["ua"], [])
    observed = {*criteria.countries, *criteria.related_countries} if observed is None else observed
    return SearchJob(catalog, None, "banknote", list(candidates), criteria, plans, [], observed_countries=observed,
                     **extra), catalog


def option(job, method):
    return next(i for i, p in enumerate(job.plans) if p.method == method)


# --- 1. The turn's automatic request ---------------------------------------------------------------------------------
def test_an_inferred_number_cannot_take_the_automatic_search_from_the_observed_country_and_value():
    job, catalog = search_job()
    number = option(job, lookup.BY_NUMBER)
    with pytest.raises(ToolRefused) as refused:
        job.run_option(number)  # the model chooses the number although the page is option 0
    assert "guess" in refused.value.reason
    with pytest.raises(ToolRefused):
        job.run_number("P-118", "Ukraine")  # the other tool path
    with pytest.raises(ToolRefused):
        job.run_number("P-200", "Ukraine")  # a number the model names for no hypothesis
    assert catalog.calls == [] and not job.searched
    job.run_option(option(job, lookup.BY_COUNTRY))
    assert catalog.calls == [("browse", "10")]


def test_the_options_say_what_each_request_asks_for():
    job, _ = search_job()
    options = {o["option"]: o for o in job.options()}
    page, number = options[option(job, lookup.BY_COUNTRY)], options[option(job, lookup.BY_NUMBER)]
    assert "face value 10" in page["lookup"] and page["face_value"] == "10" and "not_now" not in page
    assert "guess" in number["lookup"] and "not_now" in number
    assert "recollection" in _brief(job)


def test_the_deterministic_choice_skips_a_refused_number():
    job, catalog = search_job()
    job.plans.insert(0, job.plans.pop(option(job, lookup.BY_NUMBER)))  # the number first (e.g. after a reorder)
    job.run_option(job.first_option())
    assert catalog.calls == [("browse", "10")]


@pytest.mark.parametrize("case", ["customer_number", "asked_for_one_more", "no_face_value", "country_not_observed"])
def test_a_number_stays_possible_when_nothing_stronger_covers_it(case):
    criteria, extra, observed = OBSERVED, {}, None
    if case == "customer_number":
        criteria = OBSERVED.model_copy(update={"catalog_number": "118"})
    elif case == "asked_for_one_more":
        extra = {"automatic": False}
    elif case == "no_face_value":
        criteria = OBSERVED.model_copy(update={"denomination": None})
    else:
        observed = set()
    job, catalog = search_job(criteria, observed=observed, **extra)
    job.run_number("P-118", "Ukraine")
    assert catalog.calls == [("number", "118")]


# --- 2. Our model's catalogue number on a linked catalog record ------------------------------------------------------
def linked(record_pick=None, full=False):
    item = ItemDetails(id="numista-1", kind="banknote", title="10 Hryven", country="Ukraine", years="2006-2015",
                       denomination="10", currency="", short_description="", obverse="", reverse="",
                       catalog_ids=CatalogIds(numista="N#1", pick=record_pick), record="full" if full else "summary")
    ref = ResultRef(id=item.id, number=1, kind="banknote", numista_id="N#1", identification=GUESS,
                    verification="verified", confidence="strong")
    return ref, item


def test_a_guessed_number_is_never_stated_as_a_linked_records_number():
    ref, item = linked()
    facts = stated_identification(ref, item)
    assert "pick" not in facts and "guess" in facts["catalogue_number"] and facts["denomination"] == "10 hryven"
    assert "pick" not in stated_identification(ref, None)  # the record left short-term memory
    assert "pick" not in stated_identification(*linked("P#119a", full=True))  # the record says otherwise
    assert stated_identification(*linked("P#118", full=True))["pick"] == "118"  # confirmed by the record itself
    suggestion = ResultRef(id="ai-1", number=2, kind="banknote", source="ai", identification=GUESS)
    assert stated_identification(suggestion, None)["pick"] == "118"  # an AI suggestion says it is unverified


# --- 3. Inconclusive photo comparisons -------------------------------------------------------------------------------
def test_verdicts_need_enough_points_on_a_large_enough_reference():
    tiny, thumbnail, full = 120, 180, 800  # 180: the catalog's search thumbnails, the smallest size measured
    assert picture_check.judge([22, 9], [thumbnail, thumbnail])["verdict"] == "inconclusive"  # 15-59: no evidence
    assert picture_check.judge([59], [full])["verdict"] == "inconclusive"  # what a note of the same series can reach
    assert picture_check.judge([11, 6], [thumbnail, thumbnail])["verdict"] == "different_design"
    assert picture_check.judge([11, 6], [full, full])["verdict"] == "different_design"
    assert picture_check.judge([11, 6], [tiny, tiny])["verdict"] == "inconclusive"  # smaller than ever measured
    assert picture_check.judge([11, 6], [full, tiny])["verdict"] == "inconclusive"  # one side may be the photo's
    assert picture_check.judge([60], [thumbnail])["verdict"] == "same_design"
    assert picture_check.judge([60, 5], [full, tiny])["verdict"] == "same_design"
    assert picture_check.judge([300], [tiny])["verdict"] == "inconclusive"  # chance agreements on a tiny picture


def test_inconclusive_scores_neither_reach_the_model_nor_justify_reasons_or_reordering():
    # Points in the inconclusive band (15-59) on thumbnails, the right design in the middle.
    points = {"1a": 22, "2a": 17, "3a": 16}
    items = {n: note(n, "10 Hryven", years) for n, years in ((1, "1994-2000"), (2, "2006-2015"), (3, "2004-2005"))}
    refs = [ResultRef(id=i.id, number=n, kind="banknote", numista_id=f"N#{n}") for n, i in items.items()]
    ranked = RankJob(kind="banknote", chat_id="c", refs=refs, items=items, criteria=NO_YEARS, candidates=[GUESS],
                     photos=lambda: ["s"], photo_identification=True, identifying=True,
                     picture_score=design_score(lambda links: points[links[0].rsplit("/", 1)[1][:2]], side=180))
    answer = ranked.compare_with_photo([])
    assert {r["photo"] for r in answer["results"]} == {"inconclusive"}
    assert all(set(r) == {"number", "photo"} for r in answer["results"])  # no score, no points
    ranked.found_pictures[1] = ["a free picture"]
    ranked.finish([{"number": 2, "reasons": ["country_fits"]},
                   {"number": 1, "reasons": ["closest_to_photo", "looks_like_photo", "free_picture_found"]},
                   {"number": 3, "reasons": ["differs_from_photo"]}])
    assert ranked.order == [2, 1, 3]  # no photo verdict: the guard moves nothing
    assert ranked.reasons == {2: [], 1: [], 3: []}


def test_a_free_picture_is_a_reason_only_in_a_thematic_list():
    items = {n: note(n, "10 Hryven", "2006-2015") for n in (1, 2)}
    refs = [ResultRef(id=i.id, number=n, kind="banknote", numista_id=f"N#{n}") for n, i in items.items()]
    thematic = RankJob(kind="banknote", chat_id="c", refs=refs, items=items, criteria=CRITERIA)
    thematic.found_pictures[1] = ["a free picture"]
    thematic.finish([{"number": 1, "reasons": ["free_picture_found"]}])
    assert thematic.reasons == {1: ["free_picture_found"]}


def jpeg(picture: bytes, width: int) -> bytes:
    image = Image.open(io.BytesIO(picture))
    image.thumbnail((width, width))
    out = io.BytesIO()
    image.save(out, "JPEG", quality=80)
    return out.getvalue()


class PictureHost:
    """Serves the given catalog pictures from memory (no network)."""

    def __init__(self, pictures: dict[str, bytes]):
        self.pictures, self.headers = pictures, {}

    def get(self, url, timeout=None):
        host = self

        class Response:
            status_code, headers, content = 200, {"Content-Type": "image/jpeg"}, host.pictures[url]

            def raise_for_status(self):
                pass

        return Response()


def test_the_comparison_reports_only_numbers_and_needs_a_large_enough_reference_for_a_verdict():
    photo = picture_check.photo_designs([base64.b64encode(note_picture(1, tilt=1.0)).decode()])
    other = note_picture(2)
    host = PictureHost({"tiny-front": jpeg(other, 120), "tiny-back": jpeg(other, 120),
                        "small-front": jpeg(other, 180), "small-back": jpeg(other, 180),
                        "large-front": jpeg(other, 480), "large-back": jpeg(other, 480),
                        "mine": jpeg(note_picture(1), 180)})
    check = picture_check.PictureCheck(session=host)
    assert check.photo_similarity(photo, ["tiny-front", "tiny-back"])["verdict"] == "inconclusive"
    small = check.photo_similarity(photo, ["small-front", "small-back"])
    assert small["verdict"] != "same_design"  # another design: on a thumbnail, "different" or no evidence
    assert check.photo_similarity(photo, ["large-front", "large-back"])["verdict"] == "different_design"
    assert check.photo_similarity(photo, ["mine", "tiny-back"])["verdict"] == "same_design"
    [(width, height, keypoints, inliers), _] = small["references"]  # measured before the picture is enlarged
    assert max(width, height) == 180 and keypoints > 0 and inliers <= small["points"]
    assert small["photo_keypoints"][0] > 0
    assert set(small) == {"verdict", "points", "same_design", "score", "references", "photo_keypoints"}


# --- Thumbnail scale and notes of the same series ---------------------------------------------------------------------
def series_note(series: int, motif: int) -> bytes:
    """A synthetic note: its series' emblem and text block (the same corner on every note of the series) and its own
    design on the rest."""
    import numpy as np
    from PIL import ImageDraw

    common, own = np.random.default_rng(series), np.random.default_rng(1000 + motif)
    width, height, corner = 480, 240, 72
    image = Image.new("RGB", (width, height), tuple(int(c) for c in own.integers(170, 240, 3)))
    draw = ImageDraw.Draw(image)
    for _ in range(24):
        x, y, s = int(common.integers(4, corner)), int(common.integers(4, height // 2)), int(common.integers(4, 14))
        draw.rectangle((x, y, x + s, y + s // 2), outline=(60, 40, 40), width=2)
    for _ in range(140):
        x, y, s = int(own.integers(corner + 5, width - 10)), int(own.integers(5, height - 10)), int(own.integers(4, 30))
        colour = tuple(int(c) for c in own.integers(0, 160, 3))
        if own.random() < 0.5:
            draw.rectangle((x, y, x + s, y + s // 2), outline=colour, width=2)
        else:
            draw.line((x, y, x + s, y + int(own.integers(-20, 20))), fill=colour, width=2)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def photographed(picture: bytes) -> str:
    """The note on a wooden table, at an angle, as a phone JPEG (base64, as the chat keeps photos)."""
    import cv2
    import numpy as np

    noise = np.random.default_rng(7).normal(0, 8, (900, 1200, 3))
    canvas = np.clip(np.full((900, 1200, 3), (110, 72, 40), float) + noise, 0, 255).astype(np.uint8)
    note = np.array(Image.open(io.BytesIO(picture)).convert("RGB").resize((960, 480)))
    corners = np.float32([[190, 210], [1070, 220], [1090, 700], [110, 660]])
    warped = cv2.warpPerspective(note, cv2.getPerspectiveTransform(
        np.float32([[0, 0], [960, 0], [960, 480], [0, 480]]), corners), (1200, 900))
    shown = warped.sum(axis=2) > 0
    canvas[shown] = warped[shown]
    out = io.BytesIO()
    Image.fromarray(canvas).save(out, "JPEG", quality=80)
    return base64.b64encode(out.getvalue()).decode()


@pytest.mark.parametrize("series", [1, 2, 3, 4])
def test_a_catalog_thumbnail_is_enlarged_and_a_note_of_the_same_series_is_not_the_same_design(series):
    mine, sibling = series_note(series, 10 * series + 1), series_note(series, 10 * series + 2)
    [photo] = picture_check.photo_designs([photographed(mine)])
    thumbnail = jpeg(mine, 180)
    # The scale problem: compared at its own 180 px, the right thumbnail gets too few points for a verdict.
    assert picture_check.matched_points(photo, picture_check.design(thumbnail)) < picture_check.SAME_DESIGN
    host = PictureHost({"mine": thumbnail, "sibling": jpeg(sibling, 180)})
    check = picture_check.PictureCheck(session=host)
    assert check.photo_similarity([photo], ["mine"])["verdict"] == "same_design"
    sibling_check = check.photo_similarity([photo], ["sibling"])
    assert sibling_check["verdict"] != "same_design" and sibling_check["points"] < picture_check.SAME_DESIGN


def test_the_commons_file_check_keeps_its_own_threshold():
    # Not part of the photo measurements: Commons pictures vs the catalog's stay as they were.
    assert picture_check.COMMONS_SAME_DESIGN == 25 and picture_check.SAME_DESIGN == 60
