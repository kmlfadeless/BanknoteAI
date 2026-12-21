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
        job.run_option(number)  # the incident: the model chose the number although the page was option 0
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
def test_few_points_on_a_small_reference_are_no_evidence_but_a_match_still_counts():
    thumbnail, full = 180, 800
    assert picture_check.judge([22, 9], [thumbnail, thumbnail])["verdict"] == "inconclusive"
    assert picture_check.judge([11, 6], [thumbnail, thumbnail])["verdict"] == "inconclusive"  # not "another design"
    assert picture_check.judge([11, 6], [full, thumbnail])["verdict"] == "inconclusive"  # one side may be the photo's
    assert picture_check.judge([11, 6], [full, full])["verdict"] == "different_design"
    assert picture_check.judge([30], [full])["verdict"] == "same_design"
    assert picture_check.judge([30, 5], [full, thumbnail])["verdict"] == "same_design"
    assert picture_check.judge([60], [thumbnail])["verdict"] == "inconclusive"  # chance agreements on few keypoints


def test_inconclusive_scores_neither_reach_the_model_nor_justify_reasons_or_reordering():
    # The incident's numbers: 22, 17 and 11 matched points on thumbnails, the right design in the middle.
    points = {"1a": 22, "2a": 17, "3a": 11}
    items = {n: note(n, "10 Hryven", years) for n, years in ((1, "1994-2000"), (2, "2006-2015"), (3, "2004-2005"))}
    refs = [ResultRef(id=i.id, number=n, kind="banknote", numista_id=f"N#{n}") for n, i in items.items()]
    ranked = RankJob(kind="banknote", chat_id="c", refs=refs, items=items, criteria=CRITERIA, candidates=[GUESS],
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


def test_the_comparison_reports_only_numbers_and_needs_a_large_reference_to_call_a_design_different():
    photo = picture_check.photo_designs([base64.b64encode(note_picture(1, tilt=1.0)).decode()])
    other = note_picture(2)
    host = PictureHost({"small-front": jpeg(other, 180), "small-back": jpeg(other, 180),
                        "large-front": jpeg(other, 800), "large-back": jpeg(other, 800)})
    check = picture_check.PictureCheck(session=host)
    small = check.photo_similarity(photo, ["small-front", "small-back"])
    assert small["verdict"] == "inconclusive"  # another design; on a thumbnail its chance points may even be many
    assert check.photo_similarity(photo, ["large-front", "large-back"])["verdict"] == "different_design"
    host.pictures["mine"] = jpeg(note_picture(1), 800)
    assert check.photo_similarity(photo, ["mine", "small-back"])["verdict"] == "same_design"
    [(width, height, keypoints, inliers), _] = small["references"]
    assert max(width, height) == 180 and keypoints > 0 and inliers <= small["points"]
    assert small["photo_keypoints"][0] > 0
    assert set(small) == {"verdict", "points", "same_design", "score", "references", "photo_keypoints"}
