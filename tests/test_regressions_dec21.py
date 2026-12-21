"""Regressions found in manual testing: shop offers (missing facts, years, variants, one page per shop), one item
across photos and answers, photo failures, usage by agent. Offline: made-up pages, fake models, made-up catalog
entries (no Numista data, no photos of the customer)."""

import json

from langchain_core.messages import AIMessage

from app.agent import evidence, goal_agent, replies, vision
from app.agent.schemas import CriteriaUpdate, Identification, ResultRef, SearchCriteria, SideDescription
from app.domain.objective import SearchObjective
from app.domain.ranking import Code, Ranked, rank
from app.services import dialogue, failures, offers, usage
from app.tools.registry import ToolRefused
from app.tools.settings import InMemoryToolSettings, ToolSettings
from app.tools import build_registry
from tests.test_offers import Response, Session
from tests.test_photo_clarification import issues  # noqa: F401  (a fixture)
from tests.test_ranking_agent import note_picture

GERMANY = offers.COUNTRIES["DE"]
# Our identification without a year: value, issuer, currency and the design.
MAZEPA = offers.ShopFacts("banknote", "10 Hryven, Ukraine", "Ukraine", "10 hryven", "hryvnia", "",
                          design=("Portrait of Ivan Mazepa", "Kyiv Pechersk Lavra"))


def judge_says(**by_site):
    def judge(item, pages):
        return {p["id"]: {"page": "single_offer", "status": "for_sale", "market": "unknown",
                          "same_item": by_site.get(p["site"], "unclear")} for p in pages}
    return judge


# --- A missing fact is not a contradiction ------------------------------------------------------------------------
def test_without_our_year_a_listing_of_the_type_is_shown_labelled_not_as_an_exact_issue():
    pages = [("Ukraine 10 Hryvnias Banknote (10 UAH) Circulated", "https://shop.example.eu/en/products/ua-10",
              "4,90 €"),
             ("Ukraine 10 Hryven banknote UNC", "https://notes.example.com/item/ua-10", ""),
             ("Ukraine 10 Hryven banknote", "https://other.example.com/item/ua-10", "")]
    attempt = offers.assess("tavily", pages, MAZEPA, GERMANY, judge_says(**{
        "shop.example.eu": "same_type", "notes.example.com": "other_issue", "other.example.com": "unclear"}))
    verdicts = {c.site: (c.verdict, c.reason, c.fit) for c in attempt.candidates}
    assert verdicts["shop.example.eu"] == ("relevant", "", "same_type")
    assert verdicts["notes.example.com"][0] == "partial" and verdicts["other.example.com"][0] == "partial"
    assert attempt.quality()["exact_issue"] == 0 and attempt.quality()["same_type_variant_unconfirmed"] == 1
    # Before, the same page could only be "partial / issue_not_stated": never shown (8 searches, 0 offers).
    unjudged = offers.assess("tavily", pages, MAZEPA, GERMANY)  # no semantic check: our checks alone do not show it
    assert unjudged.offers == [] and unjudged.outcome == "partial_matches_only"


def test_the_customer_reads_that_the_variant_is_not_confirmed():
    job = goal_agent.GoalJob(kind="banknote", items={1: goal_agent.GoalItem(1, "r1", "possible", MAZEPA)},
                             country="DE", wants={"buy": True}, event={"type": "customer_asked", "goal": "buy",
                                                                       "number": 1}, user_id="u", history_writer=None,
                             offer_search=offers.OfferSearch("t", "", "", "", session=Session(Response(200, {
                                 "results": [{"title": "Ukraine 10 Hryvnias Banknote (10 UAH)", "content": "4,90 €",
                                              "url": "https://shop.example.eu/en/products/ua-10"}]}))),
                             allowance=None, offer_judge=judge_says(**{"shop.example.eu": "same_type"}))
    seen = job.search_shops("tavily", 1, {})
    assert seen["outcome"] == "relevant_offers_found" and seen["relevant_offers"][0]["fit"] == "same_type"
    [message] = job.customer_messages()
    assert replies.OFFERS_SAME_TYPE in message["text"] and message["offers"]["number"] == 1
    assert job.shop["r1"]["offers"][0]["fit"] == "same_type"


# --- An identifying feature from our own identification ---------------------------------------------------------
def test_the_agent_may_narrow_a_search_with_words_of_our_own_design_description_only():
    assert MAZEPA.features() == ["Portrait of Ivan Mazepa", "Kyiv Pechersk Lavra"]
    assert MAZEPA.feature_words("Ivan Mazepa") == "Ivan Mazepa"
    assert MAZEPA.feature_words("Taras Shevchenko") == "" and MAZEPA.feature_words("serial AB1234567") == ""
    assert MAZEPA.query(GERMANY, feature="Ivan Mazepa") == "Ukraine 10 Hrywnja Ivan Mazepa Banknote kaufen"
    session = Session(Response(200, {"results": []}))
    job = goal_agent.GoalJob(kind="banknote", items={1: goal_agent.GoalItem(1, "r1", "possible", MAZEPA)},
                             country="DE", wants={"buy": True}, event={"type": "new_list"}, user_id="u",
                             history_writer=None, offer_search=offers.OfferSearch("t", "", "", "", session=session),
                             allowance=None, offer_judge=None)
    try:
        job.search_shops("tavily", 1, {"feature": "Taras Shevchenko"})  # not ours: refused before any request
        raise AssertionError("not refused")
    except ToolRefused as refused:
        assert refused.code == "invalid_arguments"
    assert json.loads(job.brief())["results"][0]["search_options"]["identifying_features"] == MAZEPA.features()
    job.search_shops("tavily", 1, {"feature": "Ivan Mazepa"})
    [(_, body)] = session.calls
    assert "Ivan Mazepa" in body["query"] and job.diagnostics[-1]["strategy"]["feature"] is True


# --- One page per shop, chosen after the checks -------------------------------------------------------------------
def test_a_better_listing_of_the_same_shop_is_not_lost_to_an_earlier_weaker_one():
    pages = [("Ukraine 10 Hryven banknote lot", "https://shop.example.co.uk/products/ukraine-10-hryven-lot-12", ""),
             ("Ukraine 10 Hryven banknote UNC", "https://shop.example.co.uk/products/ukraine-10-hryven-unc-34", "")]

    def judge(item, found):
        return {p["id"]: {"page": "single_offer", "status": "for_sale",
                          "same_item": "other_issue" if p["title"].endswith("lot") else "same_type"} for p in found}
    attempt = offers.assess("openrouter", pages, MAZEPA, GERMANY, judge)
    assert [o.url for o in attempt.offers] == ["https://shop.example.co.uk/products/ukraine-10-hryven-unc-34"]
    reasons = {c.url: c.reason for c in attempt.candidates}
    assert reasons["https://shop.example.co.uk/products/ukraine-10-hryven-lot-12"] == "same_site"


# --- One item across photos and answers ------------------------------------------------------------------------
SPITSBERGEN = Identification(title="25 Rubles 1993, Spitsbergen (Arktikugol)", country="Spitsbergen (Arktikugol)",
                             denomination="25 rubles", currency="ruble", year_from=1993, year_to=1993,
                             description="x", obverse="polar bear, map of Svalbard")
RUSSIA = Identification(title="25 Rubles 1993, Russia", country="Russia", denomination="25 rubles", currency="ruble",
                        year_from=1993, year_to=1993, description="x", reverse="numeral 25")


def test_a_place_that_is_no_known_country_does_not_contradict_a_country():
    assert evidence.compatible("25", "Spitsbergen (Arktikugol)", "25", "Russia")
    assert not evidence.compatible("25", "Russia", "25", "Ukraine")  # two known countries still disagree
    assert not evidence.compatible("25", "Spitsbergen", "50", "Russia")  # another face value still does


def test_the_more_specific_earlier_hypothesis_is_kept_when_the_other_side_is_broader():
    found = evidence.keep_specific([SPITSBERGEN], [RUSSIA])
    assert [f.title for f in found] == ["25 Rubles 1993, Spitsbergen (Arktikugol)", "25 Rubles 1993, Russia"]
    assert found[0].reverse == "numeral 25"  # completed with the other side
    other = RUSSIA.model_copy(update={"denomination": "50 rubles", "title": "50 Rubles 1993, Russia"})
    assert [f.title for f in evidence.keep_specific([SPITSBERGEN], [other])] == ["50 Rubles 1993, Russia"]


def test_i_dont_know_the_country_is_never_asked_again_and_keeps_the_place_words_read_from_the_item():
    before = SearchCriteria(place_text="Spitsbergen", denomination="25", currency="ruble")
    turn = dialogue.apply_turn(SearchObjective(asked=["country"]), before, before,  # we asked for the country
                               CriteriaUpdate(unknown_fields=["country"], answers_last_question="unknown"),
                               "I don't know", None, lambda text: [])
    assert turn.criteria.place_text == "Spitsbergen"  # evidence from the item, not the customer's claim
    assert "country" in dialogue.settled_fields(turn.objective)
    assert not any("country" in m for m in turn.criteria.missing(dialogue.settled_fields(turn.objective)))
    assert "country" not in " ".join(SearchCriteria(place_text="Spitsbergen").missing())  # a place is known


def test_place_words_that_name_no_issuer_go_into_the_title_search():
    from app.agent.numista import NumistaCatalog

    sent = []

    class Transport:
        def get(self, path, params, family):
            sent.append((path, dict(params or {})))
            return {"issuers": []} if path == "/issuers" else {"types": [], "count": 0}
    catalog = NumistaCatalog("k", transport=Transport())
    catalog.search("coin", SearchCriteria(place_text="Spitsbergen", denomination="25", currency="ruble",
                                          year_from=1993))
    assert any(path == "/types" and "Spitsbergen" in params.get("q", "") for path, params in sent)


# --- Our hypothesis never confirms itself; an inscription we cannot check is said -----------------------------
def test_generic_matches_never_verify_a_described_inscription():
    def ranked(*codes):
        return Ranked("x", 3.0, 0.0, 0.0, list(codes), 0, None)
    [only], _ = rank([ranked(Code.COUNTRY_MATCH, Code.YEARS_MATCH, Code.SIDES_UNKNOWN)])
    assert only.verification == "partially_verified" and only.confidence == "tentative"
    [valued], _ = rank([ranked(Code.COUNTRY_MATCH, Code.VALUE_MATCH, Code.SIDES_UNKNOWN)])
    assert valued.verification == "verified"  # a face value the customer gave still discriminates


def test_the_list_says_the_typed_inscription_could_not_be_checked():
    refs = [ResultRef(id=f"x{n}", number=n, kind="banknote", numista_id=f"N#{n}", verification="partially_verified")
            for n in (1, 2)]
    state = {"item_kind": "banknote", "search_outcome": "tentative", "method": "describe",
             "criteria": SearchCriteria(countries=["ru"], sides=[SideDescription(inscriptions=["USSR"])]).model_dump()}
    text = json.dumps(replies.results_texts(refs, state, SearchObjective(), lambda c: c, [], False))
    assert "could not check the inscription" in text and "USSR" in text


# --- Why a photo could not be read -----------------------------------------------------------------------------
def test_a_failed_photo_reading_says_why_in_the_developer_log(chat):
    class Failing:
        name = "fake"

        def available(self):
            return True

        def read(self, photo, kind, config=None):
            raise TimeoutError("slow")
    chat.service.tool_settings = ToolSettings(build_registry(), InMemoryToolSettings(),
                                              {"catalog": "demo", "image_recognition": True})
    chat.service.image_analyzer = Failing()
    chat.start(era="unknown")
    chat.service.choose_method("user-1", chat.id, "photo")
    chat.service.submit_photos("user-1", chat.id, [note_picture(1)])
    assert chat.state()["photo_failures"] == ["timeout"]
    assert "photo_failures" in json.dumps(chat.service.developer_log(chat.id))
    assert [f["route"] for f in failures.of_chat(chat.id)] == ["photo_read"]
    assert vision.failure_code(ValueError("x")) == "provider_error"


# --- Usage by agent; web searches counted ----------------------------------------------------------------------
def test_the_chat_total_keeps_usage_by_role_and_counts_the_web_searches():
    recorder = usage.UsageRecorder()
    recorder.on_custom_event("provider_usage", {"role": "openrouter_web_search", "model": "m", "tokens_in": 3000,
                                                "tokens_out": 100, "cost_usd": 0.01, "credits": 0}, run_id=None)
    recorder.on_custom_event("provider_usage", {"role": "tavily_search", "model": "tavily", "credits": 1},
                             run_id=None)
    turn = recorder.summary()
    assert turn["model_calls"] == 0 and turn["web_searches"] == {"openrouter_web_search": 1, "tavily_search": 1}
    assert turn["cost_usd"] == 0.01 and turn["cost_complete"] is True
    total = usage.add(usage.add({}, turn), turn)
    assert total["by_role"]["openrouter_web_search"]["calls"] == 2
    assert total["by_role"]["openrouter_web_search"]["max_in"] == 3000
    assert total["web_searches"] == {"openrouter_web_search": 2, "tavily_search": 2}


def test_a_history_only_run_ends_without_a_round_just_to_say_it_is_done():
    from app.tools import build_registry
    from app.tools.registry import ToolContext
    from tests.test_tools import ScriptedToolModel, call

    item = goal_agent.GoalItem(1, "r1", "possible", MAZEPA, history_facts={"name": "10 Hryven"})
    job = goal_agent.GoalJob(kind="banknote", items={1: item}, country="DE", wants={"history": True},
                             event={"type": "new_list"}, user_id="u",
                             history_writer=lambda kind, items, detail: {1: "A short story."},
                             offer_search=offers.OfferSearch("t", "", "", ""), allowance=None, offer_judge=None)
    registry = build_registry()
    context = ToolContext(user_id="u", chat_id="c", phase="results", enabled=registry.enabled({}, {}))
    model = ScriptedToolModel(lambda messages: call("write_history_intros", numbers=[1]) if len(messages) == 2
                              else AIMessage(""))
    run = goal_agent.run(model, registry, context, job)
    assert run.model_calls == 1 and run.stop["reason"] == "goal_met" and run.stop["finished_by"] == "program"
    assert "search_tavily_offers" not in model.offered  # buying is not a goal: the shop tools are not sent


# --- Beside a result of the photo's design, results of another design are not offered as matches --------------
def test_results_of_another_design_go_to_the_others_and_are_not_saved_beside_a_same_design_result(issues):  # noqa: F811
    from app.agent import picture_check
    from app.agent.schemas import CatalogIds
    from tests.test_photo_clarification import BACK, FRONT, InOrder, Model
    from tests.test_tools import ScriptedToolModel

    base = issues.catalog._items["ua-10-2013"]
    issues.catalog._items["ua-10-2013x"] = base.model_copy(update={  # a record of the same years, another design
        "id": "ua-10-2013x", "image_urls": ["https://img.example/ua-10-2013x.jpg"],
        "catalog_ids": CatalogIds(numista="N#U2013X", pick="P-119x")})

    def similarity(photos, urls):
        if any(u.endswith("2013x.jpg") for u in urls):
            return {"verdict": picture_check.DIFFERENT, "points": 5, "score": 0.1, "same_design": False}
        return {"verdict": picture_check.SAME, "points": 90, "score": 0.75, "same_design": True}

    issues.graph_deps.search_model = ScriptedToolModel(Model())
    issues.graph_deps.picture_similarity = similarity
    issues.graph_deps.customer_photos = issues.service.recent_photos.of
    issues.service.tool_settings = ToolSettings(build_registry(), InMemoryToolSettings(),
                                                {"catalog": "demo", "image_recognition": True})
    issues.service.image_analyzer = InOrder(FRONT, BACK)
    issues.start(era="unknown")
    issues.service.choose_method("user-1", issues.id, "photo")
    issues.service.submit_photos("user-1", issues.id, [note_picture(1, tilt=1.0)])
    issues.service.submit_photos("user-1", issues.id, [note_picture(2, tilt=0.5)])
    state = issues.state()
    assert "N#U2013X" not in [r["numista_id"] for r in state["results"]]
    assert "N#U2013" in [r["numista_id"] for r in state["results"]]
    assert any(c["id"] == "ua-10-2013x" for c in state["considered"])  # under "Show the others"
    saved = [i.numista_id for e in issues.service.found("user-1") for i in e.items]
    assert "N#U2013X" not in saved


# --- Through the graph: the second photo keeps the specific hypothesis of the first -------------------------------
TOKEN_FRONT = vision.PhotoReading(
    shows_item=True, kind="coin", side="obverse", country="Spitsbergen (Arktikugol)", denomination="25 rubles",
    currency="ruble", unit="ruble", year_from=1993, confidence="high",
    title="25 Rubles 1993, Spitsbergen (Arktikugol)", features=["polar bear", "globe with a map"],
    inscriptions=["ARKTIKUGOL"])


def _second_photo(chat, second):
    """The first photo is read and searched (the real graph); the customer then sends another photo (the upload
    step, as after "By photo" again); its reading goes through read_photos and identify_item."""
    from tests.test_photo_clarification import InOrder

    chat.service.tool_settings = ToolSettings(build_registry(), InMemoryToolSettings(),
                                              {"catalog": "demo", "image_recognition": True})
    chat.service.image_analyzer = InOrder(TOKEN_FRONT, second)
    chat.start("coin", era="unknown")
    chat.service.choose_method("user-1", chat.id, "photo")
    chat.service.submit_photos("user-1", chat.id, [note_picture(1)])
    before = [i["title"] for i in chat.state()["identifications"] if i.get("source") != "reference"]
    config = {"configurable": {"thread_id": chat.id}}
    chat.service._graph.update_state(config, {"phase": "await_photos"})  # the upload step again
    chat.service.submit_photos("user-1", chat.id, [note_picture(2)])
    return before, [Identification(**i) for i in chat.state()["identifications"] if i.get("source") != "reference"]


def test_the_second_photo_keeps_the_specific_hypothesis_and_adds_what_it_shows(chat):
    broader = vision.PhotoReading(
        shows_item=True, kind="coin", side="reverse", country="Russia", denomination="25 rubles", currency="ruble",
        unit="ruble", year_from=1993, confidence="high", title="25 Rubles 1993, Russia",
        features=["large numeral 25"], inscriptions=["25 RUBLEI 1993"])
    before, after = _second_photo(chat, broader)
    assert before == ["25 Rubles 1993, Spitsbergen (Arktikugol)"]
    assert after[0].title == "25 Rubles 1993, Spitsbergen (Arktikugol)"  # kept first, not replaced by "Russia"
    assert "numeral 25" in (after[0].reverse or "")  # completed with what the second photo shows
    assert "25 Rubles 1993, Russia" in [i.title for i in after]  # the new reading stays a hypothesis too


def test_a_photo_of_another_item_drops_the_earlier_hypothesis(chat):
    other = vision.PhotoReading(
        shows_item=True, kind="coin", side="obverse", country="Russia", denomination="50 rubles", currency="ruble",
        unit="ruble", year_from=1993, confidence="high", title="50 Rubles 1993, Russia", features=["bear"])
    _, after = _second_photo(chat, other)
    assert [i.title for i in after] == ["50 Rubles 1993, Russia"]


def test_a_photo_of_another_period_drops_the_earlier_hypothesis(chat):
    later = vision.PhotoReading(
        shows_item=True, kind="coin", side="obverse", country="Russia", denomination="25 rubles", currency="ruble",
        unit="ruble", year_from=2011, confidence="high", title="25 Rubles 2011, Russia", features=["numeral 25"])
    _, after = _second_photo(chat, later)
    assert [i.title for i in after] == ["25 Rubles 2011, Russia"]


# --- Shopping: years, variants and offers -------------------------------------------------------------------------
import dataclasses  # noqa: E402
import threading  # noqa: E402

# The selected catalog entry's own years (short-term memory, local checks only); our identification has none.
ENTRY_2006 = dataclasses.replace(MAZEPA, type_years="2006-2015")


def _goal_job(session, judge, items=None, event=None):
    items = items or {1: goal_agent.GoalItem(1, "r1", "possible", ENTRY_2006)}
    return goal_agent.GoalJob(kind="banknote", items=items, country="DE", wants={"buy": True},
                              event=event or {"type": "customer_asked", "goal": "buy", "number": 1}, user_id="u",
                              history_writer=None, offer_search=offers.OfferSearch("t", "o", "https://or.example",
                                                                                   "m", session=session),
                              allowance=None, offer_judge=judge)


def tavily_pages(*pages):
    return Response(200, {"results": [{"title": t, "url": u, "content": s} for t, u, s in pages]})


def cited_pages(*pages):
    return Response(200, {"choices": [{"message": {"content": "", "annotations": [
        {"type": "url_citation", "url_citation": {"title": t, "url": u, "content": s}} for t, u, s in pages]}}]})


# A year the listing states, outside the selected entry's period, is never this entry's offer.
YEAR_PAGES = [("Ukraine 10 Hryven 1994 banknote UNC", "https://a.example.com/products/ua-10-1994", ""),
              ("Ukraine 10 Hryven 2013 banknote UNC", "https://b.example.com/products/ua-10-2013", ""),
              ("Ukraine 10 Hryven banknote UNC", "https://c.example.com/products/ua-10", "Shipped since 1994. 2,80 €")]


def test_a_stated_year_outside_the_catalog_entry_is_not_its_offer_even_without_our_year():
    attempt = offers.assess("tavily", YEAR_PAGES, ENTRY_2006, GERMANY, judge_says(**{
        s: "same_type" for s in ("a.example.com", "b.example.com", "c.example.com")}))
    found = {c.site: (c.verdict, c.reason, c.fit) for c in attempt.candidates}
    assert found["a.example.com"] == ("partial", "year_of_another_catalog_entry", "")  # explicitly incompatible
    # Explicitly compatible: shown, but 2013 inside 2006-2015 does not make it the exact variant
    assert found["b.example.com"] == ("relevant", "", "same_type")
    assert found["c.example.com"] == ("relevant", "", "same_type")  # missing (a date in the text is no issue year)
    # The same pages checked again from short-term memory (cached verdicts, no model call) ...
    cached = offers.assess("tavily", YEAR_PAGES, ENTRY_2006, GERMANY, None, attempt.verdicts)
    assert {c.site: c.verdict for c in cached.candidates}["a.example.com"] == "partial"
    # ... and only the shown offers kept after the memory expired (another result's offers, this entry's years).
    kept = [dict(o.to_dict(), fit="same_type") for o in offers.assess(
        "tavily", YEAR_PAGES, MAZEPA, GERMANY, judge_says(**{s: "same_type" for s in (
            "a.example.com", "b.example.com", "c.example.com")})).offers]
    assert "a.example.com" in [o["site"] for o in kept]  # shown for an identification without years
    again = offers.reassess("tavily", kept, ENTRY_2006, GERMANY)
    assert "a.example.com" not in [o.site for o in again.offers]


# Two successful searches of one run: both providers' offers are kept, one per shop, best first.
def test_a_later_successful_search_adds_to_the_offers_instead_of_replacing_them():
    session = Session(
        tavily_pages(("Ukraine 10 Hryven 2013 banknote", "https://shop1.example.de/products/ua-10-2013", "4,90 €"),
                     ("Ukraine 10 Hryven 2010 banknote", "https://shop3.example.com/products/ua-10-2010", "")),
        cited_pages(("Ukraine 10 Hryven 2013 UNC", "https://shop2.example.at/products/ua-10-2013", "3,90 €"),
                    ("Ukraine 10 Hryven 2013 banknote", "https://shop1.example.de/products/ua-10-2013", "4,90 €")))

    def judge(item, pages):
        return {p["id"]: {"page": "single_offer", "status": "for_sale", "same_item": "exact",
                          "market": "seller_in_country" if p["site"] == "shop2.example.at" else "unknown"}
                for p in pages}
    job = _goal_job(session, judge)
    job.search_shops("tavily", 1, {})
    seen = job.search_shops("openrouter", 1, {})
    sites = [o["site"] for o in job.shop["r1"]["offers"]]
    assert sites[0] == "shop2.example.at" and sorted(sites) == ["shop1.example.de", "shop2.example.at",
                                                                "shop3.example.com"]  # nothing lost, no duplicate
    assert seen["offers_for_this_result"] == {"shown": 3, "exact_issue": 0, "serving_profile_country": 1,
                                              "page_not_checked": 0}
    # A new run (another click later) starts its own list.
    job2 = _goal_job(Session(tavily_pages(("Ukraine 10 Hryven 2011 banknote",
                                            "https://shop4.example.de/products/ua-10-2011", ""))), judge)
    job2.shop = {"r1": dict(job.shop["r1"])}
    job2.search_shops("tavily", 1, {"language": "english"})
    assert [o["site"] for o in job2.shop["r1"]["offers"]] == ["shop4.example.de"]


# The semantic check's verdicts are reused only for the same judging inputs (the pages are reused always).
def test_cached_verdicts_are_not_reused_for_another_design_but_are_for_the_same():
    other_design = dataclasses.replace(ENTRY_2006, design=("Portrait of Taras Shevchenko",))
    same_design = dataclasses.replace(ENTRY_2006)
    calls = []

    def judge(item, pages):
        calls.append(item["design"])
        return {p["id"]: {"page": "single_offer", "status": "for_sale", "same_item": "exact"} for p in pages}
    items = {1: goal_agent.GoalItem(1, "r1", "possible", ENTRY_2006),
             2: goal_agent.GoalItem(2, "r2", "possible", other_design),
             3: goal_agent.GoalItem(3, "r3", "possible", same_design)}
    session = Session(tavily_pages(YEAR_PAGES[1]))
    job = _goal_job(session, judge, items, {"type": "new_list"})
    job.search_shops("tavily", 1, {})
    second = job.search_shops("tavily", 2, {})
    third = job.search_shops("tavily", 3, {})
    assert len(session.calls) == 1  # one provider request: the pages are reused
    assert second["semantic_check"] == "used" and calls[1] == "Portrait of Taras Shevchenko"
    assert third["semantic_check"] == "reused" and len(calls) == 2


# Two pages of one marketplace: the local seller's is kept, by the same key as the final order.
def test_the_local_listing_of_a_marketplace_wins_over_an_unknown_one():
    pages = [("Ukraine 10 Hryven 2013 banknote", "https://market.example.com/products/ua-10-2013-a", "4,00 €"),
             ("Ukraine 10 Hryven 2013 banknote UNC", "https://market.example.com/products/ua-10-2013-b", "4,00 €")]

    def judge(item, found):
        return {p["id"]: {"page": "single_offer", "status": "for_sale", "same_item": "exact",
                          "market": "seller_in_country" if p["title"].endswith("UNC") else "unknown"} for p in found}
    attempt = offers.assess("tavily", pages, ENTRY_2006, GERMANY, judge)
    [offer] = attempt.offers
    assert offer.url.endswith("-b") and offer.market == "local"


# The semantic check unavailable: our title evidence is shown, never as the exact, checked offer.
def test_without_the_semantic_check_offers_say_what_is_not_confirmed():
    def down(item, pages):
        raise RuntimeError("model down")
    job = _goal_job(Session(tavily_pages(YEAR_PAGES[1])), down)
    seen = job.search_shops("tavily", 1, {})
    [offer] = job.shop["r1"]["offers"]
    assert seen["semantic_check"] == "unavailable"
    assert offer["fit"] == "same_type" and offer["checked"] is False and offer["market"] == "unknown"
    [message] = job.customer_messages()
    assert replies.OFFERS_NOT_CHECKED in message["text"] and replies.OFFERS_SAME_TYPE in message["text"]


# Requests of other chats at the same time are never charged to this run or this customer.
def test_concurrent_searches_are_each_charged_their_own_request():
    both_sent = threading.Barrier(2, timeout=5)

    class Concurrent:
        def post(self, url, json=None, headers=None, timeout=None):
            both_sent.wait()  # both requests counted before either returns: the old counter delta read 2
            return tavily_pages(YEAR_PAGES[1])

    class Allowance:
        def __init__(self):
            self.added = []

        def check(self, user_id):
            return None

        def add(self, user_id, n):
            self.added.append((user_id, n))

        def reserve(self, user_id, n):
            self.added.append((user_id, n))

        def release(self, user_id, n):
            self.added.append((user_id, -n))
    shared = offers.OfferSearch("t", "", "", "", session=Concurrent())  # one client for every chat, as in production
    allowance = Allowance()
    jobs = [_goal_job(None, None) for _ in range(2)]
    for n, job in enumerate(jobs):
        job.offer_search, job.allowance, job.user_id = shared, allowance, f"user-{n}"
    threads = [threading.Thread(target=job.search_shops, args=("tavily", 1, {})) for job in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [job.shop_requests for job in jobs] == [1, 1] and shared.requests == 2
    assert sorted(allowance.added) == [("user-0", 1), ("user-1", 1)]


# --- Shopping: repeated goals runs and judged pages ---------------------------------------------------------------
from app.services.quota import InMemoryModelAllowance  # noqa: E402

ONE_YEAR = dataclasses.replace(MAZEPA, years="2013")  # our identification with one year
SHOP_DE = ("Ukraine 10 Hryven 2013 banknote", "https://shop.example.de/products/ua-10-2013", "4,90 €")
SHOP_CZ = ("Ukraine 10 Hryven 2013 bankovka", "https://shop.example.cz/products/ua-10-2013", "120 Kč")


def judge_exact(item, pages):
    return {p["id"]: {"page": "single_offer", "status": "for_sale", "same_item": "exact",
                      "market": "seller_in_country"} for p in pages}


def _next_run(earlier, session, country, items=None, memory=None):
    """Another goals run of the same chat (the chat's saved shop state; short-term memory only if given)."""
    job = _goal_job(session, judge_exact, items or {1: goal_agent.GoalItem(1, "r1", "possible", ONE_YEAR)})
    job.country = country
    if earlier is not None:
        job.shop, job.searched = json.loads(json.dumps(earlier.shop)), list(earlier.searched)
    if memory is not None:
        job.remember, job.recall = memory.__setitem__, memory.get
    return job


# The kept offers belong to one shopping country.
def test_back_to_the_first_country_never_shows_the_other_countrys_offers():
    germany = _next_run(None, Session(tavily_pages(SHOP_DE)), "DE")
    germany.search_shops("tavily", 1, {})
    czechia = _next_run(germany, Session(tavily_pages(SHOP_CZ)), "CZ")
    czechia.search_shops("tavily", 1, {})
    assert [o["site"] for o in czechia.shop["r1"]["offers"]] == ["shop.example.cz"]
    again = Session(tavily_pages(SHOP_DE))
    back = _next_run(czechia, again, "DE")  # the German pages are no longer in short-term memory
    seen = back.search_shops("tavily", 1, {})
    assert seen["outcome"] == "relevant_offers_found" and len(again.calls) == 1  # a new German search
    assert back.shop["r1"]["country"] == "Germany"
    assert [o["site"] for o in back.shop["r1"]["offers"]] == ["shop.example.de"]
    # The same, with the German pages still in short-term memory: checked again on them, no request.
    memory = {}
    germany = _next_run(None, Session(tavily_pages(SHOP_DE)), "DE", memory=memory)
    germany.search_shops("tavily", 1, {})
    czechia = _next_run(germany, Session(tavily_pages(SHOP_CZ)), "CZ", memory=memory)
    czechia.search_shops("tavily", 1, {})
    none_sent = Session()
    back = _next_run(czechia, none_sent, "DE", memory=memory)
    back.search_shops("tavily", 1, {})
    assert none_sent.calls == [] and [o["site"] for o in back.shop["r1"]["offers"]] == ["shop.example.de"]


# After the pages expired, the kept offers' semantic findings count only for the same judging inputs.
def test_kept_offers_are_not_trusted_for_another_design_after_the_pages_expired():
    items = {1: goal_agent.GoalItem(1, "r1", "possible", ONE_YEAR),
             2: goal_agent.GoalItem(2, "r2", "possible",
                                    dataclasses.replace(ONE_YEAR, design=("Portrait of Taras Shevchenko",))),
             3: goal_agent.GoalItem(3, "r3", "possible", dataclasses.replace(ONE_YEAR))}
    first = _next_run(None, Session(tavily_pages(SHOP_DE)), "DE", items)
    first.search_shops("tavily", 1, {})
    assert (first.shop["r1"]["offers"][0]["fit"], first.shop["r1"]["offers"][0]["checked"]) == ("exact_issue", True)
    later = _next_run(first, Session(), "DE", items)  # no short-term memory: only the kept offers
    later.search_shops("tavily", 2, {})
    [other] = later.shop["r2"]["offers"]
    assert (other["fit"], other["checked"], other["market"]) == ("same_type", False, "unknown")
    later.search_shops("tavily", 3, {})
    [same] = later.shop["r3"]["offers"]
    assert (same["fit"], same["checked"], same["market"]) == ("exact_issue", True, "local")


# Two searches of the SAME customer at once, one search left today: one request, one refusal.
def test_two_searches_of_one_customer_cannot_both_take_the_last_one():
    inside, go_on = threading.Event(), threading.Event()

    class FirstWaits:
        calls = []

        def post(self, url, json=None, headers=None, timeout=None):
            self.calls.append(url)
            if len(self.calls) == 1:
                inside.set()  # the first search is sending its request ...
                go_on.wait(5)
            return tavily_pages(SHOP_DE)
    allowance = InMemoryModelAllowance(1, provider="shop_search")  # the last request of the day
    shared = offers.OfferSearch("t", "", "", "", session=FirstWaits())
    jobs = [_goal_job(None, judge_exact), _goal_job(None, judge_exact)]
    for job in jobs:
        job.offer_search, job.allowance, job.user_id = shared, allowance, "same-customer"
    first = threading.Thread(target=jobs[0].search_shops, args=("tavily", 1, {}))
    first.start()
    assert inside.wait(5)
    second = jobs[1].search_shops("tavily", 1, {})  # ... while the second asks (before, both passed the check)
    go_on.set()
    first.join()
    assert second["outcome"] == "daily_limit_reached" and FirstWaits.calls == ["https://api.tavily.com/search"]
    assert [job.shop_requests for job in jobs] == [1, 0]
    try:
        allowance.reserve("same-customer")
        raise AssertionError("over the limit")
    except Exception as refused:
        assert type(refused).__name__ == "QuotaRefused"


def test_a_reserved_search_that_was_not_sent_is_given_back():
    allowance = InMemoryModelAllowance(1, provider="shop_search")
    job = _goal_job(None, judge_exact)
    job.offer_search, job.allowance = offers.OfferSearch("", "", "", ""), allowance  # nothing configured
    assert job.search_shops("tavily", 1, {})["outcome"] == "provider_unavailable" and job.shop_requests == 0
    allowance.reserve(job.user_id)  # still today's one search left


# The exact issue only where it is established; compatible years stay "variant not confirmed".
def test_the_exact_issue_needs_one_year_or_the_catalogue_number():
    def judged(facts, title, same):
        attempt = offers.assess("tavily", [(title, "https://shop.example.de/products/x", "")], facts, GERMANY,
                                judge_says(**{"shop.example.de": same}))
        return attempt.candidates[0].fit
    assert judged(ENTRY_2006, "Ukraine 10 Hryven 2013 banknote", "same_type") == "same_type"  # a year in the range
    assert judged(ENTRY_2006, "Ukraine 10 Hryven 2013 banknote", "exact") == "same_type"  # a range: compatible
    assert judged(ONE_YEAR, "Ukraine 10 Hryven 2013 banknote", "exact") == "exact_issue"  # our one year
    assert judged(ONE_YEAR, "Ukraine 10 Hryven 2013 banknote", "same_type") == "same_type"  # never promoted
    numbered = dataclasses.replace(ENTRY_2006, number="P#119A")
    assert judged(numbered, "Ukraine 10 Hryven 2013 P-119A banknote", "same_type") == "exact_issue"  # its number
