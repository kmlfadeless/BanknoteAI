"""A historical issuer named on the note, Commons files of another issuer, and the after-reply picture searches in
the usage (scenario: a 1923 note with the RSFSR's arms, read as "Soviet Union", must not be searched under the
Soviet Union only and shown with another republic's 25 rubles of 1923). Synthetic readings and file names only."""

from __future__ import annotations

import pytest

from app.agent import countries, lookup, pictures, vision
from app.agent.schemas import CatalogIds, ItemDetails, Picture, ResultRef, SearchCriteria
from app.agent.vision import PhotoReading
from app.services import enrichment
from tests.test_photos import photo, upload_step


def reading(country, year, features=(), inscriptions=(), value="25 rubles", currency="ruble"):
    return PhotoReading(shows_item=True, kind="banknote", side="obverse", country=country, denomination=value,
                        currency=currency, year_from=year, features=list(features), inscriptions=list(inscriptions),
                        confidence="high")


RSFSR_ARMS = reading("Soviet Union", 1923, ["Coat of arms of the RSFSR", "ornamental frame"],
                     ["ГОСУДАРСТВЕННЫЙ ДЕНЕЖНЫЙ ЗНАК", "1923"])


@pytest.mark.parametrize("one, issuer", [
    (RSFSR_ARMS, "Russian SFSR"),  # the arms name a predecessor that existed in 1923
    (reading("Ukraine", 1918, inscriptions=["Українська народна республіка"], value="100 hryven",
             currency="hryvnia"), "Ukrainian People's Republic"),  # printed in the note's own language
    (reading("Soviet Union", None, ["Coat of arms of the RSFSR"]), "Soviet Union"),  # no year: no related issuer
    (reading("Soviet Union", 1961, ["Coat of arms of the RSFSR"]), "Soviet Union"),  # it no longer existed
    (reading("Soviet Union", 1923, ["arms of the RSFSR", "arms of the USSR"]), "Soviet Union"),  # names its own too
    (reading("Ukraine", 2013, ["coat of arms of Ukraine"], ["УКРАЇНА"], "10 hryven", "hryvnia"), "Ukraine"),
    (reading("Transnistria", 2000, ["portrait of Suvorov"], ["ПРИДНЕСТРОВЬЕ"], "10 rubles"), "Transnistria"),
])
def test_a_related_issuer_the_note_itself_shows_is_its_country(one, issuer):
    assert vision.issuer([one]) == issuer
    assert vision.criteria_update([[one]]).place == issuer
    assert vision.identification([one]).country == issuer


def test_the_one_automatic_search_asks_the_issuer_the_note_shows_and_keeps_its_predecessor_observed():
    hypothesis = vision.identification([RSFSR_ARMS])
    place = countries.find_places(vision.criteria_update([[RSFSR_ARMS]]).place, 1923, 1923)
    criteria = SearchCriteria(countries=place.countries, related_countries=place.related, year_from=1923,
                              year_to=1923)
    assert criteria.countries == ["rsfsr"] and "soviet_union" in criteria.related_countries
    plans = lookup.plan_searches("banknote", [hypothesis], criteria,
                                 lambda text, a, b: countries.find_places(text, a, b).countries, [])
    assert (plans[0].method, plans[0].codes) == (lookup.BY_COUNTRY, ["rsfsr"])
    assert all(set(p.codes) <= {"rsfsr", "soviet_union"} for p in plans)  # no fan-out to every related country


def test_through_the_chat_one_catalog_request_under_the_shown_issuer(chat):
    upload_step(chat, red=RSFSR_ARMS)
    chat.service.submit_photos("user-1", chat.id, [photo("red")])
    state = chat.state()
    assert state["criteria"]["countries"] == ["rsfsr"] and "soviet_union" in state["criteria"]["related_countries"]
    assert state["identifications"][0]["country"] == "Russian SFSR"
    assert state["search_plans"][0]["codes"] == ["rsfsr"] and len(state["plans_done"]) == 1


def picture(file):
    return Picture(file=f"File:{file}", image=f"https://upload.wikimedia.org/{file}",
                   page=f"https://commons.wikimedia.org/wiki/File:{file}")


def claim(country, value="25 rubles", currency="ruble", years="1923", title="25 Rubles 1923"):
    return ItemDetails(id="x", kind="banknote", title=title, country=country, years=years, denomination=value,
                       currency=currency, short_description="", obverse="", reverse="", catalog_ids=CatalogIds())


ANOTHER_REPUBLIC = "25 Rubles - Khorezm People's Soviet Republic (1923) 02.jpg"


@pytest.mark.parametrize("item, file", [
    (claim("Soviet Union"), ANOTHER_REPUBLIC),  # "Soviet" alone named our issuer
    (claim("Russian SFSR"), ANOTHER_REPUBLIC),
    (claim("Yugoslavia", "100 dinara", "dinar", "1934", "100 Dinara 1934"), "100 Dinara Zembla Kingdom 1934.jpg"),
    (claim("Ukraine", "50 karbovantsiv", "karbovanets", "1919", "50 Karbovantsiv 1919"),
     "50 Karbovantsiv Halychyna Socialist Republic 1919 obverse.jpg"),
])
def test_a_file_of_a_state_we_do_not_know_is_another_issuers_even_with_value_currency_and_year(item, file):
    assert pictures.fitting(item, [picture(file)]) == []


@pytest.mark.parametrize("item, file", [
    (claim("Russian SFSR"), "25roubles1923a.jpg"),  # "roubles": a spelling of the ruble
    (claim("Soviet Union"), "25roubles1923a.jpg"),  # no issuer named: kept, as unverified as before
    (claim("Russian SFSR"), "25 Rubles Russian Socialist Federative Soviet Republic 1923.jpg"),
    (claim("Central African Republic", "500 francs", "franc", "1980", "500 Francs 1980"),
     "500 Francs Central African Republic 1980.jpg"),
    (claim("Ukraine", "10 hryven", "hryvnia", "2013", "10 Hryven 2013"), "10 Hryven 2013 National Bank front.jpg"),
])
def test_files_naming_no_other_state_still_fit(item, file):
    assert pictures.fitting(item, [picture(file)]) != []


def test_unknown_states_reads_only_the_states_own_name():
    assert pictures.unknown_states(ANOTHER_REPUBLIC) == ["Khorezm"]
    assert pictures.unknown_states("Ukrainian People's Republic 10 karbovantsiv") == []
    assert pictures.unknown_states("Bank of the Republic 5 pesos") == []  # no own name
    assert pictures.unknown_states("Freedonia Republic 5 dollars", own_country="Freedonia") == []  # ours


def test_an_ai_suggestion_shows_the_fitting_file_and_never_the_other_republics():
    ref = ResultRef(id="r1", number=1, numista_id="", kind="banknote", found_by="AI suggestion", source="ai",
                    identification=vision.identification([RSFSR_ARMS]))
    found = [picture(ANOTHER_REPUBLIC), picture("25roubles1923a.jpg")]
    kept, verdict, gone = enrichment._match(None, "chat", ref, found)
    assert [p.file for p in kept] == ["File:25roubles1923a.jpg"] and kept[0].check == "unverified"
    nothing, _, _ = enrichment._match(None, "chat", ref, [picture(ANOTHER_REPUBLIC)])
    assert nothing == []  # no image rather than a misleading one


def test_picture_searches_after_the_reply_are_in_the_chats_usage(chat):
    from tests.test_graph import LIST

    chat.graph_deps.lazy_pictures = True
    chat.service.deps = chat.graph_deps
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    before = chat.service.usage.total(chat.id)
    assert before["picture_queries"] == 0
    chat.service.enrich_pictures("user-1", chat.id, chat.state()["published_revision"])
    after = chat.service.usage.total(chat.id)
    assert after["picture_queries"] > 0 and after["messages"] == before["messages"]  # no extra message
    assert after["model_calls"] == before["model_calls"]
    assert chat.service.developer_log(chat.id)["usage"]["picture_queries"] == after["picture_queries"]


# --- The photo reader's own country: kept for "One more search", never the automatic request ---------------------
def test_the_readers_country_is_the_next_plan_and_never_the_automatic_one():
    from app.agent.search_agent import SearchJob
    from app.tools.registry import ToolRefused
    from tests.test_inferred_evidence import CountingCatalog

    hypothesis = vision.identification([RSFSR_ARMS])
    assert (hypothesis.country, hypothesis.country_read) == ("Russian SFSR", "Soviet Union")
    assert "country_read" not in hypothesis.model_json_schema()["properties"]  # never asked of the model
    place = countries.find_places("Russian SFSR", 1923, 1923)
    criteria = SearchCriteria(countries=place.countries, related_countries=place.related, year_from=1923,
                              year_to=1923, denomination="25 rubles")
    resolve = lambda text, a, b: countries.find_places(text, a, b).countries  # noqa: E731
    plans = lookup.plan_searches("banknote", [hypothesis], criteria, resolve, [])
    pages = [(p.codes, p.fallback) for p in plans if p.method == lookup.BY_COUNTRY]
    assert pages == [(["rsfsr"], False), (["soviet_union"], True)]  # one fallback, no other related country
    assert len({p.key() for p in plans}) == len(plans)
    observed = {*criteria.countries, *criteria.related_countries}
    job = SearchJob(CountingCatalog(), None, "banknote", [hypothesis], criteria, plans, [], observed_countries=observed)
    assert job.first_option() == 0 and "not_now" in job.options()[1]
    with pytest.raises(ToolRefused):  # the turn's automatic request cannot take the fallback
        job.run_option(1)
    more = SearchJob(CountingCatalog(), None, "banknote", [hypothesis], criteria, plans, [],
                     observed_countries=observed, automatic=False)
    more.run_option(1)  # the customer's "One more search" may
    assert more.catalog.calls == [("browse", "25")]


def test_no_fallback_when_the_reader_and_the_item_agree():
    hypothesis = vision.identification([reading("Ukraine", 2013, ["coat of arms of Ukraine"], value="10 hryven",
                                                currency="hryvnia")])
    assert hypothesis.country_read is None
    plans = lookup.plan_searches("banknote", [hypothesis], SearchCriteria(countries=["ua"]), lambda *_: ["ua"], [])
    assert not any(p.fallback for p in plans)


def test_through_the_chat_one_more_search_asks_the_readers_country(chat):
    upload_step(chat, red=RSFSR_ARMS)
    chat.service.submit_photos("user-1", chat.id, [photo("red")])
    plans = chat.state()["search_plans"]
    assert [p["codes"] for p in plans if p["method"] == lookup.BY_COUNTRY] == [["rsfsr"], ["soviet_union"]]
    assert chat.state()["plans_done"] == [0]
    chat.service.more_search("user-1", chat.id)
    done = chat.state()["plans_done"]
    assert len(done) == 2 and plans[done[1]]["codes"] == ["soviet_union"]


def test_an_inferred_number_does_not_pick_an_ai_suggestions_picture():
    guessed = vision.identification([RSFSR_ARMS.model_copy(update={"pick": "P-182"})])
    ref = ResultRef(id="r1", number=1, numista_id="", kind="banknote", found_by="AI suggestion", source="ai",
                    identification=guessed)
    other_value = picture("P-182 10 Rubles 1923.jpg")  # names the guessed number, but another face value
    fitting = picture("25 Rubles 1923 P-159a.jpg")  # another number, but the value, year and currency fit
    kept, _, _ = enrichment._match(None, "chat", ref, [other_value, fitting])
    assert [p.file for p in kept] == ["File:25 Rubles 1923 P-159a.jpg"]
