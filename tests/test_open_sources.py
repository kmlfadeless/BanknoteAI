"""The fallback open-licence sources after Wikimedia Commons (app/integrations/open_sources.py) and their cascade
(app/services/enrichment.py): Smithsonian Open Access, Europeana, Openverse. Mocked HTTP and fake sources only: no
network, no key, no Numista."""

import json
import logging

import pytest
import requests

from app.agent.schemas import OpenSourceFact, Picture, ResultRef
from app.integrations.open_sources import (EuropeanaSource, OpenFind, OpenversePictures, SmithsonianSource,
                                           configured_sources)
from tests.test_chats import client, describe  # noqa: F401 (client: a fixture)
from tests.test_graph import CATALOG_ONLY
from tests.test_pictures import DEMO_FILES


# --- A fake HTTP session ---------------------------------------------------------------------------------------------
class Session:
    """Answers each request with the next scripted answer (a dict, an HTTP status, or an exception)."""

    def __init__(self, *answers):
        self.answers, self.gets, self.posts = list(answers), [], []

    def get(self, url, params=None, headers=None, timeout=None):
        self.gets.append({"url": url, "params": params or {}, "headers": headers or {}, "timeout": timeout})
        return self._answer()

    def post(self, url, data=None, timeout=None):
        self.posts.append({"url": url, "data": data or {}, "timeout": timeout})
        return self._answer()

    def _answer(self):
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer

        class Response:
            status_code = answer if isinstance(answer, int) else 200

            def raise_for_status(self):
                if isinstance(answer, int) and answer >= 400:
                    raise requests.HTTPError(f"{answer}", response=self)

            def json(self):
                return answer
        return Response()


def si_row(title="Demo Republic 50 dollars 2010", media_access="CC0", link="record_link"):
    """A row as the verified Smithsonian Open Access v1.0 schema has it (19 Dec 2026)."""
    return {"id": "edanmdm-nmah_1", "title": title, "content": {
        "descriptiveNonRepeating": {
            link: "https://collections.si.edu/search/detail/edanmdm:nmah_1",
            "data_source": "National Museum of American History",
            "online_media": {"media": [{"thumbnail": "https://ids.si.edu/ids/thumb/1",
                                        "content": "https://ids.si.edu/ids/full/1",
                                        "usage": {"access": media_access}}]}},
        "freetext": {"date": [{"label": "Date", "content": "2010"}],
                     "physicalDescription": [{"label": "Physical Description", "content": "cotton paper"},
                                             {"label": "Measurements", "content": "151 x 76 mm"}],
                     "notes": [{"label": "General", "content": "A note of the demo series."}],
                     "place": [{"label": "Place", "content": "Demo Republic"}]},
        "indexedStructured": {"date": ["2010s"], "place": ["Demo Republic"], "object_type": ["Paper Money"],
                              "name": ["Demo Bank"]}}}


def si(*rows):
    return {"status": 200, "response": {"rows": list(rows), "rowCount": len(rows)}}


def eu_item(title="Demo Republic 50 dollars 2010", rights="http://creativecommons.org/licenses/by-sa/4.0/",
            record="/2048/demo_50", creator=True):
    """An item as the verified Europeana Search API v2 schema has it (profile=rich, 19 Dec 2026)."""
    return {"id": record, "title": [title], "edmPreview": ["https://api.europeana.eu/thumbnail/v2/url.json?x=1"],
            "edmIsShownBy": ["https://museum.example/full.jpg"], "edmIsShownAt": ["https://museum.example/item/1"],
            "rights": [rights], "edmDataProvider": ["Demo Museum"], "country": ["Demo Republic"],
            "year": ["2010"], "dcDescription": ["From Europeana."],
            **({"dcCreator": ["A. Engraver"]} if creator else {}),
            "link": f"https://api.europeana.eu/record/v2{record}.json?wskey=SECRET-KEY-123",
            "guid": f"https://www.europeana.eu/item{record}?utm_source=api&wskey=SECRET-KEY-123"}


# --- Smithsonian Open Access ----------------------------------------------------------------------------------------
def test_smithsonian_numismatic_collection_first_then_all_of_the_smithsonian():
    session = Session(si(), si(si_row(), si_row(title="Other", media_access="Usage conditions apply")))
    source = SmithsonianSource("SI-KEY-123456", session=session)
    [found] = source.search("Demo Republic banknote 2010")
    first, second = (g["params"] for g in session.gets)
    assert "unit_code:NMAH" in first["q"] and "unit_code" not in second["q"]  # nothing in the NNC: all units
    assert first["api_key"] == "SI-KEY-123456" and "online_media_type:Images" in first["q"]
    assert all(g["timeout"] <= 8 for g in session.gets)
    assert (found.picture.source, found.picture.licence, found.picture.image, found.picture.page) == (
        "smithsonian", "CC0", "https://ids.si.edu/ids/thumb/1",
        "https://collections.si.edu/search/detail/edanmdm:nmah_1")
    facts = found.facts
    assert (facts.source, facts.years, facts.material, facts.dimensions, facts.notes) == (
        "Smithsonian", "2010", "cotton paper", "151 x 76 mm", "A note of the demo series.")
    assert source.status("Demo Republic banknote 2010") == {"hits": 2, "records": 1}
    source.search("demo republic BANKNOTE 2010")
    assert len(session.gets) == 2  # cached for a day
    assert source.status("demo republic banknote 2010")["cached"] is True


def test_smithsonian_keeps_only_cc0_pictures_and_reads_the_guid_without_a_record_link():
    marked = si_row()
    marked["content"]["descriptiveNonRepeating"]["metadata_usage"] = {"access": "Usage conditions apply"}
    session = Session(si(marked, si_row(media_access="Usage conditions apply"), si_row(link="guid")))
    [found] = SmithsonianSource("k", session=session).search("q")
    assert found.picture.page == "https://collections.si.edu/search/detail/edanmdm:nmah_1"


# --- Europeana ------------------------------------------------------------------------------------------------------
def test_europeana_open_pictures_with_their_licence_and_a_public_page_never_the_keyed_link():
    session = Session({"success": True, "items": [
        eu_item(), eu_item(rights="http://rightsstatements.org/vocab/InC/1.0/", record="/2048/closed"),
        eu_item(record="javascript:alert(1)")]})
    [found] = EuropeanaSource("EU-KEY-123456", session=session).search("Demo Republic banknote")
    params = session.gets[0]["params"]
    assert params["wskey"] == "EU-KEY-123456" and params["reusability"] == "open" and params["media"] == "true"
    assert found.picture.page == "https://www.europeana.eu/item/2048/demo_50"
    assert params["profile"] == "rich"
    assert found.picture.licence == "CC BY-SA 4.0" and found.picture.author == "A. Engraver"
    assert found.facts.source == "Europeana" and found.facts.licence == "CC0" and found.facts.years == "2010"
    assert "SECRET-KEY-123" not in found.model_dump_json()  # the record's API link carries the key: never kept


def test_europeana_credits_the_providing_museum_without_a_creator():
    session = Session({"success": True, "totalResults": 1, "items": [eu_item(creator=False)]})
    source = EuropeanaSource("k", session=session)
    [found] = source.search("q")
    assert found.picture.author == "Demo Museum" and source.status("q") == {"hits": 1, "records": 1}


def test_a_link_that_is_not_a_web_link_never_reaches_a_page():
    row = si_row()
    row["content"]["descriptiveNonRepeating"]["record_link"] = "javascript:alert(1)"
    assert SmithsonianSource("k", session=Session(si(row))).search("q") == []


# --- Openverse -------------------------------------------------------------------------------------------------------
OV_RESULT = {"id": "1", "title": "Demo Republic 50 dollars 2010 obverse", "thumbnail": "https://api.openverse.org/t/1",
             "foreign_landing_url": "https://www.flickr.com/photos/1", "creator": "A. Collector", "license": "by",
             "license_version": "2.0", "url": "https://live.staticflickr.com/1.jpg"}


def test_openverse_gets_a_token_once_and_searches_with_it():
    session = Session({"access_token": "TOKEN-abc", "expires_in": 36000, "token_type": "Bearer"},
                      {"results": [OV_RESULT]}, {"results": []})
    openverse = OpenversePictures("client-id", "client-secret-123", session=session)
    [found] = openverse.search("Demo Republic banknote")
    openverse.search("another query")
    assert len(session.posts) == 1 and session.posts[0]["data"]["grant_type"] == "client_credentials"
    assert all(g["headers"] == {"Authorization": "Bearer TOKEN-abc"} for g in session.gets)
    assert session.gets[0]["params"]["license_type"] == "commercial,modification"
    assert found.facts is None and (found.picture.source, found.picture.licence, found.picture.side) == (
        "openverse", "CC BY 2.0", "obverse")


def test_openverse_searches_without_a_token_if_it_cannot_get_one():
    session = Session(401, {"results": [dict(OV_RESULT, license="cc0")]})
    [found] = OpenversePictures("id", "secret", session=session).search("q")
    assert session.gets[0]["headers"] == {} and found.picture.licence == "CC0"


# --- Failures: no finds, never a failed search, never a key in the log --------------------------------------------
@pytest.mark.parametrize("make", [
    lambda s: SmithsonianSource("SI-KEY-123456", session=s), lambda s: EuropeanaSource("EU-KEY-123456", session=s),
    lambda s: OpenversePictures("id", "OV-SECRET-123456", session=s)])
@pytest.mark.parametrize("failure", [429, requests.Timeout("https://x?api_key=SI-KEY-123456"),
                                     requests.ConnectionError("down"), "not json"])
def test_errors_and_rate_limits_give_no_finds_and_are_tried_again_later(make, failure, caplog):
    answers = [failure, failure, failure]
    if make(Session()).name == "openverse":
        answers = [{"access_token": "t", "expires_in": 3600}, failure, {"access_token": "t"}, failure]
    session = Session(*answers)
    source = make(session)
    with caplog.at_level(logging.WARNING):
        assert source.search("q") == []
    assert "KEY-123456" not in caplog.text and "SECRET" not in caplog.text
    gets = len(session.gets)
    source.search("q")
    assert len(session.gets) > gets  # an error is not cached


def test_a_source_exists_only_with_its_credentials_in_the_fixed_order():
    assert configured_sources({}) == []
    assert configured_sources({"OPENVERSE_CLIENT_ID": "id"}) == []  # both Openverse credentials are needed
    every = configured_sources({"OPENVERSE_CLIENT_ID": "i", "OPENVERSE_CLIENT_SECRET": "s",
                                "EUROPEANA_API_KEY": "e", "SMITHSONIAN_API_KEY": "s"})
    assert [s.name for s in every] == ["smithsonian", "europeana", "openverse"]


def test_the_new_credentials_are_redacted_from_logs(monkeypatch):
    from app.services.redaction import redact
    for name in ("SMITHSONIAN_API_KEY", "EUROPEANA_API_KEY", "OPENVERSE_CLIENT_SECRET"):
        monkeypatch.setenv(name, f"{name}-value-0123456789")
        assert f"{name}-value-0123456789" not in redact(f"failed with {name}-value-0123456789")


# --- The cascade (fake sources, the demo catalog) ---------------------------------------------------------------
class FakeSource:
    def __init__(self, name, finds, has_facts=True):
        self.name, self.has_facts, self.finds, self.queries = name, has_facts, finds, []

    def search(self, query):
        self.queries.append(query)
        return list(self.finds)


def find(source, title, side="", **facts):
    picture = Picture(file=title, image=f"https://{source}.example/{title.replace(' ', '_')}_{side}.jpg",
                      page=f"https://{source}.example/record/{title.replace(' ', '_')}", author="Museum",
                      licence="CC0", side=side, source=source)
    fact = OpenSourceFact(source={"smithsonian": "Smithsonian", "europeana": "Europeana"}[source],
                          url=picture.page, title=title, **facts) if facts else None
    return OpenFind(picture=picture, facts=fact)


def results(chat):
    return {r["numista_id"]: ResultRef(**r) for r in chat.state()["results"]}


ALL_FACTS = {"years": "2010", "material": "cotton paper", "dimensions": "151 x 76 mm", "notes": "Smithsonian's note"}


def cascade_chat(chat):
    """Commons has the 20 dollars; Smithsonian has the 50 (every fact) and the 20 (years only); Europeana has all
    three; Openverse has the 10."""
    chat.pictures.files = DEMO_FILES
    smithsonian = FakeSource("smithsonian", [
        find("smithsonian", "Demo Republic 50 dollars 2010", **ALL_FACTS),
        find("smithsonian", "Demo Republic 20 dollars 2003", years="2003")])
    europeana = FakeSource("europeana", [
        find("europeana", "Demo Republic 50 dollars 2010", years="2009", material="polymer?", notes="Europeana's"),
        find("europeana", "Demo Republic 20 dollars 2003", years="2004", material="paper", dimensions="145 mm"),
        find("europeana", "Demo Republic 10 dollars 2001", years="2001")])
    openverse = FakeSource("openverse", [find("openverse", "Demo Republic 10 dollars 2005")], has_facts=False)
    chat.graph_deps.open_sources = [smithsonian, europeana, openverse]
    describe(chat)
    return smithsonian, europeana, openverse


def test_both_museums_are_always_asked_and_pictures_keep_their_priority(chat):
    smithsonian, europeana, openverse = cascade_chat(chat)
    by_id = results(chat)
    # Commons supplied the 20's pictures and Smithsonian every fact of the 50: both museums were asked all the same.
    assert smithsonian.queries and europeana.queries
    assert {p.source for p in by_id["N#D2"].pictures} == {""}  # Commons' pictures are never replaced
    assert {p.source for p in by_id["N#D3"].pictures} == {"smithsonian"}  # then the first source that fits
    assert {p.source for p in by_id["N#D1"].pictures} == {"europeana"}
    assert openverse.queries == []  # every item had a picture before Openverse: never asked
    for numista_id in ("N#D2", "N#D3"):  # a link to each museum's record, also where nothing was missing
        assert [(f.source, f.url.split("/")[2]) for f in by_id[numista_id].open_sources] == [
            ("Smithsonian", "smithsonian.example"), ("Europeana", "europeana.example")]
    fifty = by_id["N#D3"].open_sources
    assert fifty[0].model_dump(include=set(ALL_FACTS)) == ALL_FACTS  # Smithsonian's facts stay
    assert fifty[1].missing() == set(ALL_FACTS)  # Europeana: only its link, nothing was missing
    twenty = by_id["N#D2"].open_sources
    assert twenty[0].years == "2003" and (twenty[1].years, twenty[1].material, twenty[1].dimensions) == (
        "", "paper", "145 mm")  # Europeana fills only what Smithsonian lacked, never its years
    report = chat.state()["picture_search"]["sources"]
    assert report["smithsonian"]["linked"] == 2 and report["europeana"]["linked"] == 3
    assert report["openverse"] == {"skipped": "every item has a picture"}


def test_the_numista_and_museum_links_are_shown_together(chat, client):
    cascade_chat(chat)
    items = {i["numista_id"]: i for i in chat.service.view(chat.id)["messages"][-1]["picker"]["items"]}
    twenty = items["N#D2"]
    # The demo catalog has no web links: its source line is "Numista · N#D2" (a link with the real catalog).
    assert twenty["numista_id"] == "N#D2" and [m["source"] for m in twenty["museum"]] == ["Smithsonian", "Europeana"]
    from langchain_core.messages import AIMessage

    from app.agent import render
    ref = results(chat)["N#D2"]  # the card layout (older saved chats) shows them too
    view = {"type": "cards", "refs": [ref.model_dump()], "footer": ""}
    [card] = render.card_view(AIMessage("", additional_kwargs={render.VIEW_KEY: view}), chat.memory, chat.id)["cards"]
    assert card["numista_id"] == "N#D2" and [m["url"] for m in card["museum"]] == [m["url"] for m in twenty["museum"]]
    chat.service.mark_mine("user-1", chat.id, twenty["number"])
    page = client.get("/found").get_data(as_text=True)
    assert "Numista · N#D2" in page and all(m["url"] in page for m in twenty["museum"])


def test_openverse_is_the_last_resort_and_gives_pictures_only(chat):
    chat.pictures.files = []
    openverse = FakeSource("openverse", [find("openverse", "Demo Republic 20 dollars 2003 obverse", side="obverse")],
                           has_facts=False)
    empty = FakeSource("smithsonian", [])
    chat.graph_deps.open_sources = [empty, FakeSource("europeana", []), openverse]
    describe(chat)
    by_id = results(chat)
    assert empty.queries and openverse.queries  # nothing anywhere before: asked in order
    assert [p.source for p in by_id["N#D2"].pictures] == ["openverse"] and by_id["N#D2"].open_sources == []


def test_a_rejected_picture_brings_neither_the_picture_nor_its_museum_facts(chat):
    chat.pictures.files = []
    chat.graph_deps.open_sources = [FakeSource("smithsonian", [
        find("smithsonian", "Demo Republic 20 dollars 2003", years="2003", material="paper")])]
    chat.graph_deps.pictures_check = lambda found, numista: ([], f"0 of {len(found)} look alike")
    describe(chat)
    two = results(chat)["N#D2"]
    assert two.pictures == [] and two.open_sources == []
    assert chat.state()["picture_search"]["sources"]["smithsonian"]["rejected"] == 1


def test_switched_off_nothing_is_asked(chat):
    from app.services.enrichment import attach_pictures

    source = FakeSource("smithsonian", [find("smithsonian", "Demo Republic 20 dollars 2003", years="2003")])
    chat.graph_deps.open_sources = [source]
    describe(chat)
    asked = list(source.queries)
    update = attach_pictures(chat.graph_deps, chat.state(), chat.id, frozenset())  # local-only: the switch is off
    assert update == {"picture_search": {"skipped": "switched off"}} and source.queries == asked


def test_the_fallback_searches_stay_within_the_turn_budget(chat):
    from app.services import budget
    from app.services.enrichment import attach_pictures

    chat.pictures.files = []
    describe(chat)  # no fallback source yet
    sources = [FakeSource("smithsonian", []), FakeSource("europeana", []), FakeSource("openverse", [], False)]
    chat.graph_deps.open_sources = sources
    with budget.opened(budget.TurnBudget(budget.BudgetLimits(open_source_queries=3), user_id="user-1")):
        update = attach_pictures(chat.graph_deps, chat.state(), chat.id, frozenset({"find_pictures"}))
    assert sum(len(s.queries) for s in sources) <= 3 and len(sources[0].queries) <= 2
    assert update["picture_search"]["sources"]["openverse"] == {"skipped": "budget"}


# --- Saved with the result: Found keeps the museum records; Numista's data stays transient -------------------------
def test_found_keeps_open_pictures_and_museum_records_but_no_numista_data(chat, client):
    chat.pictures.files = []
    chat.graph_deps.open_sources = [FakeSource("smithsonian", [
        find("smithsonian", "Demo Republic 20 dollars 2003", years="2003", material="cotton paper",
             dimensions="146 x 73 mm")])]
    describe(chat)
    two = next(i for i in chat.service.view(chat.id)["messages"][-1]["picker"]["items"] if i["numista_id"] == "N#D2")
    assert two["credits"][0]["source"] == "Smithsonian Open Access"
    chat.service.mark_mine("user-1", chat.id, two["number"])
    [entry] = chat.service.found("user-1")
    [item] = entry.items
    assert [p.source for p in item.pictures] == ["smithsonian"]
    assert [(f.source, f.material, f.dimensions) for f in item.open_sources] == [
        ("Smithsonian", "cotton paper", "146 x 73 mm")]
    saved = json.dumps([r.model_dump(mode="json") for r in chat.store.of_chat(chat.id)])
    assert not any(text in saved for text in CATALOG_ONLY)  # the catalog's texts never reach the saved rows
    assert "145 x 72 mm" not in saved  # the catalog's own dimensions are never copied into the museum facts
    page = client.get("/found").get_data(as_text=True)
    assert "Smithsonian Open Access" in page and "Museum record" in page and "146 x 73 mm" in page
    chat.clock.now += 7200  # the short-term memory has expired: the open data stays
    [entry] = chat.service.found("user-1")
    assert entry.items[0].open_sources and entry.items[0].pictures


def test_the_lazy_enrichment_saves_the_museum_records_too(chat):
    from tests.test_graph import LIST

    chat.graph_deps.lazy_pictures = True
    chat.service.deps = chat.graph_deps
    chat.pictures.files = []
    chat.graph_deps.open_sources = [FakeSource("smithsonian", [
        find("smithsonian", "Demo Republic 20 dollars 2003", years="2003")])]
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    answer = chat.service.enrich_pictures("user-1", chat.id, chat.state()["published_revision"])
    number = results(chat)["N#D2"].number
    assert [m["source"] for m in answer["items"][number]["museum"]] == ["Smithsonian"]  # the page adds the link
    rows = {r.numista_id: r for r in chat.store.of_chat(chat.id)}
    assert [f.source for f in rows["N#D2"].open_sources] == ["Smithsonian"]
    assert [p.source for p in rows["N#D2"].pictures] == ["smithsonian"]


# --- Diagnostics: the developer log shows what each source did (never a key or a keyed URL) ----------------------
def test_an_error_is_recorded_by_its_kind_for_the_developer_log():
    source = SmithsonianSource("SI-KEY-123456", session=Session(429))
    assert source.search("q") == [] and source.status("q") == {"hits": 0, "records": 0, "error": "HTTP 429"}


class FailingSource(FakeSource):
    """A configured source that answered with an error (as an adapter reports it)."""

    def status(self, query):
        return {"hits": 0, "records": 0, "error": "Timeout"}


def test_the_picture_search_reports_each_source_and_the_developer_log_exports_it(chat):
    from app.agent import devlog

    chat.pictures.files = []
    smithsonian = FakeSource("smithsonian", [find("smithsonian", "Demo Republic 20 dollars 2003", years="2003")])
    smithsonian.status = lambda query: {"hits": 7, "records": 1}
    chat.graph_deps.open_sources = [smithsonian, FailingSource("europeana", []), FakeSource("openverse", [], False)]
    describe(chat)
    report = chat.state()["picture_search"]
    assert report["active"] == ["smithsonian", "europeana", "openverse"]
    asked = len(smithsonian.queries)
    assert report["sources"]["smithsonian"] == {"queries": asked, "hits": 7 * asked, "records": 1, "matched": 1,
                                                "pictures_for": 1, "linked": 1, "rejected": 0}
    assert set(report["sources"]["europeana"]["errors"]) == {"Timeout"}
    text = devlog.to_json(chat.service.developer_log(chat.id))
    exported = json.loads(text)
    steps = [s for t in exported["turns"] for s in t["steps"]]
    pictures = next(s["changes"]["picture_search"] for s in steps if "picture_search" in s.get("changes", {}))
    assert pictures["active"] == report["active"] and pictures["sources"]["europeana"]["errors"]
    refs = next(s["changes"]["results"] for s in reversed(steps) if "results" in s.get("changes", {}))
    two = next(r for r in refs if r["numista_id"] == "N#D2")
    assert two["pictures"] == ["smithsonian (unverified)"]
    assert two["open_sources"] == [{"source": "Smithsonian", "url": "https://smithsonian.example/record/"
                                    "Demo_Republic_20_dollars_2003", "facts": ["years"]}]


def test_without_queries_each_active_source_says_why_it_was_not_asked(chat):
    from app.services import budget
    from app.services.enrichment import attach_pictures

    chat.graph_deps.open_sources = [FakeSource("smithsonian", [])]
    describe(chat)
    with budget.opened(budget.TurnBudget(budget.BudgetLimits(picture_queries=0), user_id="user-1")):
        update = attach_pictures(chat.graph_deps, chat.state(), chat.id, frozenset({"find_pictures"}))
    assert update["picture_search"]["sources"] == {"smithsonian": {"skipped": "no queries"}}
