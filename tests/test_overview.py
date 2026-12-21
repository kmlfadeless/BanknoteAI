"""A currency in general: all its items in one list, from ONE catalog request (app/agent/overview.py)."""

from app.agent import replies
from app.agent.overview import by_face_value, of_currency, years_text
from app.agent.schemas import CurrencyOverview, ItemDetails, NoteName

DEMO_DOLLAR = CurrencyOverview(country="Demo Republic", currency="Demo Dollar", catalog_words=["Demo Dollars"],
                               year_from=2001, year_to=2015)
ASKED = {"place": "Demo Republic", "currency": "Demo Dollar"}


def item(title, value, years="1994"):
    return ItemDetails(id=title, kind="banknote", title=title, country="Ukraine", years=years, denomination=value,
                       currency="", short_description="", obverse="", reverse="")


def test_only_the_currencys_items_sorted_by_face_value():
    items = [item("1,000,000 Karbovantsiv", "1,000,000 Karbovantsiv"), item("100 Karbovantsiv", "100 Karbovantsiv"),
             item("2 Hryvni", "2 Hryvni", "1995"), item("5 000 Karbovantsiv", "5 000 Karbovantsiv"),
             item("1 Karbovanets", "1 Karbovanets")]
    kept = by_face_value(of_currency(items, ["Karbovanets", "Karbovantsiv"]))
    assert [i.title for i in kept] == ["1 Karbovanets", "100 Karbovantsiv", "5 000 Karbovantsiv",
                                       "1,000,000 Karbovantsiv"]
    assert of_currency(items, ["Zloty"]) == []  # names that fit nothing: nothing (never the whole page)
    assert years_text(1991, 1996) == "1991–1996" and years_text(2002, None) == "since 2002"


def overview_chat(chat, **asked):
    chat.brain.overview_info = DEMO_DOLLAR
    chat.start()
    return chat.say("what banknotes did the Demo dollar have?", intent="overview", criteria_update=asked or ASKED)


def test_an_overview_is_one_catalog_request_without_the_period_question(chat):
    reply = overview_chat(chat)
    state = chat.state()
    assert state["phase"] == "results" and state["overview"] and not state.get("period_asked")
    assert state["last_search"]["requests"] == 1 and chat.brain.identify_calls == 0
    picker = reply["messages"][-1]["picker"]
    assert [i["number"] for i in picker["items"]] == [1, 2, 3]
    assert [r["id"] for r in state["results"]] == ["demo-bn-10", "demo-bn-20", "demo-bn-50"]  # by face value
    assert "Demo Dollar" in picker["intro"] and "2001–2015" in picker["intro"]
    assert not picker["mine_buttons"]  # the whole collection was asked for: no "Confirm match"
    [entry] = chat.service.found("user-1")  # and it is all in Found
    assert [i.numista_id for i in entry.items] == ["N#D1", "N#D2", "N#D3"]


def test_saying_one_of_an_overview_is_theirs_keeps_only_that_in_found(chat):
    overview_chat(chat)
    chat.say("the 20 is mine", intent="select", selected_numbers=[2])
    assert chat.state()["phase"] == "results"
    [entry] = chat.service.found("user-1")
    assert [i.numista_id for i in entry.items] == ["N#D2"]


def test_a_broad_overview_shows_five_representative_examples_and_the_rest_on_request(chat, monkeypatch):
    many = [item(f"{n} Demo Dollars", f"{n} Demo Dollars", "2005").model_copy(
        update={"id": f"demo-x-{n}", "country": "Demo Republic"}) for n in range(1, 13)]
    monkeypatch.setattr(chat.catalog, "browse", lambda *args: (args[-1].append({"hits": 12}), many)[1])
    reply = overview_chat(chat)
    shown = [i["numista_id"] for i in reply["messages"][-1]["picker"]["items"]]
    assert shown[0] == "demo-x-1" and shown[-1] == "demo-x-12" and len(shown) == 5  # lowest to highest value
    assert chat.state()["last_search"]["requests"] == 1
    assert "5 of the 12" in reply["messages"][-1]["text"]  # the scope in counts we really have
    chat.say("show me the others", intent="request_more_results")
    assert len(chat.state()["results"]) == 7 and chat.state()["last_search"]["requests"] == 1  # no new request


def test_an_overview_without_a_place_asks_for_the_country(chat):
    chat.brain.overview_info = None
    chat.start()
    reply = chat.say("show me all the old banknotes", intent="overview", criteria_update={})
    assert reply["messages"][-1]["text"] == replies.OVERVIEW_NEED_PLACE


NAMED = DEMO_DOLLAR.model_copy(update={"notes": [
    NoteName(title="10 Demo Dollars 2001 (our AI)", denomination="10 Demo Dollars", year_from=2001, year_to=2005),
    NoteName(title="20 Demo Dollars 2003 (our AI)", denomination="20 Demo Dollars", year_from=2003),
    NoteName(title="50 Demo Dollars 2010 (our AI)", denomination="50 Demo Dollars", year_from=2010)]})


def test_overview_items_get_our_llms_names_for_found(chat):
    chat.brain.overview_info = NAMED
    chat.start()
    chat.say("what banknotes did the Demo dollar have?", intent="overview", criteria_update=ASKED)
    assert chat.brain.overview_calls == 1  # the names came with the currency: no second call
    assert [r["identification"]["title"] for r in chat.state()["results"]] == [n.title for n in NAMED.notes]
    chat.service.mark_mine("user-1", chat.id, 2)
    [entry] = chat.service.found("user-1")
    assert (entry.items[0].title, entry.items[0].years) == ("20 Demo Dollars 2003 (our AI)", "2003")


def test_a_search_asks_our_llm_for_names_only_when_a_shown_item_has_none(chat):
    chat.brain.overview_info = NAMED
    chat.start()
    chat.say("Demo Republic dollars", intent="describe", criteria_update={
        "place": "Demo Republic", "denomination": "Dollar", "currency": "Demo Dollar", "era": "unknown"})
    state = chat.state()  # found by the description: no LLM identification covers them
    assert chat.brain.overview_calls == 1 and state["naming"]["named"] == 3
    assert all(r["identification"] for r in state["results"])
