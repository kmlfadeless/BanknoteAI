"""A currency in general: all its items in one list, from ONE catalog request (app/agent/overview.py)."""

from app.agent import prompts
from app.agent.overview import by_face_value, of_currency, years_text
from app.agent.schemas import CurrencyOverview, ItemDetails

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
    assert len(of_currency(items, ["Zloty"])) == 5  # names that fit nothing: the whole list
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
    assert chat.service.found("user-1") == []  # nothing chosen yet: not in Found


def test_choosing_from_an_overview_shows_the_card_and_saves_only_that(chat):
    overview_chat(chat)
    reply = chat.service.choose_results("user-1", chat.id, [2])
    assert chat.state()["phase"] == "selected" and reply["card_confirmed"]
    [entry] = chat.service.found("user-1")
    assert [i.numista_id for i in entry.items] == ["N#D2"]


def test_more_than_eight_are_all_shown_in_an_overview(chat, monkeypatch):
    many = [item(f"{n} Demo Dollars", f"{n} Demo Dollars", "2005").model_copy(
        update={"id": f"demo-x-{n}", "country": "Demo Republic"}) for n in range(1, 13)]
    monkeypatch.setattr(chat.catalog, "browse", lambda *args: (args[-1].append({"hits": 12}), many)[1])
    reply = overview_chat(chat)
    assert len(reply["messages"][-1]["picker"]["items"]) == 12 and chat.state()["last_search"]["requests"] == 1


def test_an_overview_without_a_place_asks_for_the_country(chat):
    chat.brain.overview_info = None
    chat.start()
    reply = chat.say("show me all the old banknotes", intent="overview", criteria_update={})
    assert reply["messages"][-1]["text"] == prompts.OVERVIEW_NEED_PLACE
