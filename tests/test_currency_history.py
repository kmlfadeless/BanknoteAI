"""A question about several currencies ("what has Ukraine used since independence?"): one overview, one catalog request,
examples of each currency in the order they were used. A question about one currency stays as it was."""
import json

from app.agent import overview
from app.agent.llm import compact_schema
from app.agent.schemas import CurrencyOverview, FurtherCurrency, ItemDetails, NoteName

KARBOVANETS = FurtherCurrency(country="Ukraine", currency="Karbovanets", year_from=1992, year_to=1996,
                              catalog_words=["Karbovanets", "Karbovantsiv"],
                              notes=[NoteName(title="1000 Karbovantsiv 1992 (our AI)", denomination="1000 Karbovantsiv",
                                              year_from=1992)])
HRYVNIA = CurrencyOverview(country="Ukraine", currency="Hryvnia", catalog_words=["Hryvnia", "Hryvni", "Hryven"],
                           year_from=1996, notes=[NoteName(title="5 Hryven 2004 (our AI)", denomination="5 Hryven",
                                                           year_from=2004)])
HISTORY = HRYVNIA.model_copy(update={"others": [KARBOVANETS]})
QUESTION = "What currencies has Ukraine used since independence?"


def item(title, years):
    return ItemDetails(id=title, kind="banknote", title=title, country="Ukraine", years=years, denomination=title,
                       currency="", short_description="", obverse="", reverse="")


PAGE = [item(f"{n} Hryven", "2004") for n in (5, 10, 20, 50, 100, 200)] + [
    item(f"{n} Karbovantsiv", "1992") for n in (100, 1000, 5000)] + [item("3 Rubles", "1961")]


def asked(chat, monkeypatch, info, page=PAGE, question=QUESTION):
    requests = []

    def browse(*args, **kwargs):
        requests.append(args)
        args[-1].append({"hits": len(page)})
        return list(page)
    monkeypatch.setattr(chat.catalog, "browse", browse)
    chat.brain.overview_info = info
    chat.start()
    reply = chat.say(question, intent="overview", criteria_update={"place": "Ukraine"})
    return reply["messages"][-1], chat.state(), requests


def test_a_history_shows_every_currency_in_order_from_one_request(chat, monkeypatch):
    message, state, requests = asked(chat, monkeypatch, HISTORY)
    shown = [r["id"] for r in state["results"]]
    assert [t.split()[1] for t in shown] == ["Karbovantsiv"] * 3 + ["Hryven"] * 2 and len(requests) == 1
    intro = message["picker"]["intro"]
    assert intro.index("Karbovanets") < intro.index("Hryvnia")
    assert "1992–1996" in intro and "since 1996" in intro and "not checked in the catalog" in intro
    assert state["last_search"]["years"][0] == 1992 and chat.brain.overview_question == QUESTION
    assert "for these currencies" in message["text"] and "for this currency" not in message["text"]
    chat.say("show me the others", intent="request_more_results")
    assert len(requests) == 1 and "3 Rubles" not in [r["id"] for r in chat.state()["results"]]


def test_the_question_is_kept_while_we_ask_for_the_country(chat, monkeypatch):
    chat.start()
    chat.say("What currencies has my country used?", intent="overview", criteria_update={})
    monkeypatch.setattr(chat.catalog, "browse", lambda *args, **kwargs: list(PAGE))
    chat.brain.overview_info = HISTORY
    chat.say("Ukraine", intent="overview", criteria_update={"place": "Ukraine"})
    assert chat.brain.overview_question == "What currencies has my country used?\nUkraine"
    chat.say("And hryvnia notes?", intent="overview", criteria_update={"currency": "hryvnia"})
    assert chat.brain.overview_question == "And hryvnia notes?"  # an earlier question is not asked again


def test_a_currency_the_page_does_not_show_is_said_and_never_filled_in(chat, monkeypatch):
    message, state, _ = asked(chat, monkeypatch, HISTORY, [i for i in PAGE if "Hryven" in i.id])
    assert "shows no banknotes of the Karbovanets" in message["text"]
    assert state["last_search"]["currencies_missing"] == ["Karbovanets"]


def test_a_history_without_catalog_items_still_answers_the_question(chat, monkeypatch):
    message, state, _ = asked(chat, monkeypatch, HISTORY, [])
    assert "**Karbovanets**" in message["text"] and "**Hryvnia**" in message["text"]
    assert "I found no banknotes" in message["text"] and not state.get("results")


def test_an_overview_of_one_currency_is_as_before(chat, monkeypatch):
    message, state, _ = asked(chat, monkeypatch, HRYVNIA, question="What hryvnia notes are there?")
    assert {t["id"].split()[1] for t in state["results"]} == {"Hryven"}
    assert "currencies_missing" not in state["last_search"]
    assert "in the order they were used" not in message["text"] and "these currencies" not in message["text"]


def test_the_same_currency_named_twice_is_no_history():
    same = FurtherCurrency(**HRYVNIA.model_dump(exclude={"notes", "others"}))
    assert not HRYVNIA.model_copy(update={"others": [same]}).is_history and HISTORY.is_history
    assert [n.title for n in HISTORY.identifications()] == ["1000 Karbovantsiv 1992 (our AI)", "5 Hryven 2004 (our AI)"]


def test_similar_names_are_told_apart_by_their_years():
    mark = [CurrencyOverview(country="Germany", currency=c, catalog_words=[w], year_from=a, year_to=b)
            for c, w, a, b in (("Reichsmark", "Mark", 1924, 1948), ("Deutsche Mark", "Mark", 1948, 2001))]
    old, new = item("5 Mark", "1942"), item("10 Mark", "1980")
    assert overview.by_currency([new, old], mark) == [[old], [new]]


def test_examples_are_shared_out_over_the_currencies():
    a, b = [item(f"{n} A", "1990") for n in range(1, 9)], [item("1 B", "2000")]
    assert [len([i for i in overview.representatives_of_each([a, b, []], 5) if i in g]) for g in (a, b)] == [4, 1]
    assert len(overview.representatives_of_each([a, a, a, a, a, a], 5)) == 5


def test_the_model_must_answer_whether_there_are_further_currencies():
    """The live model left an optional field out, so a history became an overview of the last currency."""
    sent = compact_schema(CurrencyOverview)["parameters"]
    others = sent["properties"]["others"]
    assert "others" in sent["required"] and others["maxItems"] == 5 and "`question`" in others["description"]
    assert {"country", "currency", "catalog_words", "year_from", "year_to"} <= set(others["items"]["required"])
    assert "notes" not in sent["required"] and "x-always" not in json.dumps(sent)


def test_an_answer_without_or_with_empty_further_currencies_is_one_currency():
    answer = HRYVNIA.model_dump(exclude={"others"})
    for given in (answer, answer | {"others": []}):  # without: also overviews saved in older chats
        assert not CurrencyOverview(**given).is_history
    still_used = FurtherCurrency(country="Ukraine", currency="Hryvnia", catalog_words=[], year_from=1996, year_to=0)
    assert still_used.year_to is None


def test_the_same_name_is_another_currency_only_in_years_of_its_own():
    def ruble(first, last=None):
        return FurtherCurrency(country="Belarus", currency="Belarusian ruble", year_from=first, year_to=last)
    now = CurrencyOverview(**ruble(2016).model_dump())
    assert now.model_copy(update={"others": [ruble(1992, 2016)]}).is_history
    repeated = HRYVNIA.model_copy(update={"others": [FurtherCurrency(country="Ukraine", currency="hryvnia",
                                                                      year_from=1991)]})
    assert not repeated.is_history  # the asked currency again, with other years: still one
