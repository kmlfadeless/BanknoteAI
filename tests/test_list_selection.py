"""Picking a listed item by its details ("I'm interested in the 1000 yen one"): the one that fits, or a question about only
those that do. Synthetic notes only."""
import pytest

from app.agent import replies
from app.agent.schemas import CurrencyOverview, Identification, ResultRef, CriteriaUpdate, SearchCriteria
from app.domain.objective import SearchObjective
from app.services import selection
from tests.test_behaviour import SyntheticCatalog, bx, side_note  # noqa: F401 (bx: a fixture)

NOTES = [side_note("y1-old", "Japan", "1000", "Yen", "1984-2004", title="1000 Yen"),
         side_note("y1-new", "Japan", "1000", "Yen", "2024", title="1000 Yen"),
         side_note("y5", "Japan", "5000", "Yen", "2024", title="5000 Yen"),
         side_note("y10", "Japan", "10000", "Yen", "2024", title="10000 Yen")]
YEN = CurrencyOverview(country="Japan", currency="Yen", catalog_words=["Yen"], year_from=1984)


def overview(fx, notes=NOTES):
    fx.use(SyntheticCatalog(notes))
    fx.brain.overview_info = YEN
    fx.start()
    fx.say("Show me modern Japanese banknotes", intent="overview", criteria_update={"place": "Japanese"})
    return {r["id"]: r["number"] for r in fx.state()["results"]}


def requests(fx):
    return sum(v for k, v in fx.fixture.calls.items() if k != "details")


def pick(fx, text, **update):
    return fx.say(text, intent="select", criteria_update=update)["messages"][-1]


def test_the_only_fitting_item_is_chosen(bx):
    numbers = overview(bx)
    before = requests(bx)
    pick(bx, "I'm interested in the 5000 yen one", denomination="5000 yen")
    assert bx.state()["selected_item_ids"] == ["y5"] and requests(bx) == before
    [entry] = bx.service.found("user-1")
    assert len(entry.items) == 1 and len(numbers) == 4


def test_only_the_fitting_items_are_asked_about_and_the_next_detail_decides(bx):
    numbers = overview(bx)
    before = requests(bx)
    said = pick(bx, "I'm interested in the 1000 yen one", denomination="1000 yen")["text"]
    old, new = sorted((numbers["y1-old"], numbers["y1-new"]))
    assert f"2 items on the list fit **1000 yen**: numbers {old} and {new}." in said
    assert "Confirm match" not in said and not bx.state()["selected_item_ids"]  # an overview has no such button
    pick(bx, "the 2024 one", year_from=2024, year_to=2024)  # three are from 2024, one of them is 1000 yen
    assert bx.state()["selected_item_ids"] == ["y1-new"] and requests(bx) == before


def test_after_the_question_a_number_still_works(bx):
    numbers = overview(bx)
    pick(bx, "the 1000 yen one", denomination="1000 yen")
    bx.say("the second", intent="select", selected_numbers=[numbers["y1-old"]])
    assert bx.state()["selected_item_ids"] == ["y1-old"]


def test_a_number_wins_over_details(bx):
    numbers = overview(bx)
    bx.say("number 4, 5000 yen", intent="select", selected_numbers=[numbers["y10"]],
           criteria_update={"denomination": "5000 yen"})
    assert bx.state()["selected_item_ids"] == ["y10"]


def test_details_no_listed_item_has_start_a_search_instead_of_a_question(bx):
    overview(bx)
    bx.brain.identifications = [Identification(title="2000 Yen 2000, Japan", country="Japan", denomination="2000 yen",
                                               currency="yen", year_from=2000, description="x")]
    pick(bx, "I'm interested in the 2000 yen one", denomination="2000 yen")
    state = bx.state()
    assert bx.brain.identify_calls == 1 and state["dialogue"]["search_again"] and not state["selected_item_ids"]
    assert all("1000 Yen" not in str(r) for r in state["results"])


def test_details_that_cannot_be_compared_ask_about_the_whole_list(bx):
    numbers = overview(bx)
    said = pick(bx, "the one with Mount Fuji", sides=[{"features": ["Mount Fuji"]}])["text"]
    assert said == replies.WHICH_IS_YOURS.format(numbers=", ".join(map(str, sorted(numbers.values()))))


def ref(number, title=None, country="Ukraine", value=None, currency=None, years=(None, None)):
    ours = title and Identification(title=title, country=country, denomination=value, currency=currency,
                                    year_from=years[0], year_to=years[1], description="x")
    return ResultRef(id=f"i{number}", number=number, kind="banknote", found_by="x", identification=ours)


LIST = {1: (ref(1, "100 Karbovantsiv 1992", value="100 Karbovantsiv", currency="karbovanets", years=(1992, 1996)), None),
        2: (ref(2, "100 Hryven 2014", value="100 Hryven", currency="hryvnia", years=(2014, 2019)), None),
        3: (ref(3, "100 Zloty 1994", "Poland", "100 Zloty", "zloty", (1994, 1994)), None)}


@pytest.mark.parametrize("update, codes, expected", [
    ({"currency": "karbovanets"}, [], [1]), ({"denomination": "100"}, [], [1, 2, 3]),
    ({"denomination": "100 hryvnia"}, [], [2]), ({"place": "Poland"}, ["pl"], [3]), ({"place": "Ukraine"}, ["ua"], [1, 2]),
    ({"year_from": 2015, "year_to": 2015}, [], [2]), ({"denomination": "200"}, [], []),
    ({"era": "old"}, [], None), ({"material": "paper"}, [], None), ({}, [], None)])
def test_what_is_compared_without_the_catalog_record(update, codes, expected):
    given = CriteriaUpdate(**update)
    criteria = SearchCriteria(countries=codes).merged(given)
    assert selection.described(LIST, given, criteria, SearchObjective()) == expected


def test_an_item_we_know_nothing_of_is_never_ruled_out():
    """Then the fitting one is not the only one it could be: a question, never a guess."""
    given = CriteriaUpdate(currency="hryvnia")
    items = {**LIST, 4: (ref(4), None)}
    assert selection.described(items, given, SearchCriteria().merged(given), SearchObjective()) == [2, 4]
