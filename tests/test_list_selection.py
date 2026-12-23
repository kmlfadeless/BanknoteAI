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


def overview(fx, notes=NOTES, info=YEN, place="Japanese"):
    fx.use(SyntheticCatalog(notes))
    fx.brain.overview_info = info
    fx.start()
    fx.say(f"Show me modern {place} banknotes", intent="overview", criteria_update={"place": place})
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
    choice = selection.described(LIST, given, criteria, SearchObjective())
    assert (choice and choice.numbers) == expected and (choice is None or (choice.certain and not choice.disputed))


def test_an_item_we_know_nothing_of_is_never_ruled_out():
    """Then the fitting one is not the only one it could be: a question, never a guess."""
    given = CriteriaUpdate(currency="hryvnia")
    items = {**LIST, 4: (ref(4), None)}
    assert selection.described(items, given, SearchCriteria().merged(given), SearchObjective()).numbers == [2, 4]


# --- A detail that contradicts what was said before -------------------------------------------------------------------
OLD, NEW, FIVE = NOTES[0], NOTES[1], side_note("y5-2010", "Japan", "5000", "Yen", "2010", title="5000 Yen")


def narrowed(fx):
    """Two 1000 yen notes (1984-2004, 2024) and one 5000 yen note (2010); an earlier choice is in Found."""
    numbers = overview(fx, [OLD, NEW, FIVE])
    fx.say("number one", intent="select", selected_numbers=[numbers["y1-old"]])
    pick(fx, "the 1000 yen one", denomination="1000 yen")
    said = pick(fx, "the 2010 one", year_from=2010, year_to=2010)["text"]
    return numbers, said


def chosen(fx):
    [entry] = fx.service.found("user-1")
    return [i.item_id for i in entry.items], fx.state()["selected_item_ids"]


def test_a_later_detail_never_chooses_an_item_that_contradicts_an_earlier_one(bx):
    numbers, said = narrowed(bx)
    old, new = sorted((numbers["y1-old"], numbers["y1-new"]))
    assert f"Number {numbers['y5-2010']} fits **2010**, but contradicts what you told me before: **1000 yen**." in said
    assert f"Numbers {old} and {new} fit that. I haven't chosen any." in said
    assert chosen(bx) == (["y1-old"], ["y1-old"])  # Found and the earlier choice are as they were
    assert bx.state()["criteria"]["denomination"] == "1000 yen" and not bx.state()["dialogue"]["search_again"]


@pytest.mark.parametrize("text, update, expected", [
    ("sorry, 5000 yen", {"denomination": "5000 yen"}, "y5-2010"),  # corrects the face value
    ("the 2010 one", {"year_from": 2010, "year_to": 2010}, "y5-2010"),  # insists on the year: not 1000 yen
    ("the 2024 one", {"year_from": 2024, "year_to": 2024}, "y1-new"),  # corrects the year
    ("the 5000 yen one from 2010", {"denomination": "5000 yen", "year_from": 2010, "year_to": 2010}, "y5-2010")])
def test_the_answer_to_the_conflict_decides(bx, text, update, expected):
    narrowed(bx)
    before = requests(bx)
    pick(bx, text, **update)
    assert chosen(bx) == ([expected], [expected]) and requests(bx) == before


def test_a_number_answers_the_conflict(bx):
    numbers, _ = narrowed(bx)
    bx.say("number three", intent="select", selected_numbers=[numbers["y5-2010"]])
    assert chosen(bx)[1] == ["y5-2010"]


def test_repeating_the_earlier_detail_withdraws_the_later_one(bx):
    numbers, _ = narrowed(bx)
    said = pick(bx, "the 1000 yen one", denomination="1000 yen")["text"]
    assert "2 items on the list fit **1000 yen**" in said and not bx.state()["criteria"]["year_from"]
    pick(bx, "the 2024 one", year_from=2024, year_to=2024)
    assert chosen(bx)[1] == ["y1-new"]


def test_a_corrected_detail_replaces_its_earlier_value(bx):
    overview(bx, [OLD, NEW, FIVE])
    pick(bx, "the 1000 yen one", denomination="1000 yen")
    pick(bx, "no, the 5000 yen one", denomination="5000 yen")
    assert chosen(bx)[1] == ["y5-2010"]


def test_several_items_that_contradict_an_earlier_detail_are_no_match_either(bx):
    numbers = overview(bx, [OLD, FIVE, side_note("y10-2010", "Japan", "10000", "Yen", "2010", title="10000 Yen")])
    pick(bx, "the 1000 yen one", denomination="1000 yen")
    assert bx.state()["selected_item_ids"] == ["y1-old"]
    said = pick(bx, "the 2010 one", year_from=2010, year_to=2010)["text"]
    five, ten = sorted((numbers["y5-2010"], numbers["y10-2010"]))
    assert f"Numbers {five} and {ten} fit **2010**, but contradict" in said and chosen(bx)[1] == ["y1-old"]


def test_the_only_item_of_a_list_is_chosen_by_details_that_fit_it(bx):
    overview(bx, [FIVE])
    pick(bx, "the 5000 yen one from 2010", denomination="5000 yen", year_from=2010, year_to=2010)
    assert chosen(bx)[1] == ["y5-2010"]


def test_a_replaced_currency_never_comes_back(bx):
    notes = [side_note("k", "Ukraine", "100", "Karbovanets", "1992", title="100 Karbovantsiv"),
             side_note("h1", "Ukraine", "100", "Hryvnia", "2014", title="100 Hryven"),
             side_note("h2", "Ukraine", "100", "Hryvnia", "2019", title="100 Hryven")]
    both = CurrencyOverview(country="Ukraine", currency="Karbovanets and hryvnia", year_from=1991,
                            catalog_words=["Karbovantsiv", "Hryven"])
    numbers = overview(bx, notes, both, "Ukrainian")
    pick(bx, "the 100 karbovanets one", denomination="100 karbovanets")
    assert chosen(bx)[1] == ["k"]
    pick(bx, "sorry, hryvnia", currency="hryvnia")  # two of them
    said = pick(bx, "the 1992 one", year_from=1992, year_to=1992)["text"]
    assert f"Number {numbers['k']} fits **1992**, but contradicts what you told me before: **hryvnia**" in said
    assert chosen(bx)[1] == ["k"] and bx.state()["criteria"]["denomination"] == "100"


def choice(items, known, objective=None, **update):
    given = CriteriaUpdate(**update)
    return selection.described(items, given, SearchCriteria(**known).merged(given), objective or SearchObjective())


@pytest.mark.parametrize("known, update, numbers, disputed", [
    ({"countries": ["pl"]}, {"denomination": "100 hryvnia"}, [], ["country"]),
    ({"currency": "karbovanets"}, {"year_from": 2015, "year_to": 2015}, [], ["currency"]),
    ({"year_from": 1992, "year_to": 1992}, {"currency": "hryvnia"}, [], ["period"]),
    ({"year_from": 1990, "year_to": 2000, "approximate_years": True}, {"currency": "hryvnia"}, [2], []),  # a guess
    ({"denomination": "100 karbovanets"}, {"currency": "hryvnia"}, [2], []),  # the currency is corrected, not the 100
    ({"currency": "karbovanets"}, {"denomination": "100 hryvnia"}, [2], []),
    ({"denomination": "100 karbovanets"}, {"year_from": 2015, "year_to": 2015}, [], ["denomination"])])
def test_required_facts_stay_required(known, update, numbers, disputed):
    found = choice(LIST, known, **update)
    assert found.numbers == numbers and found.disputed == disputed


def test_a_fact_the_customer_is_unsure_of_rules_nothing_out():
    unsure = SearchObjective(statuses={"currency": "uncertain"})
    assert choice(LIST, {"currency": "karbovanets"}, unsure, year_from=2015, year_to=2015).numbers == [2]


def test_an_earlier_country_is_read_as_widely_as_the_search_read_it():
    """A list of "Russian" notes also has Soviet ones: naming one by its value is no contradiction."""
    items = {1: (ref(1, "1 Ruble 1961", "Soviet Union", "1 Ruble", "ruble", (1961, 1961)), None),
             2: (ref(2, "5 Rubles 1997", "Russia", "5 Rubles", "ruble", (1997, 1997)), None)}
    assert choice(items, {"countries": ["ru"]}, denomination="1 ruble").numbers == [1]


def test_an_item_left_over_only_because_little_is_known_of_it_is_not_chosen():
    items = {2: LIST[2], 4: (ref(4), None)}
    found = choice(items, {"denomination": "200"}, year_from=2015, year_to=2015)
    assert found.numbers == [4] and not found.certain
