"""A corrected country: the currency named before belonged to the country that was wrong, so it is reassessed; the amount,
the years and the design stay. A currency that contradicts the country is said to, not mistaken for another face value.
Synthetic notes only."""
import pytest

from app.agent.nodes import messages
from app.agent.schemas import CriteriaUpdate, Identification, SearchCriteria, SideDescription
from app.domain.denomination import amount_only
from app.domain.objective import ConstraintStatus as S
from app.domain.objective import SearchMode, SearchObjective
from app.services import dialogue
from tests.test_behaviour import SyntheticCatalog, bx, side_note  # noqa: F401 (bx: a fixture)
from tests.test_turn_rules import DEPS

GERMAN = SearchCriteria(countries=["de"], place_words="German", denomination="100 Mark", year_from=1920, year_to=1920,
                        sides=[SideDescription(features=["eagle"])])


def turn(before, text, objective=None, intent="correct", **update):
    given = CriteriaUpdate(**update)
    after = messages.merged_facts(DEPS, before, given, intent == "correct", None)
    return dialogue.apply_turn(objective or SearchObjective(), before, after, given, text, None, lambda t: [], intent)


@pytest.mark.parametrize("value, amount", [
    ("100 Mark", "100"), ("1,000 Kronen", "1,000"), ("5 Million Mark", "5 Million"), ("1/2 Penny", "1/2"), ("100", "100"),
    ("1 Billion Mark", "1 Billion Mark"),  # two readings, known only from the Mark: not made one of them
    ("high", "high"), (None, None)])
def test_a_face_value_without_its_unit(value, amount):
    assert amount_only(value) == amount


@pytest.mark.parametrize("repeated", [{}, {"denomination": "100 Mark"}, {"currency": "Mark"}, {"currency": "Kronen"}])
def test_the_earlier_currency_becomes_a_hint_and_everything_else_stays(repeated):
    """repeated: a currency the reading adds although the message names none (known from before, or inferred)."""
    result = turn(GERMAN, "Sorry, I meant Austria.", place="Austria", **repeated)
    now, status = result.criteria, dialogue.statuses(result.objective, result.criteria)
    assert (now.countries, now.denomination, now.currency) == (["at"], "100", "Mark")
    assert (now.year_from, now.year_to, now.sides) == (1920, 1920, GERMAN.sides)
    assert status["currency"] == S.UNCERTAIN and status["denomination"] == status["period"] == S.REQUIRED
    assert result.changes["added"] == ["country"] and result.changes["softened"] == ["currency"]


def test_a_later_face_value_does_not_bring_the_old_currency_back():
    first = turn(GERMAN, "Sorry, I meant Austria.", place="Austria")
    for read in ("1000", "1000 Mark"):  # the reading may add the Mark it was told is known
        second = turn(first.criteria, "And the denomination is actually 1000.", first.objective, denomination=read)
        assert (second.criteria.denomination, second.criteria.currency) == ("1000", "Mark")
        assert second.objective.statuses["currency"] == S.UNCERTAIN and second.changes["added"] == ["denomination"]


@pytest.mark.parametrize("text, update, denomination, currency", [
    ("Sorry, Austria, but it does say 100 Mark", {"denomination": "100 Mark"}, "100 Mark", None),
    ("Sorry, Austria, in marks", {"currency": "Mark"}, "100 Mark", "Mark"),
    ("Sorry, Austria, 100 Kronen", {"denomination": "100 Kronen"}, "100 Kronen", None),
    ("Sorry, Austria, 100 K", {"denomination": "100 Kronen"}, "100 Kronen", None)])
def test_a_currency_named_in_the_correction_is_the_customers_word(text, update, denomination, currency):
    result = turn(GERMAN, text, place="Austria", **update)
    assert (result.criteria.denomination, result.criteria.currency) == (denomination, currency)
    assert "currency" not in result.objective.statuses


def test_the_hint_is_required_again_or_replaced_once_the_customer_names_it():
    first = turn(GERMAN, "Sorry, I meant Austria.", place="Austria")
    again = turn(first.criteria, "It does say Mark on it", first.objective, "refine", currency="Mark")
    assert again.criteria.currency == "Mark" and "currency" not in again.objective.statuses
    other = turn(first.criteria, "It says 1000 Kronen", first.objective, "refine", denomination="1000 Kronen")
    assert (other.criteria.denomination, other.criteria.currency) == ("1000 Kronen", None)


@pytest.mark.parametrize("before, place", [
    (SearchCriteria(countries=["de"], denomination="100 Mark"), "Weimar Republic"),  # more exact, not another country
    (SearchCriteria(countries=["ru"], denomination="25 rubles"), "Spitsbergen"),  # both can be right
    (SearchCriteria(denomination="100 Mark"), "Austria"),  # the first country named: nothing was corrected
    (SearchCriteria(countries=["de"], denomination="100 Mark"), None)])
def test_no_other_change_of_place_touches_the_currency(before, place):
    result = turn(before, f"from {place}" if place else "it is green", intent="refine", place=place)
    assert result.criteria.denomination == before.denomination and not result.objective.statuses


def test_an_overview_of_another_country_drops_the_currency():
    before = SearchCriteria(countries=["ua"], currency="hryvnia", year_from=1996)
    result = turn(before, "And Poland?", SearchObjective(mode=SearchMode.CURRENCY_OVERVIEW), place="Poland")
    assert (result.criteria.countries, result.criteria.currency, result.criteria.year_from) == (["pl"], None, 1996)


# --- Whole conversations --------------------------------------------------------------------------------------------
NOTES = [side_note("de-100", "Germany", "100", "Mark", "1920", title="100 Mark"),
         side_note("at-100", "Austria", "100", "Kronen", "1920", title="100 Kronen"),
         side_note("at-1000", "Austria", "1000", "Kronen", "1920", title="1000 Kronen")]


def guess(value, unit, country):
    return Identification(title=f"{value} {unit} 1920, {country}", country=country, denomination=f"{value} {unit}",
                          currency=unit, unit=unit, year_from=1920, year_to=1920, description="x")


def listed(fx):
    return [r["id"] for r in fx.state()["results"]]


def test_german_100_mark_then_austria_then_1000(bx):
    bx.use(SyntheticCatalog(NOTES))
    bx.start()
    bx.brain.identifications = [guess(100, "Mark", "Germany")]
    bx.say("A German 100 Mark banknote from 1920.", intent="describe", criteria_update={
        "place": "German", "denomination": "100 Mark", "year_from": 1920, "year_to": 1920})
    assert listed(bx) == ["de-100"]
    bx.brain.identifications = [guess(100, "Kronen", "Austria")]
    reply = bx.say("Sorry, I meant Austria.", intent="correct", criteria_update={"place": "Austria"})
    assert listed(bx) == ["at-100"] and bx.state()["results"][0]["conflicts"] == []
    assert "no longer require **Mark**" in reply["messages"][-1]["picker"]["footer"]
    assert bx.brain.last_identify_criteria.currency is None  # no fact for the model that names what the item is
    bx.brain.identifications = [guess(1000, "Kronen", "Austria")]
    reply = bx.say("And the denomination is actually 1000.", intent="correct", criteria_update={"denomination": "1000 Mark"})
    assert listed(bx) == ["at-1000"] and bx.state()["criteria"]["year_from"] == 1920
    assert "no longer require" not in reply["messages"][-1]["picker"]["footer"]  # said once


@pytest.mark.parametrize("notes, said", [(NOTES, "does not fit what you told me (currency)"), ([], "couldn't find")])
def test_a_currency_the_country_does_not_fit_is_named_as_the_conflict(bx, notes, said):
    """Stated together, both are the customer's: nothing is dropped, and the reply says which fact is in the way."""
    bx.use(SyntheticCatalog([n for n in notes if n.id != "at-1000"]))
    bx.start()
    bx.brain.identifications = [guess(100, "Kronen", "Austria")]
    reply = bx.say("An Austrian 100 Mark note from 1920", intent="describe", criteria_update={
        "place": "Austrian", "denomination": "100 Mark", "year_from": 1920, "year_to": 1920})
    text = reply["messages"][-1]["text"]
    assert said in text and "only in **Kronen**, not in **Mark**" in text and "face value" not in text.split("\n")[0]
    assert bx.state()["criteria"]["denomination"] == "100 Mark"
