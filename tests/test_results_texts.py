"""What the customer reads above and below a result list (app/agent/replies.py: results_texts), by search outcome."""

import pytest

from app.agent import replies
from app.agent.schemas import Identification, ResultRef
from app.domain.objective import SearchMode, SearchObjective, ThemeTerm

NAMES = {"ua": "Ukraine", "ca": "Canada"}
THEMATIC = SearchObjective(mode=SearchMode.THEMATIC_SEARCH, themes=[ThemeTerm(term="cow")])


def ref(number, title="", **fields):
    ours = Identification(title=title, country="Ukraine", denomination="10", year_from=None, year_to=None,
                          description="Ours.") if title else None
    return ResultRef(id=f"n{number}", number=number, kind="banknote", numista_id=f"N#{number}", found_by="x",
                     identification=ours, **fields)


def verified(number):
    return ref(number, verification="verified")


def texts(refs, objective=None, unchecked=(), more=False, **state):
    return replies.results_texts(refs, {"item_kind": "banknote", **state}, objective or SearchObjective(),
                                 NAMES.get, list(unchecked), more)


# --- One item to identify ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("refs, outcome, intro, footer", [
    ([verified(1)], "strong", replies.RESULTS_INTRO_ONE.format(count=1, kind="banknote"), replies.RESULTS_FOOTER_ONE),
    ([verified(1), verified(2)], "strong", replies.RESULTS_INTRO.format(count=2, kind="banknote"),
     replies.RESULTS_FOOTER),
    ([ref(1)], "strong", "I found one possible banknote. Open **More details** to compare it with yours:",
     replies.RESULTS_FOOTER_ONE),
    ([verified(1), ref(2)], "strong",  # one of them is not verified: no claim for the list
     "I found 2 possible banknotes. Open **More details** to compare them with yours:",
     replies.RESULTS_FOOTER_POSSIBLE),
    ([verified(1), verified(2)], "tentative",
     "I found 2 possible banknotes. Open **More details** to compare them with yours:",
     replies.RESULTS_FOOTER_POSSIBLE)])
def test_only_a_verified_list_is_announced_as_found(refs, outcome, intro, footer):
    assert texts(refs, search_outcome=outcome) == {"intro": intro, "footer": footer}


def test_suggestions_alone_are_never_called_a_match():
    told = texts([ref(1, source="ai"), ref(2, source="ai")], search_outcome="ai_only")
    assert told["intro"] == replies.AI_ONLY_INTRO.format(count=2, kind="banknote", s="s", them="them")
    assert told["footer"].startswith("Numbers 1, 2 are our AI's suggestions, **not verified**")
    one = texts([ref(1, source="ai")])
    assert one["intro"].endswith("read about it:") and one["footer"].startswith("Number 1 is")


def test_equally_good_and_weak_results_say_so():
    equal = "Several of them fit equally well, so I can't tell yet which one is yours."
    assert equal in texts([ref(1), ref(2)], search_outcome="ambiguous")["footer"]
    assert replies.RESULTS_WEAK in texts([ref(1)], search_outcome="weak")["footer"]
    shared = texts([ref(n, "10 Hryven", shared_hypothesis=3) for n in (1, 2, 3)], search_outcome="ambiguous")["footer"]
    assert "Numbers 1, 2 and 3 are separate catalog entries that all fit one hypothesis, **10 Hryven**" in shared
    assert equal not in shared  # the more precise explanation replaces the general one


@pytest.mark.parametrize("state, said", [
    ({}, True), ({"method": "photo"}, False), ({"search_outcome": "strong"}, False)])  # verified: nothing to doubt
def test_an_inscription_the_customer_typed_was_not_checked(state, said):
    criteria = {"sides": [{"inscriptions": ["CCCP", "A"]}, {"inscriptions": ["B", "C"]}]}
    line = replies.INSCRIPTION_NOT_CHECKED.format(text='"CCCP" / "A" / "B"')
    assert (line in texts([verified(1)], criteria=criteria, **state)["footer"]) is said


# --- Examples of a theme ----------------------------------------------------------------------------------------------
def test_a_thematic_list_says_what_was_checked():
    told = texts([ref(1), ref(2)], THEMATIC, criteria={"countries": ["ua"]}, considered=[{"id": "x"}] * 4,
                 last_search={"countries": ["ua"], "queries": [{"countries": ["ua"]}]})
    assert told["intro"] == ("Possible banknotes showing cow from Ukraine (2). Open **More details** on any of them to "
                             "read the catalog's own description:")
    assert "I checked one catalog page (Ukraine). 4 other items on it could not be linked to cow" in told["footer"]
    assert "worldwide" not in told["footer"] and replies.PLACE_OFFER not in told["footer"]
    assert "Nothing is saved yet" in told["footer"]


@pytest.mark.parametrize("statuses, criteria, offered", [
    ({}, {}, True), ({"country": "unrestricted"}, {}, False), ({"country": "unknown"}, {}, False),
    ({}, {"regions": ["europe"]}, False)])
def test_a_place_is_offered_only_while_it_is_open(statuses, criteria, offered):
    footer = texts([ref(1)], THEMATIC.model_copy(update={"statuses": statuses}), criteria=criteria)["footer"]
    assert "not a complete worldwide list" in footer and (replies.PLACE_OFFER in footer) is offered


def test_unchecked_ideas_are_marked_as_unverified_with_their_source():
    ideas = [ref(1, f"Idea {n}").identification for n in range(6)]
    ideas[0].source = "reference"
    footer = texts([ref(1)], THEMATIC, ideas)["footer"]
    assert "(our AI's knowledge, unverified): Idea 0 (from our sourced notes); Idea 1;" in footer
    assert "Idea 4." in footer and "Idea 5" not in footer


# --- Lines both kinds of list share -----------------------------------------------------------------------------------
@pytest.mark.parametrize("objective", [None, THEMATIC])
def test_the_order_of_the_shared_lines(objective):
    refs = [ref(1, source="ai"), ref(2, reconsidered=["denomination", "country"]), ref(3, reconsidered=["country"])]
    lines = texts(refs, objective, more=True)["footer"].split("\n\n")
    assert lines[0].startswith("Number 1 is our AI's suggestion, **not verified**") and all(lines)
    assert lines[-2] == replies.RECONSIDERED.format(numbers="2, 3", s="s", it="them", they="they", be="are",
                                                    fields="the country and the face value")
    assert lines[-1] == replies.MORE_SEARCH_OFFER
