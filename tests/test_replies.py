"""Interpretation of user messages before any catalog lookup.

The analyzer (one structured LLM call) reads what a message means; local code applies its typed reading
(`app/services/dialogue.apply_turn`) with a few safeguards. These tests were rewritten when the regex reader
`app/domain/replies.py` was removed: the reading itself is scripted here as the analyzer returns it, and the tests
check what local code does with it. The exact-phrase safeguard for bare replies is still local and tested directly.
"""

import pytest

from app.agent.schemas import CriteriaUpdate, SearchCriteria, SideDescription
from app.domain.objective import Asked, SearchMode, SearchObjective, ThemeTerm
from app.services.dialogue import apply_turn, bare_reply


def no_places(text):
    return []


def turn(text, update=None, mode=SearchMode.IDENTIFICATION, proposed=None, asked=(), themes=(), before=None,
         intent="describe"):
    objective = SearchObjective(mode=mode, asked=list(asked), themes=[ThemeTerm(term=t) for t in themes])
    if asked:
        objective.history.append(Asked(fields=list(asked), mode=mode))
    before = before or SearchCriteria()
    update = update or CriteriaUpdate()
    return apply_turn(objective, before, before.merged(update), update, text, proposed, no_places, intent)


@pytest.mark.parametrize("message, proposed, mode, themes, intent, expected", [
    ("I inherited a silver coin", SearchMode.IDENTIFICATION, SearchMode.IDENTIFICATION, (), "describe",
     SearchMode.IDENTIFICATION),
    ("Which coins feature birds?", None, SearchMode.IDENTIFICATION, (), "describe",
     SearchMode.IDENTIFICATION),  # nothing proposed: the mode stays
    ("Find me coins depicting ships", SearchMode.THEMATIC_SEARCH, SearchMode.IDENTIFICATION, ("ship",), "describe",
     SearchMode.THEMATIC_SEARCH),
    ("What denominations were issued in 1960?", SearchMode.CURRENCY_OVERVIEW, SearchMode.IDENTIFICATION, (),
     "describe", SearchMode.CURRENCY_OVERVIEW),
    ("I'm just curious", SearchMode.THEMATIC_SEARCH, SearchMode.IDENTIFICATION, ("eagle",), "change_search_mode",
     SearchMode.THEMATIC_SEARCH),
    # An overview never silently drops a required theme: it stays a theme search.
    ("Show me all banknotes with bridges", SearchMode.CURRENCY_OVERVIEW, SearchMode.THEMATIC_SEARCH, ("bridge",),
     "describe", SearchMode.THEMATIC_SEARCH),
    # The model's default reading does not undo a theme search; an explicit change of goal does.
    ("I have one with a bridge", SearchMode.IDENTIFICATION, SearchMode.THEMATIC_SEARCH, ("bridge",), "describe",
     SearchMode.THEMATIC_SEARCH),
    ("I have one with a bridge", SearchMode.IDENTIFICATION, SearchMode.THEMATIC_SEARCH, ("bridge",),
     "change_search_mode", SearchMode.IDENTIFICATION),
])
def test_search_mode(message, proposed, mode, themes, intent, expected):
    assert turn(message, proposed=proposed, mode=mode, themes=themes, intent=intent).objective.mode == expected


@pytest.mark.parametrize("message, expected", [
    ("  NO   preference!! ", "unrestricted"),
    ("Either.", "unrestricted"),
    ("I can’t remember", "unknown"),
    ("No clue.", "unknown"),
    ("No, it has a blue border", None),
    ("I don't know the year but the reverse has a lighthouse", None),
])
def test_short_answers_do_not_swallow_new_clues(message, expected):
    assert bare_reply(message) == expected


def test_a_bare_reply_answers_the_asked_field_even_when_misread():
    result = turn("any", CriteriaUpdate(removed_features=["cow"], unrestricted_fields=["country"]),
                  proposed=SearchMode.CURRENCY_OVERVIEW, asked=["denomination"], themes=("cow",),
                  before=SearchCriteria(countries=["in"]))
    assert result.objective.statuses["denomination"] == "unrestricted"
    assert result.criteria.countries == ["in"] and result.objective.mode == SearchMode.IDENTIFICATION
    assert result.objective.required_themes() == ["cow"]


def test_a_reply_with_a_new_clue_keeps_the_clue():
    update = CriteriaUpdate(unknown_fields=["period"],
                            sides=[SideDescription(claimed_side="reverse", features=["lighthouse"])])
    result = turn("I don't know the year but the reverse has a lighthouse", update, asked=["period"])
    assert result.objective.statuses["period"] == "unknown"
    assert result.objective.required_themes() == ["lighthouse"]


def test_worldwide_and_repeated_synonyms_do_not_duplicate_fields():
    update = CriteriaUpdate(unrestricted_fields=["country", "period", "period", "material", "country"])
    result = turn("Worldwide, any year, any date, any metal, any country", update,
                  before=SearchCriteria(countries=["de"], year_from=1960, year_to=1960))
    assert result.changes["relaxed"] == ["country", "period", "material"]
    assert result.criteria.countries == [] and result.criteria.year_from is None
    assert not result.changes.get("unknown")


def test_forgetting_a_preference_is_distinct_from_excluding_a_design():
    update = CriteriaUpdate(removed_features=["eagle"], excluded_features=["oak leaves"])
    result = turn("Forget the eagle and show coins without oak leaves", update, themes=("eagle",))
    statuses = {t.term: t.status for t in result.objective.themes}
    assert "eagle" not in statuses and statuses["oak leaves"] == "excluded"
    assert result.changes["themes_removed"] == ["eagle"] and result.changes["themes_excluded"] == ["oak leaves"]
