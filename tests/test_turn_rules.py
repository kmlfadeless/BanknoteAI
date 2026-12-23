"""The rules one message goes through, one at a time: the facts (app/agent/nodes/messages.py), then the objective
(app/services/dialogue.py). Whole messages are in test_replies.py and test_conversation_state.py."""

from types import SimpleNamespace

import pytest

from app.agent import countries
from app.agent.nodes import messages
from app.agent.schemas import CriteriaUpdate, SearchCriteria, SideDescription
from app.domain.objective import ConstraintStatus as S
from app.domain.objective import SearchMode, SearchObjective, ThemeTerm
from app.services import dialogue
from app.tools.graph import make_graph_tools

DEPS = SimpleNamespace(tools=make_graph_tools(None))
IDENTIFY, THEMATIC, OVERVIEW = SearchMode.IDENTIFICATION, SearchMode.THEMATIC_SEARCH, SearchMode.CURRENCY_OVERVIEW


def noted():
    """`changes`, as `apply_turn` starts it."""
    names = ("added", "removed", "relaxed", "relaxed_values", "unknown", "withdrawn", "softened", "confirmed",
             "themes_added", "themes_removed", "themes_excluded", "codes")
    return {name: [] for name in names} | {"mode": None}


def wants(*themes, status=S.REQUIRED, **fields):
    return SearchObjective(themes=[ThemeTerm(term=t, status=status) for t in themes], **fields)


def showing(*features, colors=()):
    return SearchCriteria(sides=[SideDescription(features=list(features), colors=list(colors))])


# --- Facts: period and place ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("update, years, approximate", [
    ({}, (1961, 1961), False), ({"year_from": 1970, "year_to": 1979}, (1970, 1979), True),
    ({"year_from": 1970, "year_to": 1971}, (1970, 1971), False),
    ({"year_from": 2990, "year_to": 2990}, (1961, 1961), False)])  # impossible: the earlier period stays
def test_a_period_replaces_the_earlier_one(update, years, approximate):
    before = SearchCriteria(year_from=1961, year_to=1961)
    given = CriteriaUpdate().model_copy(update=update)  # unchecked: the schema itself drops impossible years
    criteria = messages.with_period(before, before.merged(given), given)
    assert ((criteria.year_from, criteria.year_to), criteria.approximate_years) == (years, approximate)


@pytest.mark.parametrize("update, said, found", [
    ({"place": "Ukraine"}, "from Canada", ["ua"]),  # the reading wins over the words
    ({"place": "Ukrane"}, None, ["ua"]), ({}, "from Ukraine", ["ua"]), ({}, "Ukrane", ["ua"]),
    ({}, None, []), ({"bought_in": "Ukraine"}, "bought in Ukraine", []), ({"not_place": "Ukraine"}, "not Ukraine", []),
    ({"place": "Atlantis"}, "from Ukraine", [])])
def test_where_an_item_is_from(update, said, found):
    places = messages.named_places(DEPS, SearchCriteria(), CriteriaUpdate(**update), said)
    assert places["countries"] == found


def found(*codes, regions=()):
    return {"countries": list(codes), "related_countries": [], "regions": list(regions)}


@pytest.mark.parametrize("before, places, place, expected", [
    ({"countries": ["ca"]}, found("de"), "Germany", (["de"], [], None, "Germany")),
    ({"countries": ["de"], "place_words": "German"}, found("de"), None, (["de"], [], None, "German")),
    ({"countries": ["de"], "place_words": "German"}, found(regions=["europe"]), "Europe",
     (["de"], ["europe"], None, "German; Europe")),  # a restriction next to the issuer
    ({"countries": ["ca"]}, found(regions=["europe"]), "Europe", ([], ["europe"], None, "Europe")),  # another place
    ({"countries": ["ca"]}, found(), "Atlantis", ([], [], "Atlantis", None)),
    ({"countries": ["zero_euro"]}, found("de"), "Germany", (["zero_euro", "de"], [], None, "Germany")),
    ({"countries": ["ca"], "place_words": "Canada"}, found(), None, (["ca"], [], None, "Canada"))])
def test_a_place_replaces_restricts_or_stays(before, places, place, expected):
    before = SearchCriteria(**before)
    now = messages.with_places(before, before.model_copy(deep=True), places, place)
    assert (now.countries, now.regions, now.place_text, now.place_words) == expected


@pytest.mark.parametrize("fields, expected", [
    ({"denomination": "0 euro"}, ["zero_euro"]), ({"denomination": "0 euro", "countries": ["eu"]}, ["zero_euro"]),
    ({"denomination": "0 euro", "countries": ["eu", "de"]}, ["zero_euro", "de"]),
    ({"countries": ["zero_euro", "de"]}, ["zero_euro", "de"]),
    ({"denomination": "5 euro", "countries": ["eu"]}, ["eu"])])
def test_the_issuer_of_a_zero_euro_note(fields, expected):
    assert messages.with_zero_euro_issuer(SearchCriteria(**fields)).countries == expected


def test_related_countries_fit_the_years_of_the_same_message():
    update = CriteriaUpdate(place="Russia", year_from=1961, year_to=1961)
    criteria = messages.merged_facts(DEPS, SearchCriteria(), update, False, None)
    assert criteria.countries == ["ru"] and criteria.related_countries == countries.related_for(["ru"], 1961, 1961)
    assert "soviet_union" in criteria.related_countries


def test_a_country_named_again_is_no_longer_ruled_out():
    before = SearchCriteria(excluded_countries=["de", "ca"])
    criteria = messages.merged_facts(DEPS, before, CriteriaUpdate(place="Germany"), False, None)
    assert criteria.countries == ["de"] and criteria.excluded_countries == ["ca"]


# --- Objective: traits and the proposed mode --------------------------------------------------------------------------
@pytest.mark.parametrize("text, criteria, update, expected, codes", [
    ("polymer notes", {}, {}, ("polymer", []), ["local_material"]),
    ("polymer notes", {}, {"material": "plastic"}, (None, []), []),  # the reading has it
    ("polymer notes", {"material": "paper"}, {}, ("paper", []), []),
    ("round-shaped notes", {}, {}, (None, ["round shape"]), ["local_shape"]),
    ("round-shaped notes", {"other": ["a round note"]}, {}, (None, ["a round note"]), [])])
def test_a_trait_the_reading_left_out(text, criteria, update, expected, codes):
    changes = noted()
    now, given = dialogue.add_local_traits(SearchCriteria(**criteria), CriteriaUpdate(**update), text, changes)
    assert (now.material, now.other) == expected and changes["codes"] == codes
    if codes:  # later rules see it as stated
        assert (given.material, given.other) == (now.material, now.other)


SHOW = "show me polymer banknotes"


@pytest.mark.parametrize("mode, criteria, update, text, proposed, expected", [
    (IDENTIFY, {}, {"material": "polymer"}, SHOW, None, THEMATIC),
    (IDENTIFY, {}, {"material": "polymer"}, SHOW, IDENTIFY, THEMATIC),
    (IDENTIFY, {}, {"material": "polymer"}, "my polymer note", None, None),
    (IDENTIFY, {"denomination": "50"}, {"material": "polymer"}, SHOW, None, None),
    (IDENTIFY, {}, {}, "show me banknotes", None, None),
    (IDENTIFY, {"countries": ["ca"]}, {"category": "tokens"}, "Canada, tokens", OVERVIEW, THEMATIC),
    (OVERVIEW, {"currency": "ruble"}, {"material": "silver"}, "silver ones", None, THEMATIC),
    (OVERVIEW, {}, {"material": "silver"}, "silver ones", None, None),  # no currency to narrow
    (OVERVIEW, {"countries": ["ca"]}, {"material": "silver"}, "mine is silver", IDENTIFY, IDENTIFY)])
def test_examples_of_a_trait_are_a_thematic_search(mode, criteria, update, text, proposed, expected):
    given = (SearchObjective(mode=mode), SearchCriteria(**criteria), CriteriaUpdate(**update), text, proposed)
    assert dialogue.examples_wanted(*given, noted()) == expected


# --- Objective: values and themes -------------------------------------------------------------------------------------
def test_new_restated_and_removed_values():
    before = SearchCriteria(countries=["ca"], currency="dollar", material="paper", catalog_number="P-1")
    now = before.model_copy(update={"countries": ["de"], "catalog_number": None, "other": ["signed"]})
    obj = SearchObjective(statuses={"country": S.UNKNOWN, "currency": S.UNCERTAIN, "material": S.UNCERTAIN})
    update = CriteriaUpdate(place="Germany", currency="dollar", material="paper", uncertain_fields=["material"])
    changes, given = noted(), dialogue.given_fields(obj, before, now)
    dialogue.note_values(obj, before, now, update, given, changes)
    assert changes["added"] == given == ["country"] and changes["confirmed"] == ["currency"]
    assert changes["removed"] == ["catalog_number"] and changes["details"] == ["other"]
    assert obj.statuses == {"material": S.UNCERTAIN}  # restated with a hedge: still a hint


def test_forgetting_part_of_a_theme_drops_it_and_never_the_other_way_round():
    obj, changes = wants("brown cow", "train"), noted()
    criteria = dialogue.remove_themes(obj, showing("brown cow"), ["the electric train", "cows"], changes)
    assert obj.required_themes() == ["train"] and criteria.sides == [] and changes["themes_removed"] == ["cows"]


def test_a_removed_feature_leaves_the_rest_of_its_side():
    criteria = dialogue.remove_themes(wants("cow"), showing("cow", colors=["blue"]), ["cow"], noted())
    [side] = criteria.sides
    assert side.colors == ["blue"] and side.features == []


def test_themes_are_added_once_and_not_when_the_message_forgets_them():
    obj, changes = wants("cow"), noted()
    update = CriteriaUpdate(sides=[{"features": ["Cows", "Lenin", "a red train"]}])
    dialogue.add_themes(obj, update, ["train"], changes)
    assert obj.required_themes() == ["cow", "lenin"] and changes["themes_added"] == ["Lenin"]


def test_an_excluded_word_is_a_country_or_a_theme():
    obj, changes = wants("bird"), noted()
    before = SearchCriteria(countries=["in", "ca"])
    criteria = dialogue.exclude_themes(obj, before, ["India", "Birds", "bird"],
                                       lambda word: ["in"] if word == "India" else [], changes)
    assert criteria.countries == ["ca"] and criteria.excluded_countries == ["in"]
    assert obj.required_themes() == [] and obj.excluded_themes() == ["birds"]
    assert changes["themes_excluded"] == ["Birds"] and changes["codes"] == ["country_excluded"]


# --- Objective: unknown, irrelevant and hedged fields -----------------------------------------------------------------
@pytest.mark.parametrize("asked, update, answer, short, expected", [
    (["period"], {}, "unknown", True, ([], ["period"])), (["period"], {}, "unrestricted", True, (["period"], [])),
    ([], {}, "unknown", True, ([], [])),  # nothing was asked
    ([], {}, "unrestricted", True, (["country", "period", "colors"], [])),  # the open fields; 50 was given
    (["period"], {"unknown_fields": ["country", "period"]}, "unknown", True, ([], ["period"])),  # only what we asked
    (["period"], {"unknown_fields": ["country"]}, "unknown", False, ([], ["country"])),  # a longer message: as named
    ([], {"unrestricted_fields": ["denomination"]}, None, False, (["denomination"], []))])
def test_which_fields_an_answer_is_about(asked, update, answer, short, expected):
    given = (SearchObjective(asked=asked), SearchCriteria(denomination="50"), CriteriaUpdate(**update))
    assert dialogue.answered_fields(*given, answer, short, noted()) == expected


def test_a_field_that_does_not_matter_loses_its_value():
    obj, changes = SearchObjective(), noted()
    given = SearchCriteria(denomination="50", currency="ruble")
    criteria = dialogue.relax_fields(obj, given, ["denomination", "colors", "theme", "denomination"], changes)
    assert criteria.denomination is None and criteria.currency == "ruble"
    assert obj.statuses == {"denomination": S.UNRESTRICTED, "colors": S.UNRESTRICTED}
    assert changes["relaxed"] == ["denomination", "colors"] and changes["relaxed_values"] == ["denomination"]


@pytest.mark.parametrize("criteria, name, unknown, withdrawn", [
    ({}, "period", ["period"], []), ({"year_from": 1961}, "period", [], ["period"]),
    ({"countries": ["ca"]}, "country", [], ["country"]), ({"place_text": "Spitsbergen"}, "country", ["country"], [])])
def test_an_unknown_field_is_noted_and_an_earlier_value_withdrawn(criteria, name, unknown, withdrawn):
    obj, changes = SearchObjective(), noted()
    now = dialogue.withdraw_fields(obj, SearchCriteria(**criteria), [name], changes)
    assert (changes["unknown"], changes["withdrawn"]) == (unknown, withdrawn) and obj.statuses == {name: S.UNKNOWN}
    assert not (now.year_from or now.countries)
    assert now.place_text == criteria.get("place_text")  # words stay as evidence


def test_a_withdrawn_theme_stays_as_a_hint():
    obj, changes = wants("cow"), noted()
    dialogue.withdraw_fields(obj, SearchCriteria(), ["theme"], changes)
    assert obj.preferred_themes() == ["cow"] and obj.statuses == {} and changes["withdrawn"] == ["theme"]


def test_a_hedged_value_becomes_a_hint():
    obj, changes = SearchObjective(), noted() | {"relaxed": ["material"]}
    update = CriteriaUpdate(uncertain_fields=["country", "period", "material"], preferred_fields=["currency"])
    dialogue.soften_hedged(obj, SearchCriteria(countries=["ru"], currency="ruble", material="paper"), update, changes)
    assert obj.statuses == {"country": S.UNCERTAIN, "currency": S.PREFERRED}  # no period given; material is relaxed
    assert changes["softened"] == ["country", "currency"]


@pytest.mark.parametrize("mode, added, required", [
    (IDENTIFY, ["Lenin"], ["cow"]),  # only the theme this message adds
    (IDENTIFY, [], []), (THEMATIC, ["Lenin"], ["cow", "lenin"])])  # a thematic search is about its themes
def test_a_hedged_theme(mode, added, required):
    obj = wants("cow", "lenin", mode=mode)
    dialogue.soften_hedged(obj, SearchCriteria(), CriteriaUpdate(uncertain_fields=["theme"]),
                           noted() | {"themes_added": added})
    assert obj.required_themes() == required


# --- Objective: the mode ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode, proposed, themes, codes, expected", [
    (THEMATIC, None, [], [], ["polymer", "round shape", "ussr"]),
    (IDENTIFY, THEMATIC, [], [], ["polymer", "round shape", "ussr"]),
    (IDENTIFY, THEMATIC, [], ["material_narrows_overview"], ["polymer", "tokens", "round shape", "ussr"]),
    (IDENTIFY, THEMATIC, ["cow"], [], ["cow"]),  # there is a theme already
    (IDENTIFY, None, [], [], []), (THEMATIC, OVERVIEW, [], [], [])])
def test_in_a_thematic_search_without_a_theme_the_trait_is_the_theme(mode, proposed, themes, codes, expected):
    obj = wants(*themes, mode=mode)
    update = CriteriaUpdate(category="tokens", other=["Round  shape"], sides=[{"inscriptions": ["USSR", " "]}])
    dialogue.traits_as_themes(obj, SearchCriteria(material="polymer"), update, proposed, noted() | {"codes": codes})
    assert obj.required_themes() == expected


@pytest.mark.parametrize("mode, stated, statuses", [
    (OVERVIEW, set(), {"denomination": S.PREFERRED}), (OVERVIEW, {"denomination"}, {}), (THEMATIC, set(), {})])
def test_an_earlier_value_does_not_narrow_a_new_overview(mode, stated, statuses):
    obj, changes = SearchObjective(), noted()
    dialogue.switch_mode(obj, SearchCriteria(denomination="50"), mode, stated, changes)
    assert (obj.mode, obj.mode_source, obj.statuses) == (mode, "customer", statuses)
    assert changes["mode"] == {"from": "identification", "to": str(mode)}


# --- The whole turn ---------------------------------------------------------------------------------------------------
def test_a_short_answer_changes_only_what_we_asked():
    """The rules that read new clues do not run for it."""
    update = CriteriaUpdate(removed_features=["cow"], uncertain_fields=["denomination"], unknown_fields=["country"])
    obj, criteria = wants("cow", asked=["period"]), SearchCriteria(denomination="50", countries=["ca"])
    turn = dialogue.apply_turn(obj, criteria, criteria, update, "not sure", THEMATIC, lambda word: [])
    assert turn.objective.required_themes() == ["cow"] and turn.objective.mode == IDENTIFY and turn.criteria == criteria
    assert turn.objective.statuses == {"period": S.UNKNOWN}
    assert turn.changes == {"unknown": ["period"], "codes": ["reply_unknown_for_asked", "short_reply_keeps_mode"]}


def test_a_turn_never_changes_what_it_was_given():
    obj, before = wants("cow", asked=["period"], statuses={"country": S.UNKNOWN}), showing("cow", colors=["blue"])
    update = CriteriaUpdate(place="Canada", removed_features=["cow"], excluded_features=["birds"],
                            unrestricted_fields=["colors"], sides=[{"features": ["Lenin"]}])
    after = before.merged(update).with_place(["ca"], [], [], None)
    given = [x.model_dump_json() for x in (obj, before, after, update)]
    turn = dialogue.apply_turn(obj, before, after, update, "from Canada, with Lenin, not the cow, no birds", None,
                               lambda word: [])
    assert [x.model_dump_json() for x in (obj, before, after, update)] == given
    assert turn.objective.required_themes() == ["lenin"] and turn.objective.excluded_themes() == ["birds"]
    assert turn.objective.asked == [] and turn.objective.statuses == {"colors": S.UNRESTRICTED}


def test_each_rule_reads_what_the_ones_before_it_did():
    """A trait only our own words found makes the search thematic, becomes its theme, and so keeps the new mode."""
    turn = dialogue.apply_turn(SearchObjective(), SearchCriteria(), SearchCriteria(), CriteriaUpdate(),
                               "show me polymer banknotes", IDENTIFY, lambda word: [])
    assert turn.objective.mode == THEMATIC and turn.objective.required_themes() == ["polymer"]
    assert turn.changes["codes"] == ["local_material", "trait_discovery", "trait_is_the_theme"]


def test_a_value_wins_over_the_same_message_calling_its_field_irrelevant():
    update = CriteriaUpdate(denomination="50", unrestricted_fields=["denomination"], unknown_fields=["denomination"])
    turn = dialogue.apply_turn(SearchObjective(), SearchCriteria(), SearchCriteria(denomination="50"), update,
                               "it says 50 but any value is fine", None, lambda word: [])
    assert turn.criteria.denomination == "50" and turn.objective.statuses == {}
