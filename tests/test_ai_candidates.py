"""AI suggestions as first-class results, with optional catalog verification (offline; no network, no paid model).

Our model's hypotheses are results in their own right: shown as cards even without a catalog match, with a stable
id of their own, never with an invented N#, link or verification. The customer may check ONE suggestion in the
catalog (one targeted request, or none when that page is still in short-term memory); the card is updated in place.
Every catalog call is counted by family, so each test states what it may cost.
"""

import json

import pytest

from app.agent import countries, lookup
from app.agent.schemas import CatalogIds, Identification, ItemDetails, ResultRef, SearchCriteria, ai_id
from app.agent.service import ChatStateError
from app.domain.objective import SearchMode, SearchObjective
from app.domain.ranking import Code
from app.services import evaluation, search_results
from tests.test_scenarios import FIXTURE, FixtureCatalog

ELEPHANTS = {"sides": [{"features": ["elephants"]}]}


@pytest.fixture
def fx(chat):  # the synthetic catalog of tests/test_scenarios.py, counting every request
    catalog = FixtureCatalog(FIXTURE)
    chat.graph_deps.catalog = catalog
    chat.service._catalog = catalog
    chat.fixture = catalog
    return chat


def rupees(value, **extra):
    return Identification(title=f"{value} Rupees (hypothesis)", country="India", denomination=str(value),
                          currency="Rupees", year_from=2000, year_to=2010, reverse="elephant",
                          description="Scripted.", **extra)


def elephant_note(country, value, currency):
    return Identification(title=f"{value} {currency}, {country} (hypothesis)", country=country,
                          denomination=str(value), currency=currency, year_from=2000, year_to=2010,
                          reverse="elephant", description="Scripted.")


def results(fx) -> list[ResultRef]:
    return [ResultRef(**r) for r in fx.state()["results"]]


def revision(fx) -> int:
    return fx.state()["published_revision"]


def text(reply) -> str:
    return "\n".join(m["text"] for m in reply["messages"])


# --- Mixed result sources ---------------------------------------------------------------------------------------------
def test_five_hypotheses_and_one_catalog_match_give_five_cards_from_one_request(fx):
    fx.start()
    fx.brain.identifications = [rupees(7), rupees(25), rupees(10), rupees(2), rupees(3)]  # only 10 is in the catalog
    reply = fx.say("Indian banknotes with elephants", intent="describe", search_mode="thematic_search",
                   criteria_update={"place": "India", **ELEPHANTS})
    refs = results(fx)
    assert fx.fixture.requests == 1 and len(refs) == 5
    assert [r.number for r in refs] == [1, 2, 3, 4, 5]
    # The model's order of relevance: the catalog-matched hypothesis keeps its place (third).
    assert [r.identification.denomination for r in refs] == ["7", "25", "10", "2", "3"]
    matched = refs[2]
    assert matched.source == "catalog" and matched.id == "fx-in-10" and matched.numista_id == "N#fx-in-10"
    for ref in refs[:2] + refs[3:]:
        assert ref.source == "ai" and ref.id.startswith("ai-") and ref.ai_only
        assert ref.numista_id == "" and ref.url is None and ref.verification == "unverified"
    picker = reply["messages"][0]["picker"]
    sources = [item["source"] for item in picker["items"]]
    assert sources[2].startswith("Source: ") and "Numista · N#fx-in-10" in sources[2]
    assert all("Numista" not in s and "not verified" in s for s in sources[:2] + sources[3:])
    assert [item["checkable"] for item in picker["items"]] == [True, True, False, True, True]


def test_a_catalog_match_does_not_verify_every_claim(fx):
    fx.start()
    fx.brain.identifications = [rupees(10)]
    fx.say("Indian banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", **ELEPHANTS})
    [ref] = results(fx)
    assert ref.source == "catalog" and ref.theme_status in ("hypothesis", "reference")  # a summary shows no design
    assert "what is shown" not in ref.checked  # the theme is never confirmed by a summary


def test_plausible_suggestions_stay_when_the_catalog_lookup_finds_nothing(fx):
    fx.start()
    fx.brain.identifications = [elephant_note("Kenya", 1000, "Shillings"), elephant_note("Kenya", 500, "Shillings")]
    reply = fx.say("Kenyan banknotes with elephants", intent="describe", search_mode="thematic_search",
                   criteria_update={"place": "Kenya", **ELEPHANTS})
    refs = results(fx)
    assert fx.fixture.requests == 1  # the Kenya page: nothing there in the fixture
    assert [r.source for r in refs] == ["ai", "ai"] and fx.state()["search_outcome"] == "ai_only"
    assert "not verified" in text(reply) and "Numista ·" not in text(reply)


def test_identification_shows_suggestions_only_without_a_catalog_result(fx):
    fx.start(era="historical")
    fx.brain.identifications = [Identification(title="1 Ruble 1961, Soviet Union", country="Soviet Union",
                                               denomination="1", currency="Rubles", year_from=1961, year_to=1961,
                                               description="Scripted.")]
    reply = fx.say("A Russian note from 1961", intent="describe",
                   criteria_update={"place": "Russia", "year_from": 1961, "year_to": 1961})
    [ref] = results(fx)
    assert ref.source == "ai" and ref.numista_id == "" and ref.url is None
    assert "Numista ·" not in text(reply)


def test_identification_with_a_catalog_result_adds_no_suggestion_cards(fx):
    fx.start(era="modern")
    fx.brain.identifications = [rupees(10), rupees(7)]
    fx.say("An Indian note from 2005", intent="describe",
           criteria_update={"place": "India", "year_from": 2005, "year_to": 2005})
    refs = results(fx)
    assert refs and all(r.source == "catalog" for r in refs)
    assert fx.fixture.calls["browse"] + fx.fixture.calls["number"] + fx.fixture.calls["search"] == 1


# --- Deduplication, stable identity, contradictions -------------------------------------------------------------------
def test_the_same_claim_is_one_card_with_a_stable_id(fx):
    fx.start()
    twin = rupees(7)
    fx.brain.identifications = [twin, twin.model_copy(), rupees(25)]
    fx.say("Indian banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", **ELEPHANTS})
    refs = [r for r in results(fx) if r.source == "ai"]  # (our sourced notes may add a catalog-matched one)
    assert [r.id for r in refs] == [ai_id(twin), ai_id(rupees(25))]
    assert ai_id(rupees(7)) == ai_id(twin)  # the same claim, the same identity in a later list
    assert ai_id(rupees(7)) != ai_id(rupees(25))


def test_contradicted_suggestions_are_not_offered():
    criteria = SearchCriteria(countries=["in"], year_from=2000, year_to=2010, excluded_countries=["ke"],
                              denomination="10 Rupees")
    objective = SearchObjective(mode=SearchMode.IDENTIFICATION)
    assert search_results.candidate_conflicts(rupees(10), criteria, objective) == []
    assert "face value" in search_results.candidate_conflicts(rupees(7), criteria, objective)
    assert "a country you ruled out" in search_results.candidate_conflicts(
        elephant_note("Kenya", 10, "Shillings"), criteria, objective)
    assert "country" in search_results.candidate_conflicts(elephant_note("Thailand", 10, "Baht"), criteria, objective)
    old = rupees(10).model_copy(update={"year_from": 1950, "year_to": 1955})
    assert "years" in search_results.candidate_conflicts(old, criteria, objective)
    # A related issuer (predecessor or successor) is no contradiction.
    british = rupees(10).model_copy(update={"country": "British India"})
    assert "country" not in search_results.candidate_conflicts(british, criteria, objective)


def test_a_suggestion_without_the_theme_asked_for_is_not_shown(fx):
    fx.start()
    plain = rupees(7).model_copy(update={"reverse": "a tractor", "title": "7 Rupees, tractor"})
    fx.brain.identifications = [plain, rupees(25)]
    fx.say("Indian banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", **ELEPHANTS})
    assert [r.identification.denomination for r in results(fx) if r.source == "ai"] == ["25"]


# --- Explicit verification --------------------------------------------------------------------------------------------
def test_checking_a_suggestion_costs_one_request_and_updates_that_card_in_place(fx):
    fx.start()
    fx.brain.identifications = [elephant_note("Kenya", 1000, "Shillings"), rupees(10)]
    fx.say("banknotes with elephants", intent="describe", search_mode="thematic_search", criteria_update=ELEPHANTS)
    before = results(fx)
    assert fx.fixture.requests == 1 and [r.source for r in before] == ["ai", "ai"]  # the Kenya page only
    india = before[1]
    reply = fx.service.verify("user-1", fx.id, 2, revision(fx))
    after = results(fx)
    assert fx.fixture.requests == 2 and fx.fixture.calls["search"] == 0  # one targeted page, never a text search
    assert len(after) == 2 and [r.id for r in after] == [r.id for r in before]  # no duplicate, same identity
    checked = after[1]
    assert checked.number == 2 and checked.id == india.id and checked.source == "ai"
    assert checked.catalog_check == "matched" and checked.catalog_item == "fx-in-10"
    assert checked.numista_id == "N#fx-in-10"  # (the fixture's made-up ids get no link)
    assert "face value" in checked.checked and not checked.conflicts
    unrelated = after[0].model_dump(exclude={"revision"})
    assert unrelated == before[0].model_dump(exclude={"revision"})
    assert "Numista · N#fx-in-10" in text(reply) and "does not confirm everything" in text(reply)
    fx.say("which one is older?", intent="question", refers_to_all=True)  # the check's reply is in the history
    model_inputs = json.dumps(fx.brain.seen + [str(m.content) for m in fx.qa.payloads[-1]["messages"]])
    assert "fx-in-10" not in model_inputs and "a catalog record" in model_inputs
    with pytest.raises(ChatStateError):  # checked once; a second click makes no request
        fx.service.verify("user-1", fx.id, 2, revision(fx))
    assert fx.fixture.requests == 2


def test_checking_a_suggestion_whose_page_was_already_read_makes_no_request(fx):
    fx.start()
    fx.brain.identifications = [rupees(10), rupees(7)]
    fx.say("Indian banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", **ELEPHANTS})
    refs = results(fx)
    seven = next(r for r in refs if r.source == "ai")
    fx.service.verify("user-1", fx.id, seven.number, revision(fx))
    checked = next(r for r in results(fx) if r.id == seven.id)
    assert fx.fixture.requests == 1  # the India page from short-term memory
    assert checked.catalog_check == "not_found" and checked.numista_id == "" and checked.url is None
    assert fx.state()["last_verify"]["reused"] is True


def test_a_catalog_result_cannot_be_checked_again(fx):
    fx.start()
    fx.brain.identifications = [rupees(10)]
    fx.say("Indian banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", **ELEPHANTS})
    with pytest.raises(ChatStateError):
        fx.service.verify("user-1", fx.id, 1, revision(fx))
    assert fx.fixture.requests == 1


def test_more_details_of_a_suggestion_cost_nothing_and_figures_need_a_catalog_record(fx):
    fx.start()
    fx.brain.identifications = [elephant_note("Kenya", 1000, "Shillings")]
    fx.say("Kenyan banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "Kenya", **ELEPHANTS})
    details = fx.service.details(fx.id, 1, "user-1", revision(fx))
    assert details["ai"] is True and ["Face value (our AI)", "1000"] in details["more"]
    with pytest.raises(ChatStateError):
        fx.service.printing_figures(fx.id, 1, "user-1", revision(fx))
    assert fx.fixture.requests == 1


# --- Saving -----------------------------------------------------------------------------------------------------------
def test_an_unverified_suggestion_is_saved_with_its_status_and_removed_by_its_own_id(fx):
    fx.start()
    fx.brain.identifications = [rupees(10), rupees(7)]
    fx.say("Indian banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", **ELEPHANTS})
    refs = results(fx)
    seven = next(r for r in refs if r.source == "ai")
    ten = next(r for r in refs if r.source == "catalog")
    fx.service.mark_mine("user-1", fx.id, seven.number, revision(fx))
    fx.service.mark_mine("user-1", fx.id, ten.number, revision(fx))
    [entry] = fx.service.found("user-1")
    saved = {item.item_id: item for item in entry.items}
    assert saved[seven.id].numista_id == "" and saved[seven.id].url is None
    assert saved[seven.id].status == "AI suggestion, not verified in the catalog"
    assert saved[ten.id].numista_id == "N#fx-in-10" and saved[ten.id].status == ""
    fx.service.remove_from_found("user-1", fx.id, item_id=seven.id)
    [entry] = fx.service.found("user-1")
    assert [item.item_id for item in entry.items] == [ten.id]


def test_a_checked_suggestion_updates_its_saved_row_without_a_new_one(fx):
    fx.start()
    fx.brain.identifications = [elephant_note("Kenya", 1000, "Shillings"), rupees(10)]
    fx.say("banknotes with elephants", intent="describe", search_mode="thematic_search", criteria_update=ELEPHANTS)
    india = results(fx)[1]
    fx.service.mark_mine("user-1", fx.id, 2, revision(fx))
    fx.service.verify("user-1", fx.id, 2, revision(fx))
    rows = [r for r in fx.store.of_chat(fx.id) if r.item_id == india.id]
    assert len(rows) == 1 and rows[0].numista_id == "N#fx-in-10" and rows[0].visible
    assert rows[0].status == "AI suggestion, matched in the catalog by your check"


# --- Search behaviour and request limits ------------------------------------------------------------------------------
def test_broad_discovery_shows_examples_first_and_offers_the_place_afterwards(fx):
    fx.start()
    fx.brain.identifications = [elephant_note("Kenya", 1000, "Shillings"), rupees(10)]
    reply = fx.say("banknotes with elephants", intent="describe", search_mode="thematic_search",
                   criteria_update=ELEPHANTS)
    assert fx.state()["objective"]["asked"] == []  # no question before the examples
    assert len(results(fx)) == 2 and "country or region" in text(reply)


def test_never_more_than_one_automatic_request_however_many_suggestions(fx):
    fx.start()
    fx.brain.identifications = [elephant_note("Kenya", 1000, "Shillings"), elephant_note("Thailand", 100, "Baht"),
                                rupees(10), elephant_note("Germany", 10, "Mark"), elephant_note("Belarus", 5, "Rubles")]
    fx.say("banknotes with elephants", intent="describe", search_mode="thematic_search", criteria_update=ELEPHANTS)
    assert fx.fixture.requests == 1 and len(results(fx)) == 5


def test_a_general_question_goes_to_the_qa_agent_as_asked(fx):
    fx.start()
    reply = fx.say("What does 'uncirculated' mean for a banknote?", intent="question")
    assert text(reply) == "qa answer" and fx.fixture.requests == 0 and fx.brain.identify_calls == 0
    asked = [str(m.content) for m in fx.qa.payloads[-1]["messages"]]
    assert "What does 'uncirculated' mean for a banknote?" in asked
    assert fx.qa.contexts[-1].general is True and fx.qa.contexts[-1].numbers == ()


def test_the_qa_agent_answers_a_general_question_without_items():
    from langchain_core.messages import AIMessage, HumanMessage

    from app.agent.middleware import QAContext
    from app.agent.qa_agent import build_qa_agent
    from app.tools import build_registry
    from tests.test_middleware import FakeToolModel

    agent = build_qa_agent(FakeToolModel(messages=iter([AIMessage("It means never used.")])), build_registry())
    general = QAContext(kind="banknote", numbers=(), general=True)
    messages = agent.invoke({"messages": [HumanMessage("What does uncirculated mean?")]}, context=general)["messages"]
    assert messages[-1].content == "It means never used."


def test_the_customers_historical_issuer_is_looked_up_with_the_models_successor():
    criteria = SearchCriteria(countries=["soviet_union"], year_from=1961, year_to=1961)
    candidate = Identification(title="1 Ruble 1961", country="Russia", denomination="1", currency="Rubles",
                               year_from=1961, year_to=1961, description="Scripted.")
    plans = lookup.plan_searches("banknote", [candidate], criteria,
                                 lambda text, a, b: countries.find_places(text).countries, [])
    by_country = next(p for p in plans if p.method == lookup.BY_COUNTRY)
    assert by_country.codes[0] == "soviet_union" and "ru" in by_country.codes


def test_a_country_page_is_narrowed_to_the_face_value_the_hypotheses_share():
    def ukraine(denomination):
        return Identification(title=f"{denomination}, Ukraine", country="Ukraine", denomination=denomination,
                              currency="hryvnia", description="Read from the photo.")
    resolve = lambda text, a, b: countries.find_places(text).countries  # noqa: E731
    criteria = SearchCriteria(countries=["ua"], denomination="10 hryven")
    [by_country] = [p for p in lookup.plan_searches("banknote", [ukraine("10 hryven")], criteria, resolve, [])
                    if p.method == lookup.BY_COUNTRY]
    assert by_country.value == "10"
    for named in (None, "20 hryven"):  # no face value named (a thematic search), or another one: the whole page
        [plain] = [p for p in lookup.plan_searches("banknote", [ukraine("10 hryven")],
                                                   SearchCriteria(countries=["ua"], denomination=named), resolve, [])
                   if p.method == lookup.BY_COUNTRY]
        assert plain.value is None
    for unclear in ("10 Millionen Mark", "1/2", "1,000", "½", "0.5", "hryven", "", "10 thousand"):
        assert lookup.shared_face_value([ukraine(unclear)]) is None, unclear
    assert lookup.shared_face_value([ukraine("5"), ukraine("5 hryven")]) == "5"
    assert lookup.shared_face_value([ukraine("5 hryven"), ukraine("10 hryven")]) is None  # one page for both


# --- Ranking keeps categories, materials and preferences ------------------------------------------------------------
def _item(title, **extra):
    return ItemDetails(id="fx-x", kind="banknote", title=title, country="India", years="2005", denomination="10",
                       currency="Rupees", catalog_ids=CatalogIds(numista="N#fx-x"), short_description="",
                       obverse=extra.get("obverse", ""), reverse=extra.get("reverse", ""))


def test_a_stated_category_and_a_preferred_theme_count_as_evidence_only_when_they_match():
    criteria = SearchCriteria(countries=["in"], category="commemorative")
    [ranked], _ = evaluation.evaluate([(_item("10 Rupees commemorative"), None, 0)], criteria, [], "banknote")
    assert Code.DETAIL_MATCH in ranked.evidence
    [plain], _ = evaluation.evaluate([(_item("10 Rupees"), None, 0)], criteria, [], "banknote")
    assert Code.DETAIL_MATCH not in plain.evidence and plain.verification != "contradicted"
    [liked], _ = evaluation.evaluate([(_item("10 Rupees", reverse="a tiger"), None, 0)], SearchCriteria(), [],
                                     "banknote", preferred_themes=["tiger"])
    assert Code.PREFERENCE_MATCH in liked.evidence


# --- Regressions: validation of suggestions against the customer's facts ------------------------------------------
IDENTIFY = SearchObjective(mode=SearchMode.IDENTIFICATION)


def _note(country, value="100", currency="Rubles", years=(1961, 1961), **extra):
    return Identification(title=f"{value} {currency}, {country}", country=country, denomination=value,
                          currency=currency, year_from=years[0], year_to=years[1], description="Scripted.", **extra)


def test_a_successor_never_stands_in_for_a_historical_issuer_the_customer_named():
    soviet = SearchCriteria(countries=["soviet_union"], year_from=1961, year_to=1961)
    assert "country" in search_results.candidate_conflicts(_note("Russia", years=(1993, 1995)), soviet, IDENTIFY)
    assert search_results.candidate_conflicts(_note("Soviet Union"), soviet, IDENTIFY) == []
    east = SearchCriteria(countries=["east_germany"])
    modern = _note("Germany", "500", "Mark", (2002, 2002))
    assert "country" in search_results.candidate_conflicts(modern, east, IDENTIFY)


def test_a_predecessor_of_a_current_country_stays_plausible():
    russia = SearchCriteria(countries=["ru"], year_from=1961, year_to=1961)
    assert search_results.candidate_conflicts(_note("Soviet Union"), russia, IDENTIFY) == []


def test_currency_and_catalogue_number_contradictions_are_found():
    yen = SearchCriteria(countries=["jp"], currency="yen")
    assert "currency" in search_results.candidate_conflicts(_note("Japan", "1000", "Dollars", (2004, 2004)), yen,
                                                         IDENTIFY)
    marks = SearchCriteria(denomination="500 Mark")
    assert "currency" in search_results.candidate_conflicts(_note("Canada", "500", "Dollars", (2004, 2004)), marks,
                                                         IDENTIFY)
    numbered = SearchCriteria(countries=["in"], catalog_number="P-89")
    other = rupees(10, pick="P-102")
    assert "catalogue number" in search_results.candidate_conflicts(other, numbered, IDENTIFY)
    assert search_results.candidate_conflicts(rupees(10, pick="P-89"), numbered, IDENTIFY) == []


def test_missing_evidence_and_soft_fields_are_no_contradiction():
    yen = SearchCriteria(countries=["jp"], currency="yen", denomination="1000", year_from=2004, year_to=2004)
    vague = Identification(title="A Japanese note", country="Japan", description="Scripted.")
    assert search_results.candidate_conflicts(vague, yen, IDENTIFY) == []
    unsure = SearchObjective(mode=SearchMode.IDENTIFICATION, statuses={"country": "uncertain"})
    soviet = SearchCriteria(countries=["soviet_union"])
    assert search_results.candidate_conflicts(_note("Russia", years=(1993, 1995)), soviet, unsure) == []


def test_a_contradicted_suggestion_is_not_shown_in_a_search(fx):
    fx.start(era="unknown")
    fx.brain.identifications = [_note("Germany", "500", "Mark", (1960, 1980)), _note("East Germany", "500", "Mark",
                                                                                   (1985, 1985))]
    fx.say("A 500 mark note from East Germany", intent="describe",
           criteria_update={"place": "East Germany", "denomination": "500 Mark"})
    assert [r.identification.country for r in results(fx) if r.source == "ai"] == ["East Germany"]


# --- Regressions: deduplication by the whole claim, never by the title alone --------------------------------------
def test_two_items_that_share_a_title_are_two_suggestions(fx):
    fx.start()
    india = rupees(10).model_copy(update={"title": "10 Rupees, elephant"})
    nepal = india.model_copy(update={"country": "Nepal", "currency": "Rupees"})
    later = india.model_copy(update={"year_from": 2015, "year_to": 2020})
    fx.brain.identifications = [india, nepal, later, india.model_copy()]  # the last one is a true duplicate
    fx.say("banknotes with elephants", intent="describe", search_mode="thematic_search", criteria_update=ELEPHANTS)
    refs = results(fx)  # the 2000 India claim is matched to the catalog record of the India page
    claims = [(r.identification.country, r.identification.year_from) for r in refs if r.identification
              and r.identification.title == "10 Rupees, elephant"]
    assert sorted(claims) == sorted([("India", 2000), ("Nepal", 2000), ("India", 2015)])
    assert all(r.shared_hypothesis == 0 for r in refs if r.source == "ai")  # a shared title is not one hypothesis


def test_the_identity_covers_catalogue_numbers():
    assert ai_id(rupees(10, pick="P-89")) != ai_id(rupees(10, pick="P-102"))
    assert ai_id(rupees(10, pick="P-89")) == ai_id(rupees(10, pick="P-89"))


# --- Regressions: a successful empty answer is never requested again -----------------------------------------------
def test_checking_a_suggestion_whose_page_came_back_empty_makes_no_request(fx):
    fx.start()
    fx.brain.identifications = [elephant_note("Kenya", 1000, "Shillings"), elephant_note("Kenya", 500, "Shillings")]
    fx.say("Kenyan banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "Kenya", **ELEPHANTS})
    assert fx.fixture.requests == 1 and fx.state()["searched_pages"]  # the empty Kenya page is remembered
    fx.service.verify("user-1", fx.id, 1, revision(fx))
    assert fx.fixture.requests == 1 and fx.state()["last_verify"]["reused"] is True
    assert results(fx)[0].catalog_check == "not_found"


def overview_twice(fx, country, place, words):
    """The overview, then one specific note (identification), then the overview again: it is run a second time."""
    from app.agent.schemas import CurrencyOverview

    fx.brain.overview_info = CurrencyOverview(country=country, currency=words[0], catalog_words=words)
    fx.start()
    fx.say(f"show me all {place} banknotes", intent="describe", search_mode="currency_overview",
           criteria_update={"place": country})
    first = fx.fixture.calls["browse"]
    fx.say("the 10 note", intent="describe", criteria_update={"denomination": "10"})
    between = fx.fixture.calls["browse"]
    reply = fx.say(f"show me all {place} banknotes after all", intent="describe", search_mode="currency_overview",
                   criteria_update={"withdrawn_fields": ["denomination"], "unknown_fields": ["denomination"]})
    return first, between, reply


def test_an_empty_currency_overview_is_not_requested_again(fx):
    first, between, _ = overview_twice(fx, "Kenya", "Kenyan", ["Shilling", "Shillings"])
    assert first == 1 and fx.state()["last_search"].get("reused") is True
    assert fx.fixture.calls["browse"] == between


def test_a_repeated_currency_overview_comes_from_short_term_memory(fx):
    first, between, reply = overview_twice(fx, "India", "Indian", ["Rupee", "Rupees"])
    assert first == 1 and fx.state()["last_search"].get("reused") is True
    assert fx.fixture.calls["browse"] == between and reply["messages"][-1]["picker"]["items"]


def test_a_record_the_catalog_says_does_not_exist_is_not_asked_for_again(fx, monkeypatch):
    fx.start()
    fx.brain.identifications = [rupees(10)]
    fx.say("Indian banknotes with elephants", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", **ELEPHANTS})
    ref = next(r for r in results(fx) if r.source == "catalog")
    summary = fx.memory.get(fx.id, ref.catalog_key).model_copy(update={"record": "summary"})
    fx.memory.put(fx.id, [summary])
    monkeypatch.setattr(fx.fixture, "_items", {})  # the catalog now answers "no such record"
    before = fx.fixture.calls["details"]
    for _ in range(3):
        fx.service.details(fx.id, ref.number, "user-1", revision(fx))
    assert fx.fixture.calls["details"] == before + 1


# --- The extended evaluation's observation of real service output ------------------------------------------------
def test_the_extended_scorer_reads_ai_cards_from_the_real_reply(fx):
    from tests.live.extended import checks

    fx.start()
    fx.brain.identifications = [elephant_note("Kenya", 1000, "Shillings"), rupees(10)]
    reply = fx.say("banknotes with elephants", intent="describe", search_mode="thematic_search",
                   criteria_update=ELEPHANTS)
    observed = checks.observe(fx.state(), reply, {"browse": 1})
    ids = [r.id for r in results(fx)]
    assert observed["shown"] == ids and observed["sources"] == ["ai", "ai"] and observed["fabricated"] == []
    assert observed["claims"][ids[0]]["country"] == "Kenya" and observed["claims"][ids[1]]["reverse"] == "elephant"
    fx.service.verify("user-1", fx.id, 2, revision(fx))
    checked = checks.observe(fx.state(), {"messages": [fx.service.history(fx.id)[-1]]}, {"browse": 1})
    assert checked["shown"][1] == "fx-in-10" and checked["sources"] == ["ai", "catalog"]


# --- Regression: a decimal face value never raises (extended scenario E07) ---------------------------------------
def test_a_decimal_face_value_is_read_and_never_taken_for_a_year():
    from app.domain.denomination import face_value

    assert face_value("0.25 dinar") == face_value("1/4 dinar") == 0.25
    assert face_value("2,50 euro") == 2.5 and face_value("1000 yen 1992") == 1000
    criteria = SearchCriteria(denomination="0.25 dinar")
    quarter = Identification(title="1/4 Dinar", country="Bahrain", denomination="0.25", currency="Dinar",
                             description="Scripted.")
    assert search_results.candidate_conflicts(quarter, criteria, IDENTIFY) == []
