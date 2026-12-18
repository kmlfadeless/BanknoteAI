"""AI suggestions as first-class results, with optional catalog verification (offline; no network, no paid model).

Our model's hypotheses are results in their own right: shown as cards even without a catalog match, with a stable
id of their own, never with an invented N#, link or verification. The customer may check ONE suggestion in the
catalog (one targeted request, or none when that page is still in short-term memory); the card is updated in place.
Every catalog call is counted by family, so each test states what it may cost.
"""

import pytest

from app.agent import countries, lookup
from app.agent.schemas import CatalogIds, Identification, ItemDetails, ResultRef, SearchCriteria, ai_id
from app.agent.service import ChatStateError
from app.domain.objective import SearchMode, SearchObjective
from app.domain.ranking import Code
from app.services import evaluation, search_flow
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
    assert search_flow.candidate_conflicts(rupees(10), criteria, objective) == []
    assert "face value" in search_flow.candidate_conflicts(rupees(7), criteria, objective)
    assert "a country you ruled out" in search_flow.candidate_conflicts(
        elephant_note("Kenya", 10, "Shillings"), criteria, objective)
    assert "country" in search_flow.candidate_conflicts(elephant_note("Thailand", 10, "Baht"), criteria, objective)
    old = rupees(10).model_copy(update={"year_from": 1950, "year_to": 1955})
    assert "years" in search_flow.candidate_conflicts(old, criteria, objective)
    # A related issuer (predecessor or successor) is no contradiction.
    british = rupees(10).model_copy(update={"country": "British India"})
    assert "country" not in search_flow.candidate_conflicts(british, criteria, objective)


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
