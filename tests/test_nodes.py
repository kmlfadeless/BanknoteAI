"""The graph's nodes (app/agent/nodes/) one at a time: a state and the services in, the state's changes out. How they
follow each other is in test_routing.py and test_graph_wiring.py; whole conversations are in test_graph.py."""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent import render, replies
from app.agent.catalog import CatalogError, DemoCatalog
from app.agent.compare import LocalComparator
from app.agent.dependencies import Dependencies
from app.agent.memory import ShortTermMemory
from app.agent.nodes import answers, clarify, currency, messages, results, search, start
from app.agent.results import InMemoryResultsStore
from app.agent.schemas import CurrencyOverview, Identification, ItemDetails
from app.agent.state import ChatContext
from app.domain.objective import ConstraintStatus, SearchMode, SearchObjective
from app.tools.graph import make_graph_tools
from tests.conftest import FakePictures, FakeQAAgent, ScriptedBrain

RUN = SimpleNamespace(context=ChatContext(user_id="user-1", chat_id="chat-1"))
NOTE = Identification(title="50 Rubles 1961", country="Soviet Union", denomination="50 rubles", year_from=1961,
                      year_to=1961, description="Ours.").model_dump()


@pytest.fixture
def deps():
    return Dependencies(brain=ScriptedBrain(), tools=make_graph_tools(FakePictures()), store=InMemoryResultsStore(),
                        qa_agent=FakeQAAgent(), catalog=DemoCatalog(), memory=ShortTermMemory(ttl_seconds=3600),
                        comparator=LocalComparator())


def state(phase="describe", text="a note", **fields):
    return {"messages": [HumanMessage(text)], "phase": phase, "item_kind": "banknote", **fields}


def said(update):
    [message] = update["messages"]
    return message.text


def ref(number, **fields):
    return {"id": f"n{number}", "number": number, "kind": "banknote", "numista_id": f"N#{number}",
            "url": f"https://en.numista.com/{number}", **fields}


def read(intent, **fields):
    return {"analysis": {"intent": intent, **fields}}


def visible(deps):
    return [r.item_id for r in deps.store.of_chat("chat-1") if r.visible]


def listed(deps, count=3, **fields):
    """A list on screen, saved in Found."""
    given = state("results", results=[ref(n) for n in range(1, count + 1)], result_revision=1, **fields)
    results.present_results(deps, given, RUN)
    return given


# --- start ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("choice, era, status", [
    ("modern", "current", None), ("historical", "old", None), ("old", "old", None),
    ("unknown", "unknown", ConstraintStatus.UNKNOWN)])
@pytest.mark.parametrize("button", [start.set_era, clarify.set_period])
def test_a_period_button_sets_the_era_without_a_model(button, choice, era, status):
    update = button(state("choose_era", period_choice=choice, criteria={"denomination": "50 rubles"}))
    assert update["criteria"]["era"] == era and update["criteria"]["denomination"] == "50 rubles"
    assert update["phase"] == "describe" and update["period_choice"] is None  # used once
    assert SearchObjective(**update["objective"]).statuses.get("period") == status


@pytest.mark.parametrize("choice, phase", [("photo", "await_photos"), ("description", "describe")])
def test_the_method_button(choice, phase):
    update = start.set_method(state(method_choice=choice))
    assert (update["phase"], update["method"], update["method_choice"]) == (phase, choice, None)


# --- messages ---------------------------------------------------------------------------------------------------------
def test_a_read_message_clears_what_belonged_to_the_last_one(deps):
    deps.brain.queue(intent="refine", criteria_update={"denomination": "50 rubles"})
    update = messages.analyze_input(deps, state(search_failed=True, agent_question={"question": "?"}))
    assert update["analysis"]["intent"] == "refine" and "messages" not in update
    assert not update["search_failed"] and update["agent_question"] is update["search_decision"] is None


def test_an_unread_message_is_answered_and_changes_nothing_else(deps, monkeypatch):
    monkeypatch.setattr(deps.brain, "analyze", lambda *args, **kwargs: None)
    update = messages.analyze_input(deps, state())
    assert said(update) == replies.ANALYSIS_FAILED and update["analysis"] is None and len(update) == 2


def test_the_analyzer_is_told_our_names_of_the_listed_items_never_the_catalogue_number(deps):
    deps.brain.queue(intent="question")
    messages.analyze_input(deps, state("results", results=[ref(1, identification=NOTE), ref(2)]))
    assert deps.brain.last_items == "1: 50 Rubles 1961; 2: a catalog item (no name of ours)"


def test_a_defect_is_mentioned_once():
    update = messages.defect_notice(state(**read("describe", mentions_defect=True)))
    assert said(update) == replies.DEFECT_NOTICE and update["analysis"]["mentions_defect"] is False


@pytest.mark.parametrize("change, text, countries, excluded", [
    ({"place": "Ukraine"}, "from Ukraine", ["ua"], []),
    ({"place": "Ukrane"}, "Ukrane", ["ua"], []),  # a misspelling
    ({}, "a note from Ukraine", ["ua"], []),  # left out of the reading
    ({"bought_in": "Ukraine"}, "bought in Ukraine", [], []),  # not where it was issued
    ({"not_place": "Ukraine"}, "not Ukraine", [], ["ua"])])
def test_a_message_is_applied_by_local_code(deps, change, text, countries, excluded):
    update = messages.merge_criteria(deps, state(text=text, **read("describe", criteria_update=change)))
    criteria = update["criteria"]
    assert (criteria["countries"], criteria["excluded_countries"]) == (countries, excluded)


def test_impossible_years_leave_the_period_as_it_was(deps):
    given = state(criteria={"year_from": 1961, "year_to": 1961},
                  **read("correct", criteria_update={"year_from": 2990, "year_to": 2990}))
    criteria = messages.merge_criteria(deps, given)["criteria"]
    assert (criteria["year_from"], criteria["year_to"]) == (1961, 1961)


def test_new_facts_drop_the_hypotheses_made_from_the_old_ones(deps):
    changed = state(identifications=[NOTE], **read("refine", criteria_update={"denomination": "10 rubles"}))
    assert messages.merge_criteria(deps, changed)["identifications"] == []
    same = state(identifications=[NOTE], text="hm", **read("refine"))
    assert "identifications" not in messages.merge_criteria(deps, same)


@pytest.mark.parametrize("intent, again", [("request_more_results", True), ("question", False)])
def test_details_beside_another_intent_are_kept(deps, intent, again):
    update = messages.note_details(deps, state("results", **read(intent, criteria_update={"denomination": "50"})), RUN)
    assert update["criteria"]["denomination"] == "50"
    assert (update["dialogue"]["kept_for"], update["dialogue"]["search_again"]) == (intent, again)


def test_photos_that_show_nothing_usable_are_asked_for_again(deps):
    update = messages.read_photos(deps, state("await_photos", photo_readings=[]))
    assert update["phase"] == "await_photos" and update["photo_readings"] is None and update["messages"]


# --- clarify ----------------------------------------------------------------------------------------------------------
def test_the_search_steps_own_question_is_asked_once(deps):
    update = clarify.ask_clarification(
        deps, state(agent_question={"question": "Is there a train?", "field": "themes"}, clarification_rounds=1), RUN)
    assert said(update) == "Is there a train?" and update["agent_question"] is None
    assert update["clarification_rounds"] == 2 and deps.brain.clarifications == 0


def test_a_question_about_a_known_field_needs_no_model(deps):
    given = state(dialogue={"decision": {"action": "ask", "fields": ["denomination"]}})
    update = clarify.ask_clarification(deps, given, RUN)
    assert said(update) == replies.question_for("denomination", SearchObjective().mode, "banknote")
    assert deps.brain.clarifications == 0 and update["clarification_rounds"] == 1


def test_the_model_asks_when_the_list_is_too_long(deps):
    update = clarify.ask_clarification(deps, state(catalog_hits=[{"id": str(n)} for n in range(9)]), RUN)
    assert said(update).startswith("clarification 1") and deps.brain.clarifications == 1


def test_a_period_question_counts_as_a_round():
    update = clarify.ask_period(state(clarification_rounds=1))
    assert update["phase"] == "choose_period" and update["clarification_rounds"] == 2


# --- search -----------------------------------------------------------------------------------------------------------
def test_hypotheses_come_from_the_customers_typed_words(deps):
    deps.brain.identifications = [Identification(**NOTE)]
    given = state() | {"messages": [HumanMessage("Banknote"), HumanMessage("green, Lenin"), HumanMessage("Number 2")]}
    update = search.identify_item(deps, given, RUN)
    assert [i["title"] for i in update["identifications"]] == ["50 Rubles 1961"]
    assert deps.brain.last_description == "green, Lenin"  # no button label


def test_hypotheses_from_photos_need_no_identification_call(deps):
    update = search.identify_item(deps, state(photo_hypotheses=[NOTE]), RUN)
    assert len(update["identifications"]) == 1 and update["photo_hypotheses"] is None
    assert deps.brain.identify_calls == 0


@pytest.mark.parametrize("node, more", [(search.search_catalog, False), (search.search_more, True)])
def test_a_search_is_one_call_with_the_customers_tools(deps, monkeypatch, node, more):
    calls = []
    monkeypatch.setattr(search.search_flow, "run_search", lambda *args, **kwargs: calls.append((args, kwargs)) or {})
    run = SimpleNamespace(context=ChatContext("user-1", "chat-1", tools=frozenset({"search_catalog"})))
    update = node(deps, state(more_search=True, review={"action": "ask"}), run)
    [(args, kwargs)] = calls
    assert args[2:] == ("user-1", "chat-1", frozenset({"search_catalog"})) and kwargs["more"] is more
    assert update == ({"more_search": None, "photo_conflict": None} if more else {
        "follow_up_done": False, "held_hits": None, "held_identifications": None, "review": None, "review_next": None})


def test_held_results_are_ranked_again_without_a_request(deps):
    update = search.rerank_held(deps, state(show_held=True, held_hits=[{"id": "n1"}], held_identifications=[NOTE]), RUN)
    assert update["catalog_hits"] == [{"id": "n1"}] and update["identifications"] == [NOTE]
    assert update["held_hits"] is update["held_identifications"] is update["show_held"] is None
    assert update["follow_up_done"] is True  # never reviewed twice


def test_items_with_a_name_need_no_model(deps):
    assert search.name_items(deps, state(results=[ref(1, identification=NOTE)]), RUN) == {"naming": {"unnamed": 0}}
    assert deps.brain.overview_calls == 0


def test_an_unnamed_item_is_named_from_our_models_list(deps):
    deps.brain.overview_info = CurrencyOverview(currency="ruble", country="Soviet Union")
    update = search.name_items(deps, state(results=[ref(1)]), RUN)
    assert update["naming"] == {"unnamed": 1, "named": 0, "asked_llm": True, "llm_notes": 0}
    assert deps.brain.overview_calls == 1


# --- results ----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode, found", [(SearchMode.THEMATIC_SEARCH, []), (None, ["n1", "n2", "n3"])])
def test_a_list_is_saved_and_a_thematic_one_waits_for_the_customer(deps, mode, found):
    objective = {"objective": SearchObjective(mode=mode).model_dump(mode="json")} if mode else {}
    listed(deps, **objective)
    assert visible(deps) == found and len(deps.store.of_chat("chat-1")) == 3


def test_mine_keeps_only_those_in_found(deps):
    update = results.mark_mine(deps, listed(deps) | {"mine_number": 2}, RUN)
    assert visible(deps) == update["selected_item_ids"] == ["n2"] and update["mine_number"] is None
    assert update["goal_event"] is None  # no goals in this chat
    [reply] = update["messages"]
    assert "N#" not in render.for_model(reply).text


def test_mine_without_a_known_number_asks_which(deps):
    update = results.mark_mine(deps, listed(deps) | read("select", selected_numbers=[7]), RUN)
    assert said(update) == replies.WHICH_IS_YOURS.format(numbers="1, 2, 3") and visible(deps) == ["n1", "n2", "n3"]


@pytest.mark.parametrize("reading, rejected", [
    ({"selected_numbers": [2]}, ["n2"]), ({"refers_to_all": True}, ["n1", "n2", "n3"]), ({}, [])])  # {}: "not it"
def test_a_rejection_hides_what_it_names(deps, reading, rejected):
    update = results.reject_results(deps, listed(deps) | read("reject", **reading), RUN)
    assert update["rejected_item_ids"] == rejected and set(update["rejected_under"]) == set(rejected)
    assert visible(deps) == [i for i in ("n1", "n2", "n3") if i not in rejected]


def test_not_this_one_about_the_only_result_is_the_button(deps):
    update = results.reject_results(deps, listed(deps, count=1) | read("reject"), RUN)
    assert update["not_mine_number"] == 1 and visible(deps) == ["n1"]  # the not_mine step hides it
    update = results.not_mine(deps, listed(deps, count=1) | update, RUN)
    assert update["rejected_item_ids"] == ["n1"] and update["not_mine_number"] is None and visible(deps) == []


def test_the_others_are_shown_from_short_term_memory_only(deps):
    given = state("results", considered=[{"id": "x1"}, {"id": "gone"}], result_revision=1)
    assert said(results.show_considered(deps, given, RUN)) == replies.NOTHING_ELSE_ON_PAGE  # expired
    deps.memory.put("chat-1", [ItemDetails(
        id="x1", kind="banknote", title="Catalog title", country="Demo Republic", years="1961", denomination="50",
        currency="demo", short_description="Catalog text", obverse="Catalog text", reverse="Catalog text")])
    update = results.show_considered(deps, given, RUN)
    assert [r["id"] for r in update["results"]] == ["x1"] and update["result_revision"] == 2
    assert "Catalog t" not in str(update)  # no catalog data in the state


def test_a_record_that_expires_while_the_page_is_made_is_left_out(deps, monkeypatch):
    item = ItemDetails(id="x2", kind="banknote", title="t", country="c", years="1961", denomination="50", currency="demo",
                       short_description="", obverse="", reverse="")
    asked = iter([item, item, None, item])  # both there when the page is chosen, the first gone when it is written
    monkeypatch.setattr(deps.memory, "get", lambda chat_id, item_id: next(asked))
    given = state("results", considered=[{"id": "x1"}, {"id": "x2"}], result_revision=1)
    assert [(r["id"], r["number"]) for r in results.show_considered(deps, given, RUN)["results"]] == [("x2", 1)]


def test_no_results_offers_another_search_only_when_one_is_left():
    more = results.report_no_results(state(search_plans=[{}], plans_done=[]))
    assert replies.MORE_SEARCH_OFFER in said(more)
    assert replies.MORE_SEARCH_OFFER not in said(results.report_no_results(state()))


# --- currency ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("criteria, statuses, years", [
    ({"year_from": 1990, "year_to": 1990}, {}, [1990, 1990]),
    ({"year_from": 1990, "year_to": 1990}, {"period": "uncertain"}, [1985, 1995]),  # "about 1990"
    ({}, {}, [1961, 1991])])  # our model's years
def test_the_years_of_an_overview(deps, criteria, statuses, years):
    deps.brain.overview_info = CurrencyOverview(currency="ruble", country="Soviet Union", year_from=1961, year_to=1991)
    objective = SearchObjective(statuses=statuses).model_dump(mode="json")
    plan = currency.name_currency(deps, state(criteria=criteria, objective=objective))["overview_plan"]
    assert plan["years"] == years and plan["codes"] == ["soviet_union"]


def test_an_overview_without_a_place_asks_for_it(deps):
    update = currency.name_currency(deps, state())
    assert said(update) == replies.OVERVIEW_NEED_PLACE and update["overview_plan"] is None


PLAN = {"info": None, "country": "Soviet Union", "codes": ["soviet_union"], "years": [1961, 1991]}


def test_a_switched_off_catalog_is_not_asked(deps, monkeypatch):
    monkeypatch.setattr(deps.catalog, "browse", lambda *args: pytest.fail("a request"))
    run = SimpleNamespace(context=ChatContext("user-1", "chat-1", tools=frozenset()))
    update = currency.browse_currency(deps, state(overview_plan=PLAN), run)
    assert update["search_failed"] and update["last_search"]["requests"] == 0


def test_a_catalog_that_fails_is_reported(deps, monkeypatch):
    def fails(*args):
        raise CatalogError("down")
    monkeypatch.setattr(deps.catalog, "browse", fails)
    update = currency.browse_currency(deps, state(overview_plan=PLAN), RUN)
    assert update["search_failed"] and said(results.report_search_error(state(**update))) == update["search_error"]


# --- answers ----------------------------------------------------------------------------------------------------------
def test_the_question_agent_gets_our_facts_and_the_numbers_on_screen(deps):
    given = listed(deps, selected_item_ids=["n2"], pending_question="Which year?")
    update = answers.answer_question(deps, given | read("question", selected_numbers=[1, 9]), RUN)
    assert said(update) == "qa answer" and update["pending_question"] is None
    [context] = deps.qa_agent.contexts
    assert (context.numbers, context.focus_numbers, context.selected_numbers) == ((1, 2, 3), (1,), (2,))
    assert "N#" not in str(context.facts) and "numista.com" not in str(context.facts)


def test_a_question_before_a_list_is_general(deps):
    answers.answer_question(deps, state(**read("question")), RUN)
    [context] = deps.qa_agent.contexts
    assert context.general and context.goals is None and not context.numbers


@pytest.mark.parametrize("reply", [RuntimeError("down"), AIMessage("  ")])
def test_a_failed_answer_keeps_the_open_question(deps, reply):
    def invoke(payload, context):
        if isinstance(reply, Exception):
            raise reply
        return {"messages": [reply]}
    deps.qa_agent = SimpleNamespace(invoke=invoke)
    update = answers.answer_question(deps, state(pending_question="Which year?", **read("question")), RUN)
    assert said(update) == replies.QA_FAILED and "pending_question" not in update


@pytest.mark.parametrize("fields, event", [
    ({"goal_request": {"goal": "buy", "number": 1}}, "customer_asked"), ({"goal_event": "confirmed"}, "confirmed"),
    ({}, "new_list")])
def test_goals_without_a_model_end_and_the_button_is_released(deps, fields, event):
    update = answers.pursue_goals(deps, listed(deps) | fields, RUN)
    assert update == {"goal_request": None, "goal_event": None, "goals": {"outcome": "no_model", "event": event}}
