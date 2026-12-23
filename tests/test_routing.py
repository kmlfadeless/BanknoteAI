"""The graph's conditional edges (app/agent/routing.py), one by one: a state in, the next node's name out."""

import inspect
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage
from langgraph.graph import END

from app.agent import routing
from app.agent.schemas import Identification
from app.domain.objective import SearchMode, SearchObjective

NOTE = Identification(title="50 Rubles 1961", country="Soviet Union", denomination="50 rubles", year_from=1961,
                      year_to=1961, description="Ours.").model_dump()
OTHER = Identification(title="5 Dollars", country="Canada", denomination="5 dollars", year_from=2006, year_to=2006,
                       description="Ours.").model_dump()
DETAILS = {"denomination": "50 rubles"}
RESULT = {"id": "n1", "number": 1, "kind": "banknote", "numista_id": "N#1"}
THEMATIC = SearchObjective(mode=SearchMode.THEMATIC_SEARCH).model_dump(mode="json")


def read(intent, **fields):
    """The state's `analysis`: how the current message was read."""
    return {"analysis": {"intent": intent, **fields}}


def decided(action):
    return {"dialogue": {"decision": {"action": action, "fields": []}}}


def deps(model=None, **fields):
    return SimpleNamespace(search_model=model, lazy_pictures=False, **fields)


# --- Where a run starts -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("state, node", [
    ({"messages": []}, "ask_item_kind"),
    ({"phase": "choose_kind"}, "set_item_kind"),
    ({"phase": "choose_era", "period_choice": "modern"}, "set_era"),
    ({"phase": "choose_era"}, "analyze_input"),  # typed instead of a click
    ({"phase": "describe", "method_choice": "photo"}, "set_method"),
    ({"phase": "choose_method", "method_choice": "photo"}, "set_method"),
    ({"phase": "choose_method"}, "analyze_input"),  # an old chat: described at once
    ({"phase": "await_photos", "photo_readings": [{}]}, "read_photos"),
    ({"phase": "describe", "photo_readings": [{}]}, "read_photos"),
    ({"phase": "describe", "photo_readings": [{}], "photo_text": True}, "analyze_input"),  # the words first
    ({"phase": "describe", "photo_readings": [{}], "photo_text": True, "messages": [HumanMessage("зелёная банкнота")]},
     "read_photos"),  # no model call for words in another script
    ({"phase": "await_photos"}, "analyze_input"),
    ({"phase": "choose_period", "period_choice": "old"}, "set_period"),
    ({"phase": "results", "mine_number": 1}, "mark_mine"),
    ({"phase": "selected", "mine_number": 1}, "mark_mine"),  # chats saved earlier
    ({"phase": "results", "not_mine_number": 1}, "not_mine"),
    ({"phase": "results", "goal_request": {"goal": "buy", "number": 1}}, "pursue_goals"),
    ({"phase": "results", "verify_number": 2}, "verify_candidate"),
    ({"phase": "describe", "mine_number": 1}, "analyze_input"),  # a list button without a list
    ({"phase": "describe", "show_held": True, "held_hits": [{"id": "n1"}]}, "rerank_held"),
    ({"phase": "describe", "show_held": True}, "analyze_input"),  # nothing is held any more
    ({"phase": "results", "more_search": True}, "search_more")])
def test_a_run_starts_with_what_came_in(state, node):
    assert routing.route_start({"messages": [HumanMessage("a green note")], **state}) == node


@pytest.mark.parametrize("text, node", [
    ("a green note", "analyze_input"), ("1961", "analyze_input"), ("Grüner Schein", "analyze_input"),
    ("зелёная банкнота", "reply_not_english"), ("緑の紙幣", "reply_not_english"),
    ("it says Національний банк України on it", "analyze_input")])
def test_text_in_another_script_is_answered_without_a_model(text, node):  # English may quote an inscription
    assert routing.route_start({"messages": [HumanMessage(text)], "phase": "describe"}) == node


# --- After the message was read ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("phase, analysis, node", [
    ("results", {"analysis": None}, END),  # it could not be read: answered already
    ("describe", {}, END),
    ("describe", read("not_english"), "reply_not_english"),
    ("results", read("describe", mentions_defect=True), "defect_notice"),
    ("results", read("off_topic"), "reply_off_topic"),
    ("await_photos", read("describe"), "merge_criteria"),  # words instead of the photo asked for
    *[("describe", {"photo_readings": [{}], **words}, "read_photos") for words in (
        {"analysis": None}, read("describe"), read("not_english"), read("off_topic"), read("question"))],
    ("describe", {"photo_readings": [{}], **read("describe", mentions_defect=True)}, "defect_notice"),
    ("describe", read("describe"), "merge_criteria"),
    ("choose_period", read("refine"), "merge_criteria"),
    ("choose_era", read("question"), "answer_question"),
    ("describe", read("question", criteria_update=DETAILS), "note_details"),
    ("describe", read("question", search_mode="thematic_search"), "merge_criteria"),
    ("results", read("question"), "answer_question"),
    ("results", read("select", selected_numbers=[1]), "mark_mine"),
    *[("results", read(intent, criteria_update=DETAILS), "note_details") for intent in routing.KEEPS_DETAILS],
    ("results", read("new_search", criteria_update=DETAILS), "suggest_new_chat")])
def test_a_read_message_goes_to_its_step(phase, analysis, node):
    assert routing.route_after_analysis({"phase": phase, **analysis}) == node


@pytest.mark.parametrize("intent, node", [
    ("new_search", "suggest_new_chat"), ("finish", "finish"), ("reject", "reject_results"),
    ("compare", "answer_question"), ("question", "answer_question"), ("select", "mark_mine"),
    ("describe", "merge_criteria"), ("overview", "merge_criteria"), ("refine", "merge_criteria"),
    ("correct", "merge_criteria"), ("relax_constraint", "merge_criteria"), ("change_search_mode", "merge_criteria")])
def test_after_a_list_the_intent_decides(intent, node):
    state = {"phase": "results", **read(intent)}
    assert routing.route_intent(state) == routing.route_after_note(state) == node


@pytest.mark.parametrize("state, node", [
    ({"considered": [{"id": "n2"}], "search_plans": [{}], "plans_done": []}, "show_considered"),  # free first
    ({"search_plans": [{}, {}], "plans_done": [0]}, "search_more"),
    ({"search_plans": [{}], "plans_done": [0]}, "merge_criteria")])
def test_more_results_come_from_the_page_then_from_another_search(state, node):
    assert routing.route_intent({**read("request_more_results"), **state}) == node


def test_more_results_with_new_details_search_again():
    state = {**read("request_more_results"), "considered": [{"id": "n2"}],
             "dialogue": {"search_again": True, "decision": {"action": "search"}}}
    assert routing.route_after_note(state) == "identify_item"


@pytest.mark.parametrize("state, node", [
    (read("reject") | {"not_mine_number": 1}, "not_mine"),
    (read("reject", criteria_update=DETAILS), "merge_criteria"), (read("reject"), "ask_more_details")])
def test_after_a_rejection(state, node):
    assert routing.route_after_reject(state) == node


# --- The policy's decision --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("action, node", [
    ("ask", "ask_clarification"), ("ask_period", "ask_period"), ("overview", "name_currency"),
    ("acknowledge", "acknowledge"), ("insufficient", "explain_insufficient"), ("search", "identify_item"),
    ("something new", "identify_item")])
def test_the_decision_chooses_the_step(action, node):
    assert routing.route_on_decision(decided(action)) == routing.route_after_period(decided(action)) == node


def test_an_old_item_is_asked_for_its_years_not_for_its_period():
    assert routing.route_on_decision(decided("ask_period") | {"criteria": {"era": "old"}}) == "ask_years"
    assert routing.route_after_period(decided("search") | {"criteria": {"era": "old"}}) == "ask_years"
    known = decided("search") | {"criteria": {"era": "old", "year_from": 1961}}
    assert routing.route_after_period(known) == "identify_item"


HELD = {"held_hits": [{"id": "n1"}], "held_identifications": [NOTE], "item_kind": "banknote"}


@pytest.mark.parametrize("answer, node", [
    ({}, "rerank_held"),
    (read("describe", criteria_update={"sides": [{"features": ["Lenin"]}]}), "rerank_held"),
    (read("correct", criteria_update={"place": "Canada", "denomination": "5 dollars"}), "identify_item")])
def test_an_answer_ranks_the_held_results_unless_it_names_another_item(answer, node):
    criteria = {"countries": ["ca"], "denomination": "5 dollars"} if node == "identify_item" else {}
    assert routing.route_on_decision({**HELD, **decided("search"), **answer, "criteria": criteria}) == node


@pytest.mark.parametrize("state, node", [
    ({"phase": "await_photos"}, END),  # nothing readable: the reply said why
    ({"phase": "describe", "photo_hypotheses": [NOTE]}, "identify_item"),
    ({"phase": "describe", "photo_hypotheses": [NOTE], **HELD}, "rerank_held"),  # the other side of the same item
    ({"phase": "describe", "photo_hypotheses": [OTHER], **HELD}, "identify_item"),  # another item
    ({"phase": "describe", **decided("ask")}, "ask_clarification")])
def test_after_the_photos(state, node):
    assert routing.route_after_photos(state) == node


# --- After a search ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("state, node", [
    ({"search_failed": True, "catalog_hits": [{"id": "n1"}]}, "report_search_error"),
    ({"search_decision": {"outcome": "clarify"}, "agent_question": {"question": "?"}, "catalog_hits": [{}]},
     "ask_clarification"),
    ({"search_decision": {"outcome": "clarify"}}, "report_no_results"),  # the question was refused
    ({"catalog_hits": [{"id": "n1"}]}, "compare_results"),
    ({"identifications": [NOTE]}, "compare_results"),  # our suggestions stay, also without a record
    ({"search_decision": {"outcome": "finished"}}, "report_without_catalog"), ({}, "report_no_results")])
def test_after_a_search(state, node):
    assert routing.route_after_search(state) == node


@pytest.mark.parametrize("state, node", [
    ({"review_next": "search"}, "search_follow_up"),
    ({"review_next": "ask", "agent_question": {"question": "?"}}, "ask_clarification"),
    ({"search_outcome": "empty"}, "report_no_results"),
    ({"search_outcome": "empty", "search_decision": {"outcome": "finished"}}, "report_without_catalog"),
    ({"search_outcome": "unconfirmed", "catalog_hits": [{"id": "n1"}]}, "report_unconfirmed"),
    ({"search_outcome": "strong", "results": [RESULT]}, "name_items"),
    ({"results": [RESULT] * 9}, "ask_clarification"),  # too many to show, and something is worth asking
    ({"results": [RESULT] * 9, "clarification_rounds": 3}, "name_items"),
    ({"results": [RESULT] * 9, "objective": THEMATIC}, "name_items")])
def test_after_the_review(state, node):
    assert routing.route_after_review(state) == node


@pytest.mark.parametrize("review, node", [(True, "review_search"), (False, "name_items")])
def test_an_unclear_result_is_reviewed_first(review, node, monkeypatch):
    asked = []
    monkeypatch.setattr(routing.search_flow, "should_review", lambda *args: asked.append(args) or review)
    given, state = deps(), {"search_outcome": "weak", "results": [RESULT]}
    assert routing.route_after_compare(given, state) == node and asked[0][:2] == (given, state)


# --- Pictures, overviews, goals ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("lazy, overview, node", [
    (False, False, "find_pictures"), (False, True, "find_pictures"),
    (True, False, "present_results"), (True, True, "present_overview")])
def test_pictures_are_searched_now_or_after_the_reply(lazy, overview, node):
    given = deps()
    given.lazy_pictures = lazy
    assert routing.route_after_ranking(given, {"overview": overview}) == node
    shown = "present_overview" if overview else "present_results"
    assert routing.route_after_pictures({"overview": overview}) == shown


@pytest.mark.parametrize("wants, model, node", [
    ({"history": True}, object(), "pursue_goals"), ({"buy": True}, object(), "pursue_goals"),
    ({"history": True}, None, END), ({"history": False, "buy": False}, object(), END), (None, object(), END)])
def test_the_goals_agent_runs_only_with_a_goal_and_a_model(wants, model, node):
    state = {"wants": wants, "results": [{**RESULT, "identification": NOTE}]}
    assert routing.route_after_presenting(deps(model), state) == node
    assert routing.route_after_overview(deps(model), state) == node
    assert routing.route_after_overview(deps(model), {**state, "results": [RESULT]}) == END  # nothing of ours to tell


@pytest.mark.parametrize("route, state, node", [
    (routing.route_after_naming, {"overview_plan": {"codes": ["jp"]}}, "browse_currency"),
    (routing.route_after_naming, {"overview_plan": None}, END),
    (routing.route_after_browse, {"search_failed": True}, "report_search_error"),
    (routing.route_after_browse, {"catalog_hits": [{"id": "n1"}]}, "name_items"),
    (routing.route_after_browse, {"catalog_hits": []}, "report_no_overview")])
def test_the_steps_of_an_overview(route, state, node):
    assert route(state) == node


def test_every_route_is_a_plain_function_of_the_state():
    """No route takes the run's context, a model or a store; those that need the deployment say so."""
    routes = {n: list(inspect.signature(f).parameters) for n, f in vars(routing).items() if n.startswith("route_")}
    assert {n for n, given in routes.items() if given == ["deps", "state"]} == {
        "route_after_compare", "route_after_ranking", "route_after_presenting", "route_after_overview"}
    assert all(given in (["state"], ["deps", "state"]) for given in routes.values()) and len(routes) == 17
