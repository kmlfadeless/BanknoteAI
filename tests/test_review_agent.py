"""The review step after an unclear search (app/agent/review_agent.py): one more search, one question before the
results, or the results as they are. The model chooses; the server checks and runs the choice."""
import json

import pytest
from langchain_core.messages import AIMessage

from app.agent import review_agent
from app.agent.service import ChatStateError
from app.tools.registry import ToolRefused
from tests.test_graph import OUR_50, texts
from tests.test_tools import ScriptedToolModel, call

# Our hypotheses: a 50 with a wrong number guess, and a 5 the catalog has not got; the customer said "5".
HYPOTHESES = [OUR_50.model_copy(update={"title": "50 Demo Dollars (our AI)", "pick": "P-D99"}),
              OUR_50.model_copy(update={"title": "5 Demo Dollars", "denomination": "5", "pick": "P-D98",
                                        "year_from": 1990, "year_to": 1995})]
FIVE = {"place": "Demo Republic", "currency": "Demo Dollar", "era": "unknown", "denomination": "5"}
COUNTRY_PAGE, NUMBER_GUESS = 0, 1  # the search step's options for these hypotheses
QUESTION = "Could you tell me what is shown on the back of your note, or send a photo of it?"


class Steps:
    """The search step chooses `first`; the review step answers with `review(brief)`. Records the review briefs."""

    def __init__(self, first, review):
        self.first, self.review, self.briefs = first, review, []

    def __call__(self, messages):
        if messages[0].content.startswith("A catalog search"):
            self.briefs.append(json.loads(messages[1].content))
            return self.review(self.briefs[-1])
        return call("search_catalog", option=self.first)


def requests(chat):
    return [q for q in chat.state()["last_search"]["queries"] if "hits" in q]


def start(chat, steps):
    chat.graph_deps.search_model = ScriptedToolModel(steps)
    chat.brain.identifications = HYPOTHESES
    chat.start()
    return chat.say(intent="describe", criteria_update=FIVE)


def test_nothing_found_the_model_chooses_one_more_search_and_the_turn_allows_it(chat):
    steps = Steps(NUMBER_GUESS, lambda brief: call("search_again", option=0))
    reply = start(chat, steps)
    [brief] = steps.briefs
    assert brief["first_search_outcome"] == "ai_only" and brief["search_options_not_tried"]
    state = chat.state()
    assert state["review"]["outcome"] == "search" and state["search_decision"]["code"] == "review_search_again"
    assert state["plans_done"] == [1, 0]  # the number guess, then the country page the review chose
    # The second request found only a 50: not the customer's 5, so our suggestion stays and the 50 is left out.
    assert [r["source"] for r in state["results"]] == ["ai"]
    assert {c["id"]: c.get("conflicts") for c in state["considered"]}["demo-bn-50"] == ["face value"]
    assert reply["messages"][-1].get("picker")


def test_the_review_runs_once_per_message_and_a_third_request_is_never_made(chat):
    steps = Steps(NUMBER_GUESS, lambda brief: call("search_again", option=0))
    start(chat, steps)
    assert len(steps.briefs) == 1  # the follow-up's outcome is not reviewed again
    assert chat.state()["follow_up_done"] and chat.state()["review_next"] is None


def test_a_clear_search_is_not_reviewed(chat):
    steps = Steps(COUNTRY_PAGE, lambda brief: call("show_results"))
    chat.graph_deps.search_model = ScriptedToolModel(steps)
    chat.brain.identifications = [OUR_50]
    chat.start()
    chat.say(intent="describe", criteria_update={**FIVE, "denomination": "50", "year_from": 2010})
    assert chat.state()["search_outcome"] == "strong" and steps.briefs == []


def test_one_more_search_asked_by_the_customer_is_not_reviewed(chat):
    steps = Steps(NUMBER_GUESS, lambda brief: call("show_results"))
    start(chat, steps)
    assert len(steps.briefs) == 1
    chat.service.more_search("user-1", chat.id)
    assert len(steps.briefs) == 1 and chat.state()["search_decision"]["code"] == "customer_asked_one_more_search"


def test_near_misses_the_model_asks_first_and_the_answer_ranks_them_without_a_request(chat):
    steps = Steps(COUNTRY_PAGE, lambda brief: call("ask_before_showing", field="other_side", question=QUESTION))
    reply = start(chat, steps)
    [brief] = steps.briefs
    assert brief["first_search_outcome"] == "ai_only" and brief["results"][0]["our_suggestion_only"]
    assert {"near_miss_not_listed": True, "does_not_fit": ["face value"]} in brief["results"]
    assert "N#" not in json.dumps(brief) and "Demo castle" not in json.dumps(brief)  # our own data only (D27)
    assert texts(reply) == [QUESTION] and not any(m.get("picker") for m in reply["messages"])
    assert reply["held"] and chat.service.view(chat.id)["held"]
    asked = len(requests(chat))
    reply = chat.say("the back shows mountains and an eagle", intent="describe",
                     criteria_update={"sides": [{"claimed_side": "reverse", "features": ["mountains", "eagle"]}]})
    assert reply["messages"][-1].get("picker") and not reply["held"]
    assert chat.state()["last_search"]["queries"] and len(requests(chat)) == asked  # no new catalog request
    assert len(steps.briefs) == 1  # the kept results are shown, not reviewed again


def test_show_the_results_now_while_the_question_is_open(chat):
    start(chat, Steps(COUNTRY_PAGE, lambda brief: call("ask_before_showing", field="years", question=QUESTION)))
    reply = chat.service.show_held("user-1", chat.id)
    assert reply["messages"][-1].get("picker") and not chat.state().get("held_hits")
    with pytest.raises(ChatStateError):
        chat.service.show_held("user-1", chat.id)  # nothing waiting any more


def test_a_failed_or_undecided_review_shows_the_results(chat):
    reply = start(chat, Steps(COUNTRY_PAGE, lambda brief: AIMessage("hmm")))
    assert chat.state()["review"]["outcome"] == "no_decision" and reply["messages"][-1].get("picker")


def test_the_server_refuses_what_the_review_may_not_do():
    job = review_agent.ReviewJob(kind="banknote", outcome="ambiguous", objective={}, customer_said={},
                                 sides_known=["front"], results=[{"number": 1}],
                                 options=[{"option": 0, "lookup": "a page"}], asked_fields={"years"})
    with pytest.raises(ToolRefused):
        job.search_again(0)  # another page will not tell equal records apart
    with pytest.raises(ToolRefused):
        job.ask("years", "Which year is printed on it?")  # asked before
    with pytest.raises(ToolRefused):
        job.ask("other_side", "Tell me about the back")  # not a question
    with pytest.raises(ToolRefused):
        job.ask("serial", "What is the serial number?")
    job.ask("other_side", "What is shown on the back?")
    with pytest.raises(ToolRefused):
        job.show()  # one decision per step
    both = review_agent.ReviewJob(kind="banknote", outcome="weak", objective={}, customer_said={},
                                  sides_known=["back", "front"], results=[{"number": 1}],
                                  options=[{"option": 0, "lookup": "a page", "not_now": "option 1"}])
    with pytest.raises(ToolRefused):
        both.ask("other_side", "What is shown on the back?")  # both sides known
    with pytest.raises(ToolRefused):
        both.search_again(0)  # not offered now


def test_calls_after_the_decision_do_not_run_and_cost_no_tool_budget():
    from app.services import budget
    from app.tools import build_registry
    from app.tools.registry import ToolContext

    reply = AIMessage("", tool_calls=[
        {"name": "ask_before_showing", "args": {"field": "years", "question": "Which year is printed on it?"},
         "id": "c0"},
        {"name": "show_results", "args": {}, "id": "c1"}, {"name": "search_again", "args": {"option": 1}, "id": "c2"}])
    registry, turn = build_registry(), budget.TurnBudget()
    context = ToolContext("u", "c", "results", frozenset(registry.names()))
    job = review_agent.ReviewJob("banknote", "weak", {}, {}, ["front"], [{"number": 1}], [{"option": 1}])
    with budget.opened(turn):
        run = review_agent.run(ScriptedToolModel(lambda messages: reply), registry, context, job)
    assert run.outcome == job.decision["action"] == "ask"
    assert [s["outcome"] for s in run.steps] == ["ok", "refused", "refused"]
    assert turn.used == {"model_calls": 1, "tool_calls": 1}
    assert [c["tool"] for c in context.calls] == ["ask_before_showing"]  # the others never reached the registry
