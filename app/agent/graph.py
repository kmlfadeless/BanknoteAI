"""The dialogue as a LangGraph StateGraph (diagram and description: docs/agent-graph.md).

One run = one customer action: creating the chat, clicking a button or sending a message. The state of a chat is
kept by the checkpointer (thread id = chat id); `phase` says where the dialogue is:
choose_kind -> choose_era -> describe (-> await_photos, choose_period) -> results -> selected
(choose_method only in chats saved while the start asked the method first).

This module only builds the graph: the nodes are in app/agent/nodes/, the conditional edges in routing.py, what they
work with in dependencies.py. The decisions live in services: what a message changes and what to do
next (app/services/dialogue.py), one search turn and the local ranking (app/services/search_flow.py,
search_results.py), what is
presented (app/services/presentation.py). The persistent search objective (mode, constraint statuses, themes) is
`state["objective"]` (app/domain/objective.py).

Numista data never enters the state: the catalog search writes it to the chat's short-term memory and returns only
item ids; replies keep only references (app/agent/render.py).
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from langgraph.graph import END, START, StateGraph
from langgraph.types import Checkpointer

from app.agent import routing
from app.agent.dependencies import Dependencies
from app.agent.nodes import answers, clarify, currency, messages, results, search, start
from app.agent.state import ChatContext, SearchState


def build_graph(deps: Dependencies, checkpointer: Checkpointer = None):
    """The compiled graph: its nodes, and which may follow which. What happens in a node and which way a run goes are
    elsewhere (app/agent/nodes/, routing.py). Node names are saved with the chats: renaming one breaks open runs."""
    def given(function: Callable) -> Callable:
        """The function with its first argument, the dependencies, filled in. It keeps its name: the graph's node, the
        run in a trace."""
        bound = partial(function, deps)
        vars(bound)["__name__"] = function.__name__
        return bound

    graph = StateGraph(SearchState, context_schema=ChatContext)
    reply_nodes = (  # each ends the run
        start.ask_item_kind, given(start.ask_description), clarify.ask_period, clarify.ask_years,
        messages.reply_not_english, messages.reply_off_topic,
        given(clarify.ask_clarification), clarify.acknowledge, given(clarify.explain_insufficient),
        given(clarify.ask_more_details),
        results.report_search_error, results.report_no_results, given(results.report_without_catalog),
        results.report_unconfirmed, given(results.not_mine), given(results.show_considered),
        given(results.verify_candidate),
        currency.report_no_overview, given(answers.answer_question), messages.suggest_new_chat, messages.finish)
    steps = (
        start.set_item_kind, start.set_era, start.set_method,
        given(messages.read_photos), given(messages.settle_photos), clarify.set_period, given(messages.analyze_input), messages.defect_notice,
        given(messages.merge_criteria), given(messages.note_details), given(results.reject_results),
        given(search.identify_item), given(search.search_catalog), given(search.search_more),
        given(search.compare_results), given(search.review_search), given(search.search_follow_up), given(search.rerank_held),
        given(search.name_items), given(search.rank_results), given(search.find_pictures),
        given(results.present_results), given(currency.present_overview), given(results.mark_mine),
        given(answers.pursue_goals), given(currency.name_currency), given(currency.browse_currency))
    for node in (*steps, *reply_nodes):
        graph.add_node(node.__name__, node)

    after_analysis = ["reply_not_english", "defect_notice", "reply_off_topic", "merge_criteria", "reject_results",
                      "mark_mine", "answer_question", "suggest_new_chat", "finish", "show_considered", "search_more",
                      "note_details", "rerank_held", "read_photos", "settle_photos"]
    graph.add_conditional_edges(
        START, routing.route_start,
        ["ask_item_kind", "set_item_kind", "set_era", "set_method", "read_photos", "settle_photos", "set_period", "mark_mine",
         "not_mine", "rerank_held", "pursue_goals",
         "search_more", "verify_candidate", "analyze_input", "reply_not_english"])
    graph.add_edge("set_item_kind", END)
    graph.add_edge("set_era", "ask_description")
    graph.add_edge("set_method", END)
    graph.add_conditional_edges("analyze_input", routing.route_after_analysis, [*after_analysis, END])
    graph.add_conditional_edges("defect_notice", routing.route_after_analysis, after_analysis[2:])
    decided = ["ask_clarification", "ask_period", "ask_years", "name_currency", "acknowledge", "explain_insufficient",
               "identify_item", "rerank_held"]
    graph.add_conditional_edges("note_details", routing.route_after_note,
                                ["mark_mine", "answer_question", "show_considered", "search_more", "merge_criteria",
                                 *decided])
    graph.add_conditional_edges("reject_results", routing.route_after_reject,
                                ["merge_criteria", "ask_more_details", "not_mine"])
    graph.add_conditional_edges("merge_criteria", routing.route_on_decision, decided)
    graph.add_conditional_edges("set_period", routing.route_after_period, decided)
    for node_name in ("read_photos", "settle_photos"):
        graph.add_conditional_edges(node_name, routing.route_after_photos, [*decided, END])
    graph.add_edge("identify_item", "search_catalog")
    for search_node in ("search_catalog", "search_more", "search_follow_up"):
        graph.add_conditional_edges(search_node, routing.route_after_search,
                                    ["report_search_error", "report_no_results", "compare_results",
                                     "ask_clarification", "report_without_catalog"])
    graph.add_conditional_edges("compare_results", given(routing.route_after_compare),
                                ["ask_clarification", "name_items", "report_unconfirmed", "report_no_results",
                                 "report_without_catalog", "review_search"])
    graph.add_conditional_edges("review_search", routing.route_after_review,
                                ["search_follow_up", "ask_clarification", "name_items", "report_unconfirmed",
                                 "report_no_results", "report_without_catalog"])
    graph.add_edge("rerank_held", "compare_results")
    # After the Numista lookup: our own names, then the Wikimedia Commons pictures (one after the other).
    graph.add_edge("name_items", "rank_results")  # then our model's ranking with tools
    graph.add_conditional_edges(
        "rank_results", lambda state: routing.route_after_ranking(deps, state),
        ["find_pictures", "present_overview", "present_results"])
    graph.add_conditional_edges("find_pictures", routing.route_after_pictures,
                                ["present_overview", "present_results"])
    graph.add_conditional_edges("name_currency", routing.route_after_naming, ["browse_currency", END])
    graph.add_conditional_edges("browse_currency", routing.route_after_browse,
                                ["report_search_error", "name_items", "report_no_overview"])
    graph.add_conditional_edges("present_results", given(routing.route_after_presenting), ["pursue_goals", END])
    graph.add_conditional_edges("present_overview", given(routing.route_after_overview), ["pursue_goals", END])
    graph.add_conditional_edges("mark_mine", given(routing.route_after_presenting), ["pursue_goals", END])
    graph.add_edge("pursue_goals", END)
    for node in reply_nodes:
        graph.add_edge(node.__name__, END)
    return graph.compile(checkpointer=checkpointer, name="banknote_search")
