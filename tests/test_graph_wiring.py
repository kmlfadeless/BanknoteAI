"""What `build_graph` wires (app/agent/graph.py). Node names are saved with the chats (checkpoints) and used by the
usage records, the developer log and the progress texts: a changed name must be a decision, not an accident."""

import ast
from pathlib import Path

import pytest
from langgraph.graph import END

from app.agent import graph
from app.agent.catalog import DemoCatalog
from app.agent.compare import LocalComparator
from app.agent.dependencies import Dependencies
from app.agent.memory import ShortTermMemory
from app.agent.results import InMemoryResultsStore
from app.tools.graph import make_graph_tools
from tests.conftest import FakePictures, FakeQAAgent, ScriptedBrain

REPLIES = {"ask_item_kind", "ask_description", "ask_period", "ask_years", "reply_not_english", "reply_off_topic",
           "ask_clarification", "acknowledge", "explain_insufficient", "ask_more_details", "report_search_error",
           "report_no_results", "report_without_catalog", "report_unconfirmed", "not_mine", "show_considered",
           "verify_candidate", "report_no_overview", "answer_question", "suggest_new_chat", "finish"}
STEPS = {"set_item_kind", "set_era", "set_method", "read_photos", "settle_photos", "set_period", "analyze_input", "defect_notice",
         "merge_criteria", "note_details", "reject_results", "identify_item", "search_catalog", "search_more",
         "compare_results", "review_search", "search_follow_up", "rerank_held", "name_items", "rank_results",
         "find_pictures", "present_results", "present_overview", "mark_mine", "pursue_goals", "name_currency",
         "browse_currency"}
EDGES = {("set_item_kind", END), ("set_era", "ask_description"), ("set_method", END),
         ("identify_item", "search_catalog"), ("rerank_held", "compare_results"), ("name_items", "rank_results"),
         ("pursue_goals", END), *((name, END) for name in REPLIES)}
AGENT = Path(graph.__file__).parent
# What a route's code could return but the state cannot ask for at that point.
NEVER = {
    "defect_notice": {"reply_not_english", "defect_notice", END},  # the message was read, in English; told once
    "note_details": {"reject_results", "suggest_new_chat", "finish"},  # only the intents of KEEPS_DETAILS come here
    "compare_results": {"search_follow_up"},  # `review_next` is empty until the review step has run
}


@pytest.fixture(scope="module")
def built():
    deps = Dependencies(brain=ScriptedBrain(), tools=make_graph_tools(FakePictures()), store=InMemoryResultsStore(),
                        qa_agent=FakeQAAgent(), catalog=DemoCatalog(), memory=ShortTermMemory(ttl_seconds=3600),
                        comparator=LocalComparator())
    return graph.build_graph(deps).builder


def returned(name):
    """The node names a route's code can return, those of the routes it hands over to included."""
    tree = ast.parse((AGENT / "routing.py").read_text(encoding="utf-8"))
    body = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    found = set()
    for node in ast.walk(body):
        if isinstance(node, ast.Constant) and node.value in REPLIES | STEPS:
            found.add(node.value)
        elif isinstance(node, ast.Name) and node.id == "END":
            found.add(END)
        elif isinstance(node, ast.Call) and getattr(node.func, "id", "").startswith("route_"):
            found |= returned(node.func.id)
    return found


def test_the_nodes_and_the_fixed_edges_keep_their_names(built):
    assert set(built.nodes) == REPLIES | STEPS and built.edges == EDGES


def test_every_step_leads_somewhere_and_every_target_exists(built):
    assert {start for start, _ in built.edges} | set(built.branches) == {"__start__"} | REPLIES | STEPS
    targets = {t for branches in built.branches.values() for b in branches.values() for t in b.ends.values()}
    assert targets <= REPLIES | STEPS | {END}


def test_a_route_may_go_only_where_the_graph_lets_it(built):
    """A name a route returns and `build_graph` does not list would fail the customer's message."""
    checked = 0
    for start, branches in built.branches.items():
        for name, branch in branches.items():
            name = "route_after_ranking" if name == "condition" else name
            missing = returned(name) - set(branch.ends.values())
            assert missing == NEVER.get(start, set()), (start, name)
            checked += 1
    assert checked == len(built.branches) == 21


def test_the_modules_depend_on_each_other_in_one_direction():
    """graph -> nodes and routing -> shared helpers: no node imports the graph, the routing or another node."""
    def imported(path):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                yield from (f"{node.module}.{a.name}" for a in node.names)
    above = ("app.agent.graph", "app.agent.nodes", "app.agent.routing", "app.agent.service")
    files = [*(AGENT / "nodes").glob("*.py"), AGENT / "routing.py", AGENT / "state_view.py", AGENT / "dependencies.py"]
    assert len(files) == 11 and [(f.name, i) for f in files for i in imported(f) if i.startswith(above)] == []
