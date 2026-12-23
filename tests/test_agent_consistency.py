"""What the agents are told matches what the tools and the server do: a finished goals step runs nothing more, the
ranking model knows the customer's objective and only gets reasons that can apply, the question agent hears only of
tools it has."""

import base64
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.agent import goal_agent, picture_check, ranking_agent
from app.agent.middleware import QAContext
from app.agent.qa_agent import build_qa_agent
from app.agent.schemas import SearchCriteria, SideDescription
from app.domain.objective import ConstraintStatus, SearchMode, SearchObjective, ThemeTerm
from app.services import budget, offers
from app.services.quota import InMemoryModelAllowance
from app.tools import build_registry
from app.tools.registry import ToolContext
from tests.test_goal_agent import FIFTY, observations, provider_calls, setup
from tests.test_graph import CATALOG_ONLY, LIST
from tests.test_middleware import FACTS, RecordingModel
from tests.test_offers import CITED, TAVILY, Session
from tests.test_photo_clarification import issues  # noqa: F401 (a fixture)
from tests.test_ranking_agent import CRITERIA, design_score, job, note, note_picture, ranker
from tests.test_tools import TWO, ScriptedToolModel, call


def replies(*calls):
    """One model reply with several tool calls."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}
                                     for i, (name, args) in enumerate(calls)])


def once(*calls):
    """A goals model that makes these calls in its first reply and then stops."""
    return lambda messages: AIMessage("") if observations(messages) else replies(*calls)


FINISH = ("finish_goals", {"reason": "nothing_to_do", "numbers": []})
SHOPS = ("search_tavily_offers", "search_openrouter_offers")


# --- finish_goals ends the goals step --------------------------------------------------------------------------------
@pytest.mark.parametrize("tool, answer", [(SHOPS[0], TAVILY), (SHOPS[1], CITED)])
def test_a_shop_search_after_finish_goals_sends_no_request_and_costs_no_allowance(chat, tool, answer):
    _, model = setup(chat, {"buy": True}, once(FINISH, (tool, {"number": 1})), answer)
    chat.say(intent="describe", criteria_update=FIFTY)
    assert provider_calls(chat) == [] and sum(chat.graph_deps.shop_allowance._used.values()) == 0
    goals = chat.state()["goals"]
    assert goals["steps"] == [
        {"tool": "finish_goals", "outcome": "ok", "result": "finished", "reason": "nothing_to_do"},
        {"tool": tool, "outcome": "refused", "reason": "already_finished"}]
    assert goals["model_calls"] == 1 and goals["stop"]["reason"] == "nothing_to_do"


def test_history_after_finish_goals_is_not_written(chat):
    setup(chat, {"history": True}, once(FINISH, ("write_history_intros", {"numbers": [1]}),
                                        ("write_history", {"number": 1})))
    chat.say(intent="describe", criteria_update=FIFTY)
    assert chat.brain.history_calls == []
    assert [s.get("reason") for s in chat.state()["goals"]["steps"]] == ["nothing_to_do", "already_finished",
                                                                       "already_finished"]


def test_the_first_finish_reason_stays(chat):
    setup(chat, {"buy": True}, once(("finish_goals", {"reason": "not_sure_enough", "numbers": [1]}),
                                    ("finish_goals", {"reason": "goal_met", "numbers": [1]})))
    chat.say(intent="describe", criteria_update=FIFTY)
    goals = chat.state()["goals"]
    assert goals["stop"]["reason"] == "not_sure_enough"
    assert [(s["outcome"], s["reason"]) for s in goals["steps"]] == [("ok", "not_sure_enough"),
                                                                    ("refused", "already_finished")]


def test_a_refused_finish_goals_does_not_stop_the_agent(chat):
    setup(chat, {"buy": True}, once(("finish_goals", {"reason": "bored"}), ("search_tavily_offers", {"number": 1})),
          TAVILY)
    chat.say(intent="describe", criteria_update=FIFTY)
    assert len(provider_calls(chat)) == 1 and sum(chat.graph_deps.shop_allowance._used.values()) == 1
    assert [s["outcome"] for s in chat.state()["goals"]["steps"]] == ["refused", "ok"]


def test_a_search_followed_by_finish_goals_works_as_before(chat):
    setup(chat, {"buy": True}, once(("search_tavily_offers", {"number": 1}),
                                    ("finish_goals", {"reason": "goal_met", "numbers": [1]})), TAVILY)
    reply = chat.say(intent="describe", criteria_update=FIFTY)
    assert len(provider_calls(chat)) == 1 and sum(chat.graph_deps.shop_allowance._used.values()) == 1
    assert reply["goals"]["offers"]["1"]["offers"] and chat.state()["goals"]["stop"]["reason"] == "goal_met"


def test_blocked_calls_do_not_use_the_tool_or_model_budget():
    item = goal_agent.GoalItem(1, "numista-1", "", offers.ShopFacts(
        kind="banknote", name="50 Demo Dollars", issuer="Demo Republic", denomination="50 dollars",
        currency="Demo Dollar", years="2010"))
    goals = goal_agent.GoalJob(
        kind="banknote", items={1: item}, country="DE", wants={"buy": True}, event={"type": "new_list"}, user_id="u",
        history_writer=None, offer_search=offers.OfferSearch("t", "o", "https://or.example", "m", session=Session()),
        allowance=InMemoryModelAllowance(5, provider="shop_search"))
    registry = build_registry()
    context = ToolContext(user_id="u", chat_id="c", phase="results", enabled=registry.enabled({}, {}))
    model = ScriptedToolModel(once(FINISH, *((tool, {"number": 1}) for tool in SHOPS), FINISH))
    turn = budget.TurnBudget()
    with budget.opened(turn):
        run = goal_agent.run(model, registry, context, goals)
    assert turn.used["tool_calls"] == 1 and turn.used["model_calls"] == 1 and run.model_calls == 1
    assert [c["tool"] for c in context.calls] == ["finish_goals"]  # only the call that ran
    assert goals.shop_requests == 0 and [s["outcome"] for s in run.steps] == ["ok"] + ["refused"] * 3


# --- What the ranking model is told ----------------------------------------------------------------------------------
def told(ranked):
    """The system prompt and the brief of a whole ranking run, and the job after it."""
    registry = build_registry()
    context = ToolContext(user_id="u", chat_id="c", phase="describe", enabled=registry.enabled({}, {}))
    model = ScriptedToolModel(lambda messages: call("finish_ranking", ranking=[
        {"number": n, "reasons": list(ranking_agent.REASONS)} for n in (3, 2, 1)]))
    assert ranking_agent.run(model, registry, context, ranked).outcome == "ranked"
    system, brief = model.seen[0]
    assert "{" not in system.content
    return system.content, json.loads(brief.content)


def objective(mode, **themes):
    return SearchObjective(mode=mode, asked=["period"], themes=[
        ThemeTerm(term=term, status=ConstraintStatus(status)) for status, terms in themes.items() for term in terms])


def test_identification_is_told_as_one_item_with_the_customers_open_and_hedged_facts():
    one = objective(SearchMode.IDENTIFICATION)
    one.statuses = {"country": ConstraintStatus.UNCERTAIN, "period": ConstraintStatus.UNKNOWN}
    criteria = CRITERIA.model_copy(update={"excluded_countries": ["ru"], "material": "polymer"})
    ranked = job(objective=one, identifying=True)
    ranked.criteria = criteria
    system, brief = told(ranked)
    assert "identifying ONE banknote or coin" in system and "no evidence that a result is the customer's" in system
    assert brief["objective"] == {"mode": "identification", "statuses": {"country": "uncertain", "period": "unknown"}}
    assert brief["customer_said"]["excluded_countries"] == ["Russia"] and brief["customer_said"]["material"] == "polymer"
    assert "place" not in brief["customer_said"]  # what is not stated is not sent
    assert all(set(r) <= {"number", "name", "years", "catalogue_number"} for r in brief["results_in_current_order"])


def test_a_thematic_search_is_told_its_themes_and_what_is_known_about_each_result():
    ranked = job(objective=objective(SearchMode.THEMATIC_SEARCH, required=["bridge"], excluded=["electric train"],
                                     preferred=["river"]))
    ranked.criteria = SearchCriteria(sides=[SideDescription(features=["bridge"])])
    for ref, status in zip(ranked.refs, ("verified", "hypothesis", "")):
        ref.theme_status = status
    ranked.items[2].match.evidence = ["country_match", "theme_excluded"]
    system, brief = told(ranked)
    assert "identifying ONE" not in system and "never treat it as either" in system
    assert brief["objective"] == {"mode": "thematic_search", "themes": ["bridge"],
                                  "excluded_themes": ["electric train"], "preferred_themes": ["river"]}
    results = brief["results_in_current_order"]
    assert [r["theme"] for r in results] == ["verified", "hypothesis", "unverified"]  # never assumed confirmed
    assert [r.get("shows_excluded_theme") for r in results] == [None, True, None]
    assert ranked.order == [3, 2, 1]  # the model's order: no theme rule in our code


def test_a_catalogue_number_lookup_is_told_the_customers_number():
    ranked = job(objective=objective(SearchMode.CATALOG_LOOKUP), identifying=True)
    ranked.criteria = CRITERIA.model_copy(update={"catalog_number": "P-119"})
    system, brief = told(ranked)
    assert "looks up the catalogue number" in system and brief["objective"]["mode"] == "catalog_lookup"
    assert brief["customer_said"]["catalogue_number"] == "P-119"


def test_the_graph_gives_the_ranking_the_chats_own_objective_and_no_catalog_text(chat):
    model = ScriptedToolModel(ranker)
    chat.graph_deps.search_model = model
    chat.brain.identifications = TWO
    chat.start()
    chat.say(intent="describe", search_mode="thematic_search",
             criteria_update=LIST | {"sides": [SideDescription(features=["castle"])]})
    [first, *_] = [m for m in model.seen if "results_in_current_order" in m[1].content]
    brief = json.loads(first[1].content)
    assert "show a theme" in first[0].content and brief["objective"]["themes"] == ["castle"]
    assert {"mode": brief["objective"]["mode"]} == {"mode": chat.state()["objective"]["mode"]}
    seen = json.dumps([str(m.content) for messages in model.seen for m in messages])
    assert not any(text in seen for text in CATALOG_ONLY) and "N#" not in seen


# --- Reasons that can apply --------------------------------------------------------------------------------------------
FREE = {"find_pictures": lambda queries, prefixes: []}


def reasons(**extra):
    ranked = job(**extra)
    return set(told(ranked)[1]["reasons_you_may_give"]), ranked


def test_photo_reasons_are_offered_only_when_a_photo_can_be_compared():
    photo = set(ranking_agent.PHOTO_REASONS)
    offered, ranked = reasons()
    assert not offered & photo and {"years_fit", "design_fits", "country_fits"} <= offered
    assert not {r for found in ranked.reasons.values() for r in found} & photo  # the server's check stays
    offered, _ = reasons(photos=lambda: ["k"], picture_score=design_score(lambda links: 96))
    assert photo <= offered
    offered, _ = reasons(photos=list, picture_score=design_score(lambda links: 96))  # an unreadable photo
    assert not offered & photo


def test_a_free_picture_is_offered_as_a_reason_only_where_it_could_count():
    assert "free_picture_found" in reasons(**FREE)[0]  # a thematic list; the search has not run yet
    assert "free_picture_found" not in reasons(identifying=True, **FREE)[0]
    assert "free_picture_found" not in reasons()[0]  # picture search off


# --- Tool descriptions ---------------------------------------------------------------------------------------------------
def test_the_photo_tool_describes_the_verdicts_it_returns():
    text = build_registry().get("compare_with_photo").tool.description
    for verdict in (picture_check.SAME, picture_check.DIFFERENT, picture_check.INCONCLUSIVE,
                    picture_check.NOT_COMPARED):
        assert verdict in text and verdict in told(job())[0]
    assert "0..1" not in text and "matched_points only with same_design" in text
    assert "does not establish the exact issue, year, signature or catalogue number" in text


# --- The question agent's instructions follow its tools ------------------------------------------------------------------
def qa_prompt(tavily, openrouter, listed=True):
    RecordingModel.offered, RecordingModel.prompts, RecordingModel.data = [], [], []
    search = offers.OfferSearch(tavily, openrouter, "https://or.example", "m", session=Session())
    goals = goal_agent.GoalJob(kind="banknote", items={}, country="DE", wants={}, event={"type": "conversation"},
                               user_id="u", history_writer=None, offer_search=search, allowance=None)
    build_qa_agent(RecordingModel(messages=iter([AIMessage("ok")])), build_registry()).invoke(
        {"messages": [HumanMessage("where can I buy it?")]},
        context=QAContext(kind="banknote", numbers=(2,), facts=FACTS, goals=goals if listed else None))
    return RecordingModel.prompts[0], RecordingModel.offered[0]


@pytest.mark.parametrize("keys, listed", [(("t", "o"), True), (("t", ""), True), (("", "o"), True), (("", ""), True),
                                          (("t", "o"), False)])
def test_the_question_agent_hears_only_of_the_tools_it_has(keys, listed):
    prompt, offered = qa_prompt(*keys, listed=listed)
    available = [tool for tool in SHOPS if tool in offered]
    assert len(available) == (sum(map(bool, keys)) if listed else 0)
    assert [tool for tool in SHOPS if tool in prompt] == available
    assert ("the other provider" in prompt) == (len(available) == 2)
    assert ("You cannot search shops" in prompt) == (not available)
    assert ("write_history" in prompt) == ("write_history" in offered) == listed
    assert "{" not in prompt  # every placeholder is filled, and no JSON data is in the instructions


def test_the_question_agent_points_to_the_new_message_not_to_a_card():
    prompt, _ = qa_prompt("t", "o")
    assert "on the item card" not in prompt and "in its own chat message after your answer" in prompt
    assert "Answer briefly, in English" not in prompt and prompt.count("Always write to the customer in English") == 1


# --- Uncertain and preferred facts never override the model's order or the photo -----------------------------------------
UA_1918, UA_2004 = note(1, "10 Hryven", "1918"), note(2, "10 Hryven", "2004-2015")


def guarded(first, second, statuses, criteria=CRITERIA, points=(162, 6), side=800, order=(1, 2)):
    """The order of a whole ranking run by photo: two results, the photo's matched points with each, the model's own
    order, and the customer's field statuses."""
    items = {1: first, 2: second}
    ranked = job(photos=lambda: ["k"], photo_identification=True, identifying=True,
                 picture_score=design_score(lambda links: points[0 if "/1a" in links[0] else 1], side=side),
                 objective=SearchObjective(statuses={f: ConstraintStatus(s) for f, s in statuses.items()}))
    ranked.items, ranked.refs, ranked.criteria = items, ranked.refs[:2], criteria
    registry = build_registry()
    context = ToolContext(user_id="u", chat_id="c", phase="describe", enabled=registry.enabled({}, {}))
    model = ScriptedToolModel(lambda messages: call("finish_ranking", ranking=[{"number": n} for n in order]))
    assert ranking_agent.run(model, registry, context, ranked).outcome == "ranked"
    return ranked.order


@pytest.mark.parametrize("status, order", [("required", [2, 1]), ("uncertain", [1, 2]), ("preferred", [1, 2])])
def test_only_a_firm_period_outranks_the_photos_design(status, order):
    assert guarded(UA_1918, UA_2004, {"period": status}) == order


SHAHIV = note(1, "10 Shahiv", "2004-2015", "10 Shahiv")
TWENTY = note(1, "20 Hryven", "2004-2015", "20")
POLISH = note(1, "10 Hryven", "2004-2015").model_copy(update={"country": "Poland"})


@pytest.mark.parametrize("other, field", [(POLISH, "country"), (TWENTY, "denomination"), (SHAHIV, "currency")])
def test_every_soft_field_is_a_hint_and_every_firm_one_a_fact(other, field):
    assert guarded(other, UA_2004, {}) == [2, 1]
    for status in ("uncertain", "preferred"):
        assert guarded(other, UA_2004, {field: status}) == [1, 2]
    soft_elsewhere = {f: "uncertain" for f in ("country", "denomination", "currency", "period") if f != field}
    if field != "currency":  # (a unit is also part of the face value: the next test)
        assert guarded(other, UA_2004, soft_elsewhere) == [2, 1]


def test_a_unit_belongs_to_the_face_value_and_to_the_currency():
    assert guarded(TWENTY, UA_2004, {"currency": "uncertain"}) == [2, 1]  # the amount is still a fact
    assert guarded(SHAHIV, UA_2004, {"denomination": "uncertain"}) == [2, 1]  # the currency they named is a fact
    unnamed = CRITERIA.model_copy(update={"currency": None})  # only the unsure face value names a unit
    assert guarded(SHAHIV, UA_2004, {"denomination": "uncertain"}, unnamed) == [1, 2]
    subunit = CRITERIA.model_copy(update={"denomination": "10 kopiyok"})
    assert guarded(UA_2004, SHAHIV, {"denomination": "uncertain"}, subunit, order=(2, 1), points=(30, 30)) == [1, 2]


def test_mixed_firm_and_soft_facts():
    other = note(1, "20 Hryven", "1918", "20")
    assert guarded(other, UA_2004, {"period": "uncertain"}) == [2, 1]  # the firm face value is still broken
    assert guarded(other, UA_2004, {"period": "uncertain", "denomination": "preferred"}) == [1, 2]


def test_weak_visual_evidence_moves_nothing_and_the_design_guard_stays():
    soft = {"period": "uncertain"}
    for order in ((1, 2), (2, 1)):  # inconclusive: the model's own order
        assert guarded(UA_1918, UA_2004, soft, points=(30, 30), order=order) == list(order)
    assert guarded(UA_1918, UA_2004, {}, points=(30, 30)) == [2, 1]  # a firm period needs no photo
    assert guarded(UA_1918, UA_2004, soft, order=(2, 1)) == [1, 2]  # same design before another design


def test_an_uncertain_period_keeps_the_photos_design_first_through_the_graph(issues):
    def decide(messages):
        brief = json.loads(messages[1].content)
        if messages[0].content.startswith("A catalog search"):
            return call("show_results")
        if "results_in_current_order" not in brief:
            return call("search_catalog", option=0)
        listed = brief["results_in_current_order"]
        return call("finish_ranking", ranking=[{"number": r["number"], "reasons": ["looks_like_photo"]}
                                               for r in sorted(listed, key=lambda r: r["years"])])

    chat = issues
    chat.graph_deps.search_model = ScriptedToolModel(decide)
    chat.graph_deps.customer_photos = lambda chat_id: [base64.b64encode(note_picture(1)).decode()]
    chat.graph_deps.picture_similarity = lambda photos, urls: picture_check.judge(
        [162 if "2004" in urls[0] else 30], [800])
    chat.start(era="unknown")
    chat.say("Ukraine, 10 hryven, I think 2013", intent="describe", criteria_update={
        "uncertain_fields": ["period"], "place": "Ukraine", "denomination": "10 hryven", "currency": "hryvnia",
        "year_from": 2013, "year_to": 2013})
    state = chat.state()
    assert state["objective"]["statuses"]["period"] == "uncertain" and state["ranking"]["outcome"] == "ranked"
    assert state["results"][0]["numista_id"] == "N#U2004" and len(state["results"]) > 1
    assert state["results"][0]["ai_reasons"] == ["looks_like_photo"]


# --- A photo that exists, can be compared, or failed ------------------------------------------------------------------------
def photo_run(**extra):
    ranked = job(**extra)
    registry = build_registry()
    context = ToolContext(user_id="u", chat_id="c", phase="describe", enabled=registry.enabled({}, {}))
    model = ScriptedToolModel(lambda messages: call("finish_ranking", ranking=[{"number": 1}]))
    run = ranking_agent.run(model, registry, context, ranked)
    brief = json.loads(model.seen[0][1].content)
    assert ("compare_with_photo" in model.offered[0]) == ("compare_with_photo" in run.tools_offered)
    return (brief["customer_photo_available"], brief.get("photo_comparison"),
            "compare_with_photo" in run.tools_offered), run


def test_the_brief_tells_a_photo_a_comparison_and_a_failed_comparison_apart():
    score = design_score(lambda links: 96)
    assert photo_run()[0] == (False, None, False)
    assert photo_run(photo_kept=True)[0] == (True, "not_available", False)
    assert photo_run(photos=lambda: ["k"], picture_score=score)[0] == (True, "done", True)
    told_, run = photo_run(photos=list, picture_score=score)  # no usable keypoints
    assert told_ == (True, "failed", False)
    assert run.steps[0] == {"tool": "compare_with_photo", "numbers": [], "outcome": "refused",
                            "reason": "photo_unreadable", "by": "program"}


def test_the_log_says_why_a_kept_photo_was_not_compared(chat):
    chat.graph_deps.search_model = ScriptedToolModel(ranker)
    chat.graph_deps.customer_photos = lambda chat_id: ["not a picture"]
    chat.graph_deps.picture_similarity = lambda photos, urls: {}
    chat.brain.identifications = TWO
    chat.start()
    chat.say(intent="describe", criteria_update=LIST)
    ranking = chat.state()["ranking"]
    assert ranking["photo_comparison"] == "photo_unreadable" and ranking["photos_kept"] == 1
    assert "compare_with_photo" not in ranking["tools_offered"]
