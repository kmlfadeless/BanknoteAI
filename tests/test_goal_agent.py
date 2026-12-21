"""The goals agent (app/agent/goal_agent.py) in whole chats: the customer's goals and requests reach the model, the
model chooses tools and reacts to their observations, the server enforces scope, privacy, country and limits."""
import json

from langchain_core.messages import AIMessage, ToolMessage

from app.services import offers
from app.services.quota import InMemoryModelAllowance
from tests.test_graph import OUR_50, texts
from tests.test_offers import CITED, TAVILY, Response, Session
from tests.test_tools import ScriptedToolModel, call

FIFTY = {"place": "Demo Republic", "denomination": "50", "year_from": 2010}


def observations(messages):
    return [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]


class Agents:
    """One fake model for every agent of a run: the goals agent's turns come from `goals(messages)`."""

    def __init__(self, goals=lambda messages: AIMessage("")):
        self.goals, self.briefs, self.offered = goals, [], []

    def __call__(self, messages):
        if messages[0].content.startswith("You help a customer"):
            self.briefs.append(json.loads(messages[1].content))
            return self.goals(messages)
        if messages[0].content.startswith("A catalog search"):
            return call("show_results")
        return call("search_catalog", option=0)


def setup(chat, wants=None, goals=None, *answers, daily=offers.DAILY_LIMIT):
    agents = Agents(goals) if goals else Agents()
    model = ScriptedToolModel(agents)
    chat.graph_deps.search_model = model
    chat.graph_deps.offer_search = offers.OfferSearch("t-key", "o-key", "https://or.example/api/v1", "m",
                                                      session=Session(*answers))
    chat.graph_deps.shop_allowance = InMemoryModelAllowance(daily, provider="shop_search")
    chat.graph_deps.country_of = chat.service.country_of
    chat.brain.identifications = [OUR_50]
    chat.service.choose_kind("user-1", chat.id, "banknote", wants)
    return agents, model


def provider_calls(chat):
    return chat.graph_deps.offer_search._session.calls


def test_without_goals_the_list_is_complete_and_nothing_is_written_or_searched(chat):
    agents, _ = setup(chat)
    reply = chat.say(intent="describe", criteria_update=FIFTY)
    assert agents.briefs == [] and chat.brain.history_calls == [] and provider_calls(chat) == []
    assert reply["goals"] == {"history": {}, "offers": {}}
    picker = reply["messages"][-1]["picker"]
    assert picker["items"][0]["history_available"] and picker["items"][0]["buyable"]


def test_history_goal_intros_on_the_cards_then_the_full_story_after_confirm_match(chat):
    def historian(messages):
        brief, seen = json.loads(messages[1].content), observations(messages)
        if seen:
            return AIMessage("")
        if brief["event"]["type"] == "confirmed":
            return call("write_history", number=brief["event"]["numbers"][0])
        return call("write_history_intros", numbers=[r["number"] for r in brief["results"]])

    agents, _ = setup(chat, {"history": True}, historian)
    reply = chat.say(intent="describe", criteria_update=FIFTY)
    assert agents.briefs[0]["customer_goals"] == {"history": True, "buy": False}
    assert reply["goals"]["history"]["1"]["intro"] == f"Intro of {OUR_50.title}."
    [(kind, items, detail)] = chat.brain.history_calls
    assert not detail and items[0]["name"] == OUR_50.title and "N#" not in json.dumps(items)  # our own facts only
    assert provider_calls(chat) == []  # history is not a reason to shop
    reply = chat.service.mark_mine("user-1", chat.id, 1)
    assert texts(reply)[0].startswith("Confirmed:") and reply["messages"][-1]["history"]["number"] == 1
    assert reply["messages"][-1]["text"].startswith(f"**History: {OUR_50.title}**")
    calls = len(chat.brain.history_calls)
    view = chat.service.view(chat.id)  # a reload shows what was written, without writing it again
    assert view["goals"]["history"]["1"]["detail"] and len(chat.brain.history_calls) == calls
    assert chat.state()["goals"]["steps"] == [{"tool": "write_history", "outcome": "ok", "result": "written"}]


def test_buy_goal_tavily_used_up_the_agent_chooses_openrouter_in_the_profile_country(chat):
    def buyer(messages):
        seen = observations(messages)
        if not seen:
            return call("search_tavily_offers", number=1)
        if seen[-1]["outcome"] in ("quota_exhausted", "provider_unavailable", "temporary_failure"):
            if seen[-1]["provider"] == "tavily":
                return call("search_openrouter_offers", number=1)
        return AIMessage("")

    chat.service.set_country("user-1", "CZ")
    agents, model = setup(chat, {"buy": True}, buyer, Response(432), CITED)
    reply = chat.say(intent="describe", criteria_update=FIFTY)
    assert agents.briefs[0]["profile_country"] == "Czechia" and chat.brain.history_calls == []
    (tavily_url, tavily), (openrouter_url, _) = provider_calls(chat)
    assert tavily["country"] == "czech republic" and "koupit" in tavily["query"]
    assert openrouter_url.endswith("/chat/completions")
    shop = reply["goals"]["offers"]["1"]
    assert shop["provider"] == "openrouter" and shop["country"] == "Czechia" and shop["offers"][0]["price"] == "450 Kč"
    goal_messages = model.seen[-1]  # what the goals agent saw: outcomes and counts, never page text
    assert "Bankovka" not in " ".join(str(m.content) for m in goal_messages[2:])
    assert [s.get("result") for s in chat.state()["goals"]["steps"]] == ["quota_exhausted", "success"]


def test_where_to_buy_without_the_goal_is_the_customers_request_and_is_never_repeated(chat):
    def buyer(messages):
        brief, seen = json.loads(messages[1].content), observations(messages)
        if not seen and brief["event"]["type"] == "customer_asked":
            return call("search_tavily_offers", number=brief["event"]["number"])
        return AIMessage("")

    agents, _ = setup(chat, None, buyer, TAVILY)
    chat.say(intent="describe", criteria_update=FIFTY)
    assert agents.briefs == []  # no goal: the agent did not run after the list
    reply = chat.service.where_to_buy("user-1", chat.id, 1)
    assert agents.briefs[-1]["event"] == {"type": "customer_asked", "goal": "buy", "number": 1}
    assert reply["goals"]["offers"]["1"]["offers"][0]["site"] == "coinshop.de" and len(provider_calls(chat)) == 1
    chat.service.where_to_buy("user-1", chat.id, 1)  # the same search again: refused before any request
    assert len(provider_calls(chat)) == 1
    assert chat.state()["goals"]["steps"][0]["result"] == "already_searched"


def test_the_daily_shop_limit_holds_across_both_providers(chat):
    def stubborn(messages):
        seen = observations(messages)
        if len(seen) == 0:
            return call("search_tavily_offers", number=1)
        if len(seen) == 1:
            return call("search_openrouter_offers", number=1)  # switching provider must not bypass the limit
        return AIMessage("")

    setup(chat, {"buy": True}, stubborn, Response(200, {"results": []}), daily=1)
    chat.say(intent="describe", criteria_update=FIFTY)
    assert len(provider_calls(chat)) == 1
    assert [s.get("result") for s in chat.state()["goals"]["steps"]] == ["no_relevant_results", "daily_limit_reached"]


def test_history_button_without_the_goal_and_more_details_stay_manual(chat):
    def on_request(messages):
        brief, seen = json.loads(messages[1].content), observations(messages)
        if not seen and brief["event"].get("goal") == "history":
            return call("write_history", number=brief["event"]["number"])
        return AIMessage("")

    setup(chat, None, on_request)
    chat.say(intent="describe", criteria_update=FIFTY)
    catalog_requests = chat.service.quota.status() if chat.service.quota else None
    reply = chat.service.item_history("user-1", chat.id, 1)
    assert reply["messages"][-1]["history"]["text"] == f"Story of {OUR_50.title}."
    assert (chat.service.quota.status() if chat.service.quota else None) == catalog_requests  # no Numista request


def test_the_agent_cannot_reach_outside_the_list_or_repeat_without_limit(chat):
    def wild(messages):
        seen = observations(messages)
        if not seen:
            return call("write_history", number=7)  # not listed
        return call("search_tavily_offers", number=1, detail="exact")  # again and again

    setup(chat, {"buy": True}, wild, Response(200, {"results": []}), Response(200, {"results": []}))
    chat.say(intent="describe", criteria_update=FIFTY)
    steps = chat.state()["goals"]["steps"]
    assert steps[0] == {"tool": "write_history", "outcome": "refused"}
    assert len(provider_calls(chat)) == 1  # the identical search is never made twice
    assert chat.state()["goals"]["outcome"] == "round_limit"


def test_a_question_reaches_the_qa_agent_with_the_goals_tools_and_a_typed_confirmation_acts_like_the_button(chat):
    def historian(messages):
        brief, seen = json.loads(messages[1].content), observations(messages)
        if not seen and brief["event"]["type"] == "confirmed":
            return call("write_history", number=brief["event"]["numbers"][0])
        return AIMessage("")

    setup(chat, {"history": True}, historian)
    chat.say(intent="describe", criteria_update=FIFTY)
    chat.say("where could I buy one?", intent="question")
    context = chat.qa.contexts[-1]
    assert context.goals is not None and "Germany" in context.goal_note and "history" in context.goal_note
    reply = chat.say("number 1 is mine", intent="select", selected_numbers=[1])
    assert texts(reply)[0].startswith("Confirmed:") and reply["messages"][-1].get("history")


def test_the_goals_step_has_its_own_bounded_share_of_the_message_budget(chat):
    def historian(messages):
        return AIMessage("") if observations(messages) else call("write_history_intros", numbers=[1])

    setup(chat, {"history": True}, historian)
    chat.say(intent="describe", criteria_update=FIFTY)
    assert chat.state()["goals"]["outcome"] == "finished"  # not cut off by the search and ranking steps' calls
