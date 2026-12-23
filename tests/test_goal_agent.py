"""The goals agent (app/agent/goal_agent.py) in whole chats: the customer's goals and requests reach the model, the
model chooses tools and reacts to their observations, the server enforces scope, privacy, country and limits."""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
import requests

from langchain_core.messages import AIMessage, ToolMessage

from app.agent import goal_agent, prompts, replies
from app.services import offers
from app.services.quota import InMemoryModelAllowance
from app.tools import build_registry
from app.tools.registry import ToolContext, ToolRefused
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
        if seen[-1]["outcome"] in ("provider_quota_exhausted", "provider_unavailable", "temporary_failure"):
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
    assert [s.get("result") for s in chat.state()["goals"]["steps"]] == ["provider_quota_exhausted",
                                                                       "relevant_offers_found"]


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
    assert [s.get("result") for s in chat.state()["goals"]["steps"]] == ["no_relevant_offers", "daily_limit_reached"]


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
        return call("search_tavily_offers", number=1, language="local")  # again and again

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


# --- Shopping is judged by the offers found, not by the provider's answer --------------------------------------------
# What Tavily returned in the first production test, for the demo item: a category page, a central bank's page, an
# article, another face value and a souvenir. Every page answered HTTP 200; none of them is an offer.
IRRELEVANT = Response(200, {"results": [
    {"title": "Demo Republic, Paper Money World - PicClick", "url": "https://picclick.com/Paper-Money/Demo",
     "content": "50 Demo Dollar 2010 $19.99"},
    {"title": "Banknote denomination of 50 demo dollars", "url": "https://bank.gov.dr/en/50_2010", "content": ""},
    {"title": "Understanding the Demo Dollar", "url": "https://www.cgaa.org/article/demo-dollar", "content": "50"},
    {"title": "100 Demo Dollars 2024 UNC Pick 9 | Aukro", "url": "https://aukro.de/100-demo-dollars-2024",
     "content": "50 Demo Dollar"},
    {"title": "Souvenir banknote 50 Demo Dollars 2018", "url": "https://www.monetnik.ru/demo-souvenir", ""
     "content": ""}]})
GENUINE = Response(200, {"choices": [{"message": {"content": "ignored", "annotations": [
    {"type": "url_citation", "url_citation": {"url": "https://www.notaphila.de/demo-50-p3", "content": "149,00 €",
                                              "title": "Demo Republic 50 Dollars 2010 P. 3 UNC"}}]}}]})


def unsure_50(chat):
    """Our identification without a Pick number (the catalog record has one: P-D3)."""
    chat.brain.identifications = [OUR_50.model_copy(update={"pick": None})]


def test_irrelevant_tavily_pages_are_no_success_and_the_agent_tries_another_provider(chat):
    judged = []

    def buyer(messages):
        seen = observations(messages)
        if not seen:
            return call("search_tavily_offers", number=1)
        if seen[-1]["outcome"] in ("no_relevant_offers", "partial_matches_only") and seen[-1]["provider"] == "tavily":
            return call("search_openrouter_offers", number=1)
        return AIMessage("")

    agents, model = setup(chat, {"buy": True}, buyer, IRRELEVANT, GENUINE)
    unsure_50(chat)
    # The semantic check (its prompt): a souvenir note is another item when ours is a regular issue.
    chat.brain.judge_offers = lambda facts, pages: judged.append((facts, pages)) or {
        p["id"]: {"page": "single_offer", "same_item": "no" if "Souvenir" in p["title"] else "yes",
                  "status": "for_sale"} for p in pages}
    reply = chat.say(intent="describe", criteria_update=FIFTY)
    options = agents.briefs[0]["results"][0]["search_options"]
    assert options == {"market_language": "German", "currency_spellings": ["Demo Dollar"],
                       "catalogue_reference_verified": True, "our_years": "since 2010",
                       "year_strategies": ["none"], "identifying_features": ["castle"],
                       "same_search_facts_as": []}
    (_, tavily), _ = provider_calls(chat)
    # The record's verified Pick; no year: "since 2010" is an open range, never searched as the year 2010.
    assert tavily["query"] == "Demo Republic 50 Dollar Pick 3 Banknote kaufen"
    first = observations(model.seen[-1])[0]
    assert first["outcome"] == "no_relevant_offers" and first["candidates_returned"] == 5
    assert first["rejected"] == {"no_matching_face_value": 1, "reference_site": 1, "informational_page": 1,
                                 "other_denomination": 1, "other_item": 1}
    shop = reply["goals"]["offers"]["1"]
    assert shop["provider"] == "openrouter" and shop["outcome"] == "success"
    assert [(o["site"], o["price"]) for o in shop["offers"]] == [("notaphila.de", "149,00 €")]
    assert judged and "3" not in json.dumps(judged[0][0])  # the semantic check gets our own facts only
    steps = chat.state()["goals"]["steps"]
    assert [(s["tool"], s["result"]) for s in steps] == [("search_tavily_offers", "no_relevant_offers"),
                                                         ("search_openrouter_offers", "relevant_offers_found")]
    search = steps[0]["search"]
    assert {k: search[k] for k in ("provider", "country", "strategy", "parameters", "outcome", "candidates",
                                   "accepted", "partial", "rejected", "reasons", "semantic_check")} == {
        "provider": "tavily", "country": "DE", "strategy": {"language": "local", "currency_spelling": "usual",
                                                            "year_strategy": "none", "catalogue_reference": True,
                                                            "feature": False},
        "parameters": ["issuer", "face_value", "currency", "catalogue_reference"],
        "outcome": "no_relevant_offers", "candidates": 5, "accepted": 0, "partial": 0, "rejected": 5,
        "reasons": first["rejected"], "semantic_check": "used"}  # the souvenir page is read by it
    assert search["year"] == {"strategy": "none", "ours": "range", "sent": False}
    assert search["location_filter"] == "provider_country_boost" and search["duplicate"] is None


def test_when_no_suitable_offer_exists_the_customer_is_told_honestly(chat):
    def buyer(messages):
        seen = observations(messages)
        if not seen:
            return call("search_openrouter_offers", number=1)
        if len(seen) == 1:  # another strategy: English words, without the year
            return call("search_tavily_offers", number=1, language="english", include_year=False)
        return AIMessage("Für diese Variante konnten leider keine passenden Angebote gefunden werden.")

    setup(chat, {"buy": True}, buyer, Response(200, {"choices": [{"message": {"annotations": []}}]}), IRRELEVANT)
    unsure_50(chat)
    reply = chat.say(intent="describe", criteria_update=FIFTY)
    (_, _), (_, tavily) = provider_calls(chat)
    assert tavily["query"] == "Demo Republic 50 Dollar P-3 banknote for sale"
    assert reply["goals"]["offers"]["1"]["offers"] == []
    assert reply["goals"]["offers"]["1"]["outcome"] == "no_relevant_results"
    # The model's own words are never shown (here: German): the card says it in our fixed English text.
    assert not any("Angebote" in t for t in texts(reply))
    assert chat.state()["goals"]["stop"]["reason"] == "no_finish_call"


def test_the_agent_picks_options_never_words_and_cannot_repeat_a_search(chat):
    def buyer(messages):
        seen = observations(messages)
        if not seen:
            return call("search_tavily_offers", number=1, currency_spelling="cheap fake notes")
        if len(seen) == 1:
            return call("search_tavily_offers", number=1, currency_spelling="Demo Dollar")
        if len(seen) == 2:
            return call("search_tavily_offers", number=1, currency_spelling="demo dollar")  # the same search again
        return AIMessage("")

    setup(chat, {"buy": True}, buyer, Response(200, {"results": []}))
    unsure_50(chat)
    chat.say(intent="describe", criteria_update=FIFTY)
    assert len(provider_calls(chat)) == 1 and "fake" not in provider_calls(chat)[0][1]["query"]
    assert [(s["outcome"], s.get("result")) for s in chat.state()["goals"]["steps"]] == [
        ("refused", None), ("ok", "no_relevant_offers"), ("ok", "already_searched")]


def test_every_provider_request_counts_failures_and_other_providers_included_three_per_run(chat):
    def persistent(messages):
        seen = observations(messages)
        plan = [("search_tavily_offers", {}), ("search_openrouter_offers", {}),
                ("search_tavily_offers", {"language": "english"}), ("search_openrouter_offers", {"language": "english"})]
        return call(plan[len(seen)][0], number=1, **plan[len(seen)][1]) if len(seen) < 4 else AIMessage("")

    setup(chat, {"buy": True}, persistent, Response(503), requests.Timeout("slow"), Response(200, {"results": []}))
    unsure_50(chat)
    chat.say(intent="describe", criteria_update=FIFTY)
    assert len(provider_calls(chat)) == 3  # the failed ones count too; the fourth is refused before any request
    assert sum(chat.graph_deps.shop_allowance._used.values()) == 3  # the daily counter too
    assert [s.get("result") or s["outcome"] for s in chat.state()["goals"]["steps"]] == [
        "temporary_failure", "temporary_failure", "no_relevant_offers", "refused"]


def test_the_only_result_gets_its_introduction_and_the_full_history_without_a_confirmation(chat):
    def historian(messages):
        brief, seen = json.loads(messages[1].content), observations(messages)
        if seen:
            return AIMessage("")
        if brief["event"].get("goal") == "history":
            return call("write_history", number=brief["event"]["number"])
        return call("write_history_intros", numbers=[r["number"] for r in brief["results"]])

    agents, _ = setup(chat, {"history": True}, historian)
    reply = chat.say(intent="describe", criteria_update=FIFTY)
    picker = reply["messages"][-1]["picker"]
    assert len(picker["items"]) == 1 and not picker["mine_buttons"] and picker["not_mine_button"]
    assert agents.briefs[0]["results"][0]["only_result"] and reply["goals"]["history"]["1"]["intro"]
    reply = chat.service.item_history("user-1", chat.id, 1)  # "Full history", no Confirm match first
    assert reply["messages"][-1]["history"]["number"] == 1 and reply["goals"]["history"]["1"]["detail"]
    assert chat.state().get("selected_item_ids", []) == []


# --- The steps of one shop search, without a chat ---------------------------------------------------------------------
HRYVEN_2013 = offers.ShopFacts(kind="banknote", name="10 Hryven, Ukraine", issuer="Ukraine", denomination="10 hryven",
                               currency="Hryvnia", years="2006-2015", number="P#119A", type_years="2013",
                               design=("Portrait of Ivan Mazepa",))
HRYVEN_2006 = replace(HRYVEN_2013, type_years="2006")  # another catalog entry: the same search facts
PAGES = Response(200, {"results": [
    {"title": "Ukraine 10 Hryven 2013 UNC", "url": "https://a.example.de/1", "content": ""},
    {"title": "Ukraine 10 Hryven 2006 UNC", "url": "https://b.example.de/2", "content": ""}]})


def shopping(*answers, daily=5, memory=None, earlier=None, **fields):
    """A run over two entries of one identification. earlier: the run before it in the same chat."""
    memory = {} if memory is None else memory
    allowance = InMemoryModelAllowance(daily, provider="shop_search")
    kept = {"shop": earlier.shop, "searched": earlier.searched} if earlier else {}
    base = {"kind": "banknote", "country": "DE", "wants": {"buy": True}, "user_id": "u", "history_writer": None,
            "event": {"type": "customer_asked", "goal": "buy", "number": 1}, "allowance": allowance,
            "items": {1: goal_agent.GoalItem(1, "r1", "", HRYVEN_2013),
                      2: goal_agent.GoalItem(2, "r2", "", HRYVEN_2006)},
            "offer_search": offers.OfferSearch("t", "", session=Session(*answers)),
            "remember": memory.__setitem__, "recall": memory.get}
    return goal_agent.GoalJob(**base | kept | fields)


def counted(job):
    return len(job.offer_search._session.calls), sum(job.allowance._used.values())


def sites(job, ref):
    return [o["site"] for o in job.shop[ref]["offers"]]


@pytest.mark.parametrize("strategy, used", [
    ({}, {"language": "local", "currency_spelling": "usual", "catalogue_reference": True, "feature": False}),
    ({"language": "klingon"}, {"language": "local"}), ({"language": "english"}, {"language": "english"}),
    ({"include_year": False, "year_strategy": "range"}, {"year_strategy": "none"}),
    ({"include_catalogue_reference": False}, {"catalogue_reference": False}),
    ({"feature": "Ivan Mazepa"}, {"feature": True})])
def test_the_strategy_the_model_picked(strategy, used):
    query, told = goal_agent._shop_query("t", HRYVEN_2013, offers.COUNTRIES["DE"], strategy)
    assert told.items() >= used.items() and "Mazepa" not in str(told)  # codes only
    assert ("Mazepa" in query) is told["feature"] and ("119" in query) is told["catalogue_reference"]


@pytest.mark.parametrize("strategy", [{"currency_spelling": "bitcoin"}, {"year_strategy": "exact"},  # ours is a range
                                      {"feature": "free shipping"}])
def test_words_of_the_models_own_are_refused_before_any_request(strategy):
    job = shopping()
    with pytest.raises(ToolRefused) as refused:
        job.search_shops("tavily", 1, strategy)
    assert refused.value.code == "invalid_arguments" and counted(job) == (0, 0) and job.diagnostics == []


def test_one_search_serves_both_entries_each_with_its_own_year():
    job = shopping(PAGES)
    first, second = job.search_shops("tavily", 1, {}), job.search_shops("tavily", 2, {})
    assert counted(job) == (1, 1) and first["shop_requests_left"] == second["shop_requests_left"]
    assert (sites(job, "r1"), sites(job, "r2")) == (["a.example.de"], ["b.example.de"])
    assert second["checked_again_from_result"] == 1 and "checked_again_from_result" not in first
    assert job.diagnostics[1]["duplicate"]["checked_again"] == "candidates"
    again = job.search_shops("tavily", 1, {})
    assert again["outcome"] == "already_searched" and counted(job) == (1, 1)
    assert job.diagnostics[2]["duplicate"] == {"of_result": 1, "reason": "same_result_same_query",
                                               "request_made": False}


def test_expired_pages_leave_the_shown_offers_and_then_nothing():
    first = shopping(PAGES)
    first.search_shops("tavily", 1, {})
    later = shopping(earlier=first)  # a later message; the pages are gone
    later.search_shops("tavily", 2, {})
    assert later.diagnostics[0]["duplicate"]["checked_again"] == "kept_offers" and sites(later, "r2") == []
    lost = shopping(shop={}, searched=first.searched)
    assert lost.search_shops("tavily", 1, {})["outcome"] == "already_searched" and counted(lost) == (0, 0)
    assert lost.diagnostics[0]["duplicate"]["reason"] == "earlier_search_not_kept"


@pytest.mark.parametrize("answer, outcome, reason", [
    (Response(503), "temporary_failure", "failed"), (Response(432), "provider_quota_exhausted", "quota_exhausted"),
    (Response(200, {"results": []}), "no_relevant_offers", "no_relevant_results")])
def test_a_later_search_that_finds_nothing_keeps_the_offers_and_says_so(answer, outcome, reason):
    first = shopping(PAGES)
    first.search_shops("tavily", 1, {})
    later = shopping(answer, PAGES, earlier=first)
    told = later.search_shops("tavily", 1, {"language": "english"})
    assert told["outcome"] == outcome and told["offers_for_this_result"]["shown"] == 1
    [message] = later.customer_messages()
    assert replies.OFFERS_KEPT_AFTER[reason] in message["text"] and replies.OFFERS_ALREADY not in message["text"]
    assert message["offers"]["run"] == later.shop["r1"]["run"] == first.run and sites(later, "r1") == ["a.example.de"]
    # A provider that answered is not asked the same again; one that failed may be.
    repeated = later.search_shops("tavily", 1, {"language": "english"})["outcome"]
    assert repeated == ("no_relevant_offers" if reason == "no_relevant_results" else "relevant_offers_found")
    assert counted(later)[0] == (1 if reason == "no_relevant_results" else 2)
    if reason != "no_relevant_results":  # found now: this message's own offers
        assert "earlier in this chat" not in later.customer_messages()[0]["text"]


def test_tools_called_together_respect_the_limits_and_never_ask_the_same_twice():
    """One model reply may name several tools; they run in threads."""
    class Slow(Session):
        def post(self, *args, **kwargs):
            time.sleep(0.05)
            return super().post(*args, **kwargs)
    different = [{}, {"language": "english"}, {"include_year": False, "include_catalogue_reference": False},
                 {"language": "english", "include_catalogue_reference": False}, {"feature": "Ivan Mazepa"}]
    for strategies, allowed in ((different, goal_agent.MAX_SHOP_REQUESTS), ([{}] * 5, 1)):
        job = shopping(daily=50, offer_search=offers.OfferSearch("t", "", session=Slow(*[PAGES] * 5)))

        def search(strategy, job=job):
            try:
                return job.search_shops("tavily", 1, strategy)["outcome"]
            except ToolRefused as refused:
                return refused.code
        with ThreadPoolExecutor(5) as threads:
            outcomes = list(threads.map(search, strategies))
        assert counted(job) == (allowed, allowed) and job.shop_requests == allowed
        assert outcomes.count("relevant_offers_found") == allowed

    def write(kind, items, detail):
        time.sleep(0.05)
        return {i["number"]: "A text." for i in items}
    job = shopping(history_writer=write)
    with ThreadPoolExecutor(5) as threads:
        list(threads.map(lambda _: job.write_intros([1]), range(5)))
    assert job.history_calls == 1 and job.written == [("r1", "intro")]


def test_offers_replaced_by_another_countrys_are_searched_again():
    first = shopping(PAGES)
    first.search_shops("tavily", 1, {})
    austria = shopping(PAGES, earlier=first, country="AT")
    austria.search_shops("tavily", 1, {})
    back = shopping(PAGES, earlier=austria)
    assert back.search_shops("tavily", 1, {})["outcome"] == "relevant_offers_found" and counted(back) == (1, 1)


@pytest.mark.parametrize("answer, outcome, sent", [(Response(503), "temporary_failure", 1),
                                                   (Response(432), "provider_quota_exhausted", 1)])
def test_a_failed_request_counts_and_may_be_repeated(answer, outcome, sent):
    job = shopping(answer, PAGES)
    assert job.search_shops("tavily", 1, {})["outcome"] == outcome and counted(job) == (sent, sent)
    assert job.searched == [] and job.search_shops("tavily", 1, {})["outcome"] == "relevant_offers_found"


def test_a_request_that_was_not_sent_is_given_back():
    job = shopping()
    assert job.search_shops("openrouter", 1, {})["outcome"] == "provider_unavailable"  # no key
    assert counted(job) == (0, 0) and job.shop_requests == 0


def test_the_daily_limit_stops_every_provider():
    job = shopping(daily=0)
    for provider in ("tavily", "openrouter"):
        told = job.search_shops(provider, 1, {})
        assert told["outcome"] == "daily_limit_reached" and told["applies_to"].startswith("every shop provider")
    assert job.blocked == {"r1": "daily_limit_reached"} and len(job.diagnostics) == 1 and counted(job) == (0, 0)


def test_the_step_limit_comes_before_the_customers_allowance():
    job = shopping(shop_requests=goal_agent.MAX_SHOP_REQUESTS)
    with pytest.raises(ToolRefused) as refused:
        job.search_shops("tavily", 1, {})
    assert refused.value.code == "tool_budget" and counted(job) == (0, 0)


def test_an_item_without_our_identification_is_not_searched():
    job = shopping(items={1: goal_agent.GoalItem(1, "r1", "", None)})
    assert job.search_shops("tavily", 1, {})["outcome"] == "insufficient_identification"
    assert job.blocked == {"r1": "insufficient_identification"} and counted(job) == (0, 0)


# --- The shopping instructions follow the shop tools --------------------------------------------------------------------
# SHA-256 of the whole system prompt before the shopping instructions became a text of their own.
FULL_PROMPT = "9792272e57010f08f5e4c8f8cd59084c76c26135a1d6004c43396b27339a9ed5"
SHOPS = ["search_tavily_offers", "search_openrouter_offers"]


@pytest.mark.parametrize("shops", [SHOPS, SHOPS[:1], SHOPS[1:]])
def test_with_any_shop_tool_the_instructions_are_complete_and_unchanged(shops):
    text = goal_agent.instructions(["write_history", *shops, "finish_goals"])
    assert hashlib.sha256(text.encode()).hexdigest() == FULL_PROMPT


def test_without_a_shop_tool_only_the_shopping_part_is_left_out():
    full, short = goal_agent.instructions(SHOPS), goal_agent.instructions(["write_history", "finish_goals"])
    assert short == full.replace(prompts.GOAL_SHOPPING, prompts.GOAL_NO_SHOPPING) and len(short) < len(full) / 2
    assert "search_tavily_offers" not in short and "search_openrouter_offers" not in short
    for kept in ("- History:", "- The only result of a list", "- Do nothing for a goal", "finish_goals ONCE",
                 prompts.UNTRUSTED_DATA):
        assert kept in short


@pytest.mark.parametrize("wants, event, keys, off, shops", [
    ({"buy": True}, {"type": "new_list"}, ("t", "o"), (), SHOPS),
    ({"history": True, "buy": True}, {"type": "new_list"}, ("t", ""), (), SHOPS[:1]),
    ({}, {"type": "customer_asked", "goal": "buy", "number": 1}, ("", "o"), (), SHOPS[1:]),  # Where to buy
    ({"history": True}, {"type": "new_list"}, ("t", "o"), (), []),  # buying is no goal
    ({"buy": True}, {"type": "new_list"}, ("", ""), (), []),  # no provider here
    ({"buy": True}, {"type": "new_list"}, ("t", ""), SHOPS[:1], [])])  # its tool is switched off
def test_the_instructions_are_those_for_the_tools_of_the_run(wants, event, keys, off, shops):
    seen = {}

    class Model:
        def bind_tools(self, tools):
            seen["tools"] = [t.name for t in tools]
            return self

        def invoke(self, messages):
            seen["system"] = messages[0].content
            return AIMessage("")

    job = shopping(wants=wants, event=event, offer_search=offers.OfferSearch(*keys, session=Session()))
    registry = build_registry()
    enabled = frozenset(registry.names()) - set(off)
    goal_agent.run(Model(), registry, ToolContext("u", "c", "results", enabled), job)
    assert [name for name in seen["tools"] if name in SHOPS] == shops
    assert (prompts.GOAL_SHOPPING in seen["system"]) is bool(shops)
    assert (prompts.GOAL_NO_SHOPPING in seen["system"]) is not bool(shops)
