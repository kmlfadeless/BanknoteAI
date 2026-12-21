"""Shopping and goal answers. Scenario: two catalog entries of one 10 hryven design listed under ONE hypothesis of
ours (Ukraine, 10 hryven, 2004-2016, Pick inferred). Protects against: the goals agent writing history introductions
and leaving buying out; "Where to buy" dropping the year range silently while the log says "year": true; accepting a
marketplace outside the customer's country; the second entry's identical query being "already_searched"; the model's
own (German) sentence being shown; manual offers going into the first card without a chat message.

Where a seller is comes from the semantic check's reading of each page (no marketplace list of ours); the customer is
written to in English because the agents are told so (no language detection of ours).

Offline: fake providers (recorded request bodies), a scripted tool-calling model, made-up pages and made-up catalog
entry years (no Numista data)."""

import json

import pytest
from langchain_core.messages import AIMessage

from app.agent import goal_agent, prompts, replies
from app.agent.memory import ShortTermMemory
from app.agent.service import HELD_OTHER, HELD_PHOTO, held_label
from app.services import offers
from app.tools.registry import ToolRefused
from tests.test_goal_agent import FIFTY, observations, provider_calls, setup
from tests.test_offers import TAVILY, Response, Session
from tests.test_photo_clarification import issues, photo_flow, typed_flow  # noqa: F401 (issues: a fixture)
from tests.test_tools import call

GERMANY = offers.COUNTRIES["DE"]


def facts(entry_years: str) -> offers.ShopFacts:
    """Our one hypothesis for both entries; only the catalog entry's own years (short-term memory) differ."""
    return offers.ShopFacts(kind="banknote", name="10 Hryven, Ukraine", issuer="Ukraine", denomination="10 hryven",
                            currency="hryvnia", years="2004-2016", number="", type_years=entry_years)


EARLY, LATE = facts("2004-2005"), facts("2006-2016")  # made-up entry years of the two catalog entries
PAGES = Response(200, {"results": [
    {"title": "Ukraine 10 Hrywnja 2005 Banknote P-119 kassenfrisch",
     "url": "https://www.muenzen-shop.example.de/artikel/ua-10-2005", "content": "Preis: 4,50 € inkl. MwSt."},
    {"title": "10 Hryven, Ukraine, 2015 - For Sale, Buy Now Online",
     "url": "https://www.usacoinbook.com/item/10-hryven-2015", "content": "$4.95. Ships within the United States only."},
    {"title": "Ukraine 10 Hryven 2013 UNC banknote", "url": "https://www.ebay.com/itm/123",
     "content": "US $3.99. Ships to Germany."},
    {"title": "Ukraine 10 Hrywnja 2011 Banknote", "url": "https://sammler.example.org/ua10-2011",
     "content": "Preis 3,00 €"}]})
# What the semantic check reads from these snippets (a model's reading: the code keeps no list of marketplaces).
MARKET = {"muenzen-shop.example.de": "seller_in_country", "ebay.com": "ships_to_country",
          "usacoinbook.com": "not_available_to_country"}
JUDGED: list[list[str]] = []  # the pages each semantic check was asked about


def judge(item, pages):
    """The semantic check: single offers of the item; the seller's market as the page says it."""
    assert set(item) == {"kind", "issuer", "face_value", "currency", "years", "design", "shopping_country"}  # no entry years
    JUDGED.append([p["site"] for p in pages])
    return {p["id"]: {"page": "single_offer", "same_item": "yes", "status": "for_sale",
                      "market": MARKET.get(p["site"], "unknown")} for p in pages}


@pytest.fixture(autouse=True)
def _fresh_checks():
    JUDGED.clear()


def job(*answers, event=None, earlier: goal_agent.GoalJob | None = None,
        memory: ShortTermMemory | None = None) -> goal_agent.GoalJob:
    items = {n: goal_agent.GoalItem(number=n, ref_id=f"r{n}", status="possible", facts=f,
                                    source=f"Numista N#{n}") for n, f in ((1, EARLY), (2, LATE))}
    return goal_agent.GoalJob(
        kind="banknote", items=items, country="DE", wants={"history": True, "buy": True},
        event=event or {"type": "customer_asked", "goal": "buy", "number": 1}, user_id="u",
        history_writer=None, offer_search=offers.OfferSearch("t", "o", "https://or.example", "m",
                                                             session=Session(*answers)),
        allowance=None, offer_judge=judge, shop=json.loads(json.dumps(earlier.shop)) if earlier else {},
        searched=list(earlier.searched) if earlier else [],
        remember=(lambda key, found: memory.keep("chat", key, found)) if memory else None,
        recall=(lambda key: memory.recall("chat", key)) if memory else None)


# --- One hypothesis, two catalog entries ----------------------------------------------------------------------------
def test_two_entries_of_one_hypothesis_share_their_search_facts_and_the_agent_is_told():
    shared = job()
    assert EARLY.fingerprint() == LATE.fingerprint()  # the entry years are not part of what a search can say
    brief = json.loads(shared.brief())
    assert [r["search_options"]["same_search_facts_as"] for r in brief["results"]] == [[2], [1]]
    assert brief["results"][0]["search_options"]["year_strategies"] == ["range", "none"]
    assert "2005" not in shared.brief() and "2006" not in shared.brief()  # the entries' years never reach a model


def test_a_year_range_is_never_searched_as_one_arbitrary_year():
    assert EARLY.year_options() == ["range", "none"] and EARLY.default_year() == "none"
    assert EARLY.query(GERMANY) == "Ukraine 10 Hrywnja Banknote kaufen"  # the default: no year at all
    assert EARLY.query(GERMANY, with_year="range") == "Ukraine 10 Hrywnja 2004-2016 Banknote kaufen"
    assert EARLY.query(GERMANY, with_year="exact") == EARLY.query(GERMANY)  # no single year exists to send
    with pytest.raises(ToolRefused, match="never searched as one year"):
        job().search_shops("tavily", 1, {"year_strategy": "exact"})
    one = offers.ShopFacts("banknote", "x", "Ukraine", "10 hryven", "hryvnia", "2013")
    assert one.year_options() == ["exact", "none"] and "2013" in one.query(GERMANY)
    still = offers.ShopFacts("banknote", "x", "Demo", "50", "Demo Dollar", "since 2010")
    assert still.year_options() == ["none"] and still.year_range()[1] >= 2026  # still issued: not the year 2010


def test_one_search_serves_both_entries_and_each_gets_the_offers_of_its_own_years():
    shared = job(PAGES)
    first = shared.search_shops("tavily", 1, {})
    second = shared.search_shops("tavily", 2, {})
    assert shared.offer_search.requests == 1  # the same query: the pages of this step, checked again for number 2
    assert len(JUDGED) == 1  # and the semantic check's verdicts reused: no second model call
    assert first["outcome"] == second["outcome"] == "relevant_offers_found"
    assert [o["site"] for o in shared.shop["r1"]["offers"]] == ["muenzen-shop.example.de"]  # 2005: the early entry
    assert [(o["site"], o["market"]) for o in shared.shop["r2"]["offers"]] == [
        ("ebay.com", "ships_here"), ("sammler.example.org", "unknown")]  # 2013 and 2011: the late entry
    assert {p["unsure"] for p in first["partial_matches"]} == {"year_of_another_catalog_entry"}
    assert second["checked_again_from_result"] == 1 and second["same_search_facts_as"] == [1]
    log = shared.diagnostics[-1]
    assert log["duplicate"] == {"of_result": 1, "reason": "same_query", "request_made": False,
                                "checked_again": "candidates"}
    assert log["shared_facts_with"] == [1] and log["year"] == {"strategy": "none", "ours": "range", "sent": False}
    assert log["facts_source"]["local_year_check"] == "our_years+catalog_entry"


def test_a_later_message_checks_all_candidates_of_the_first_search_for_the_other_variant():
    """Number 1's search left out 2011 and 2013 (another entry's years): they are not lost for number 2."""
    memory = ShortTermMemory()
    before = job(PAGES, memory=memory)
    before.search_shops("tavily", 1, {})
    assert [o["site"] for o in before.shop["r1"]["offers"]] == ["muenzen-shop.example.de"]
    later = job(Response(200, {"results": []}), event={"type": "customer_asked", "goal": "buy", "number": 2},
                earlier=before, memory=memory)
    seen = later.search_shops("tavily", 2, {})
    assert later.offer_search.requests == 0 and len(JUDGED) == 1  # no provider request, no second model call
    assert seen["outcome"] == "relevant_offers_found"
    assert [o["site"] for o in later.shop["r2"]["offers"]] == ["ebay.com", "sammler.example.org"]
    assert later.diagnostics[-1]["duplicate"] == {"of_result": 1, "reason": "same_query", "request_made": False,
                                                  "checked_again": "candidates"}
    memory.forget("chat")  # the chat's short-term memory is gone: nothing of the search is left there
    assert memory.recall("chat", later.searched[0]) is None


def test_when_the_candidates_expired_the_shown_offers_are_checked_instead_of_refusing_or_searching_again():
    before = job(PAGES)
    before.search_shops("tavily", 1, {})
    later = job(Response(200, {"results": []}), event={"type": "customer_asked", "goal": "buy", "number": 2},
                earlier=before)
    seen = later.search_shops("tavily", 2, {})
    assert later.offer_search.requests == 0 and seen["outcome"] == "partial_matches_only"  # 2005 is not its year
    assert later.diagnostics[-1]["duplicate"]["checked_again"] == "kept_offers"
    english = later.search_shops("tavily", 2, {"language": "english"})  # another strategy: a real request
    assert later.offer_search.requests == 1 and english["outcome"] == "no_relevant_offers"
    same = later.search_shops("tavily", 2, {})  # this result's own query again: refused, as before
    assert same["outcome"] == "already_searched"


# --- Where the seller is ----------------------------------------------------------------------------------------------
def test_a_seller_not_serving_germany_is_left_out_of_a_german_search_and_the_reason_is_logged():
    shared = job(PAGES)
    seen = shared.search_shops("tavily", 2, {})
    sites = [o["site"] for o in shared.shop["r2"]["offers"]]
    assert "usacoinbook.com" not in sites and seen["rejected"]["not_available_to_country"] == 1
    # Years inside the entry's range of several years: compatible, not the exact variant.
    assert seen["quality"] == {"shown": 2, "exact_issue": 0, "same_type_variant_unconfirmed": 2,
                               "page_not_checked": 0, "serving_profile_country": 1,
                               "seller_market_unknown": 1, "left_out_not_available": 1, "partial": 1}
    assert seen["location_filter"] == "provider_country_boost"
    assert shared.diagnostics[-1]["markets"] == {"ships_here": 1, "unknown": 1}
    (_, body), = provider_calls_of(shared)
    assert body["country"] == "germany"  # Tavily: a boost, not a filter; the semantic check decides


def test_confirmed_local_offers_come_first_then_international_then_unknown():
    shared = job(PAGES)
    shared.search_shops("tavily", 2, {})
    assert [o["market"] for o in shared.shop["r2"]["offers"]] == ["ships_here", "unknown"]
    pages = [("Ukraine 10 Hryven 2013 UNC", "https://sammler.example.org/artikel/ua-10-2013", ""),
             ("Ukraine 10 Hryven 2013 UNC", "https://www.ebay.com/itm/ua-10-2013", ""),
             ("Ukraine 10 Hryven 2013 UNC", "https://www.muenzen-shop.example.de/artikel/ua-10-2013", "")]
    attempt = offers.assess("tavily", pages, offers.ShopFacts("banknote", "x", "Ukraine", "10 hryven",
                                                              "hryvnia", "2013"), GERMANY, judge)
    assert [(o.site, o.market) for o in attempt.offers] == [
        ("muenzen-shop.example.de", "local"), ("ebay.com", "ships_here"), ("sammler.example.org", "unknown")]


def test_without_the_semantic_check_no_domain_ending_currency_or_language_decides_the_market():
    pages = [("Ukraine 10 Hryvnja 2013 kassenfrisch 4,50 €", "https://www.coins.example.de/ua-10", "Versand"),
             ("Ukraine 10 Hryven 2013 UNC US $3.99", "https://www.ebay.com/itm/9", "")]
    attempt = offers.assess("openrouter", pages, offers.ShopFacts("banknote", "x", "Ukraine", "10 hryven",
                                                                  "hryvnia", "2013"), GERMANY)
    assert attempt.judged == "not_needed" or attempt.judged == "unavailable"
    assert {c.site: c.market for c in attempt.candidates} == {"coins.example.de": "unknown", "ebay.com": "unknown"}
    assert not hasattr(offers, "MARKETPLACES") and "money" not in offers.Country.__dataclass_fields__


def provider_calls_of(shared):
    return shared.offer_search._session.calls


# --- What the customer reads -------------------------------------------------------------------------------------------
def test_a_german_query_and_english_messages():
    shared = job(PAGES)
    shared.search_shops("tavily", 1, {})
    shared.search_shops("tavily", 2, {})
    (_, body), = provider_calls_of(shared)
    assert "Hrywnja" in body["query"] and "kaufen" in body["query"]  # the market's words for the search
    messages = shared.customer_messages()
    assert [m["offers"]["number"] for m in messages] == [1, 2]
    assert messages[1]["text"].startswith("**Where to buy number 2: 10 Hryven, Ukraine** (2004-2016 · Numista N#2)")
    assert "separate catalog entries" in messages[1]["text"] and "N#" not in messages[1]["model_text"]
    assert "Ukraine 10 Hrywnja 2005 Banknote P-119 kassenfrisch" in json.dumps(shared.shop, ensure_ascii=False)


def test_empty_results_and_provider_failures_get_fixed_english_messages():
    empty = job(Response(200, {"results": []}))
    empty.search_shops("tavily", 1, {})
    [message] = empty.customer_messages()
    assert replies.OFFERS_NONE.format(country="Germany") in message["text"]
    failed = job(Response(503))
    failed.search_shops("tavily", 1, {})
    assert replies.OFFERS_FAILED in failed.customer_messages()[0]["text"]


def test_after_a_new_list_buying_left_out_is_explained_with_how_to_continue():
    deferred = job(event={"type": "new_list"})
    deferred.finish_goals("results_not_told_apart", [1, 2])
    [note] = deferred.customer_messages()
    assert note["text"] == replies.SHOP_DEFERRED_ALIKE.format(numbers="1 and 2", kind="banknote")
    assert "Where to buy" in note["text"] and "offers" not in note


# --- In the chat ---------------------------------------------------------------------------------------------------
def buyer(messages):
    brief, seen = json.loads(messages[1].content), observations(messages)
    if not seen:
        number = brief["event"].get("number") or 1
        return call("search_tavily_offers", number=number)
    if len(seen) == 1:
        return call("finish_goals", reason="goal_met", numbers=[1])
    return AIMessage("Für diese Variante konnten leider keine passenden Angebote gefunden werden.")


def test_start_of_chat_offers_stay_on_the_card_and_where_to_buy_answers_with_a_new_message(chat):
    setup(chat, {"buy": True}, buyer, TAVILY, TAVILY.__class__(200, {"results": []}))
    automatic = chat.say(intent="describe", criteria_update=FIFTY)
    assert automatic["goals"]["offers"]["1"]["in_chat"] is False
    assert not any(m.get("offers") for m in automatic["messages"])
    assert chat.state()["goals"]["stop"]["reason"] == "goal_met"
    asked = chat.service.where_to_buy("user-1", chat.id, 1)
    message = asked["messages"][-1]
    assert message["text"].startswith("**Where to buy number 1: ") and message["offers"]["number"] == 1
    assert asked["goals"]["offers"]["1"]["in_chat"] is True
    assert replies.OFFERS_ALREADY in message["text"]  # the card's offers, now in the chat: no second request
    assert len(provider_calls(chat)) == 1
    calls = len(provider_calls(chat))
    view = chat.service.view(chat.id)  # a reload shows the message with its offers and asks no provider
    assert view["messages"][-1]["offers"] == message["offers"] and len(provider_calls(chat)) == calls
    assert not any("Für diese" in m["text"] for m in view["messages"])  # the goals agent's own words: not shown


def test_history_asked_with_the_button_is_a_new_message_not_a_card_box(chat):
    def historian(messages):
        brief, seen = json.loads(messages[1].content), observations(messages)
        if not seen:
            return call("write_history_intros", numbers=[brief["event"]["number"]])
        return call("finish_goals", reason="goal_met", numbers=[1])

    setup(chat, None, historian)
    chat.say(intent="describe", criteria_update=FIFTY)
    reply = chat.service.item_history("user-1", chat.id, 1)
    message = reply["messages"][-1]
    assert message["history"]["part"] == "intro" and message["text"].startswith("**History: number 1, ")
    assert reply["goals"]["history"]["1"]["intro_in_chat"] is True  # the card shows no second copy


def test_the_agents_are_told_to_write_english_and_an_answer_with_foreign_words_is_kept(chat):
    for system in (prompts.QA_SYSTEM, prompts.CLARIFY_SYSTEM, prompts.HISTORY_SYSTEM, prompts.REVIEW_AGENT,
                   prompts.SEARCH_AGENT):
        assert prompts.CUSTOMER_LANGUAGE in system
    said = 'The front reads "Національний банк України"; a German shop lists it as "10 Hrywnja kassenfrisch".'
    chat.qa.invoke = lambda payload, context: {"messages": [AIMessage(said)]}
    setup(chat, None)
    chat.say(intent="describe", criteria_update=FIFTY)
    reply = chat.say("what does it say on it?", intent="question")
    assert reply["messages"][0]["text"] == said  # inscriptions and listing titles stay as written


# --- Clarification buttons ---------------------------------------------------------------------------------------------
def test_the_skip_button_says_what_is_skipped():
    assert held_label({"held_hits": [{}], "phase": "await_photos"}) == HELD_PHOTO == "Continue without another photo"
    assert held_label({"held_hits": [{}], "phase": "describe"}) == HELD_OTHER == "Skip this question and show results"
    assert held_label({"phase": "describe"}) is None


def test_the_live_flows_offer_the_right_skip_button_and_it_reuses_the_kept_results(issues):
    first, _, _ = photo_flow(issues)
    assert first["held_label"] == HELD_PHOTO  # the review step asked for a photo of the other side


def test_skipping_a_typed_question_shows_the_kept_results_without_a_catalog_request(issues):
    chat = issues
    first = typed_flow(chat)
    assert first["held_label"] == HELD_OTHER and chat.service.view(chat.id)["held_label"] == HELD_OTHER
    searched = json.dumps(chat.state().get("searched_keys"))
    reply = chat.service.show_held("user-1", chat.id)
    assert any(m.get("picker") for m in reply["messages"])
    assert json.dumps(chat.state().get("searched_keys")) == searched  # the same results, no new lookup
    assert chat.service.view(chat.id)["messages"][-2]["text"] == HELD_OTHER  # what the customer chose
