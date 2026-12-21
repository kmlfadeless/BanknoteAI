"""Regressions from the third round of manual tests (21 Dec 2026, chats 3937e2a5, a113b088, f6bd0515, 995845f2,
c7878f0e). Offline: made-up pages, fake models, made-up catalog entries (no Numista data, no photos of the
customer, no provider requests)."""

import json

from langchain_core.messages import AIMessage

from app.agent import goal_agent, lookup, replies
from app.agent.catalog import DemoCatalog
from app.agent.schemas import CriteriaUpdate, Identification, SearchCriteria, SideDescription
from app.domain.objective import SearchMode, SearchObjective
from app.services import dialogue, offers
from app.services.quota import InMemoryModelAllowance
from app.tools.registry import ToolRefused
from tests.test_goal_agent import FIFTY, observations, provider_calls, setup
from tests.test_regressions_dec21 import GERMANY, judge_says
from tests.test_offers import Session
from tests.test_regressions_dec21 import GERMANY, judge_says, tavily_pages
from tests.test_tools import call

# A Zero Euro Souvenir note (chats 3937e2a5, a113b088): face value 0, a genuine souvenir issue.
ZERO = offers.ShopFacts("banknote", "0 Euro Souvenir 2024, Germany", "Germany", "0 euro", "euro", "2024",
                        design=("Deutschlandmuseum",))
# A token without a face value of ours (chat f6bd0515): the issuer, its year and what is shown.
SPITSBERGEN = offers.ShopFacts("coin", "Arktikugol token 1993, Spitsbergen", "Spitsbergen", "", "", "1993",
                               design=("Arktikugol", "Polar bear"))


# --- 1. The customer's daily shop limit ------------------------------------------------------------------------------
def test_the_application_default_is_100_and_a_local_env_may_raise_it(monkeypatch):
    import importlib

    import config
    monkeypatch.delenv("OFFERS_USER_DAILY_LIMIT", raising=False)
    assert importlib.reload(config).Config.OFFERS_USER_DAILY_LIMIT == "100" and offers.DAILY_LIMIT == 100
    monkeypatch.setenv("OFFERS_USER_DAILY_LIMIT", "250")
    assert importlib.reload(config).Config.OFFERS_USER_DAILY_LIMIT == "250"
    monkeypatch.delenv("OFFERS_USER_DAILY_LIMIT")
    importlib.reload(config)


def test_the_service_uses_the_configured_shop_limit():
    from app.agent.service import create_chat_service

    for settings, limit in (({}, 100), ({"OFFERS_USER_DAILY_LIMIT": ""}, 100), ({"OFFERS_USER_DAILY_LIMIT": "250"}, 250)):
        service = create_chat_service("", "m", "https://or.example/api/v1", quota_settings=settings)
        assert service.deps.shop_allowance.daily_limit == limit


def test_where_to_buy_at_the_daily_limit_says_so_and_never_tries_the_other_provider(chat):
    def buyer(messages):
        brief, seen = json.loads(messages[1].content), observations(messages)
        if brief["event"]["type"] != "customer_asked":
            return AIMessage("")
        if not seen:
            return call("search_tavily_offers", number=1)
        if len(seen) == 1:
            return call("search_openrouter_offers", number=1)  # the shared limit: refused without a reservation
        return AIMessage("")

    agents, model = setup(chat, None, buyer, daily=1)
    chat.say(intent="describe", criteria_update=FIFTY)
    chat.graph_deps.shop_allowance.add("user-1", 1)  # today's searches are used up
    reply = chat.service.where_to_buy("user-1", chat.id, 1)
    assert provider_calls(chat) == []
    text = reply["messages"][-1]["text"]
    assert "today's shop searches (1 a day)" in text and "midnight UTC" in text
    assert replies.GOAL_NOT_DONE.split(":")[0] not in json.dumps(reply)  # never the misleading generic text
    goals = chat.state()["goals"]
    assert goals["stop"]["reason"] == "limit_reached" and goals["stop"]["finished_by"] == "program"
    assert [s.get("result") for s in goals["steps"]] == ["daily_limit_reached"]  # one round, no second provider


def _blocked_job(facts):
    return goal_agent.GoalJob(kind="banknote", items={1: goal_agent.GoalItem(1, "r1", "possible", facts)},
                              country="DE", wants={}, event={"type": "customer_asked", "goal": "buy", "number": 1},
                              user_id="u", history_writer=None,
                              offer_search=offers.OfferSearch("t", "o", "https://or.example", "m", session=Session()),
                              allowance=InMemoryModelAllowance(5, provider="shop_search"), offer_judge=None)


def test_each_reason_has_its_own_message():
    job = _blocked_job(offers.ShopFacts("coin", "A token", "", "", "", ""))
    assert job.search_shops("tavily", 1, {})["outcome"] == "insufficient_identification"
    [message] = job.customer_messages()
    assert "number 1" in message["text"] and "the country or issuer" in message["text"]
    limit = _blocked_job(ZERO).blocked_text(None, "daily_limit_reached")
    assert "(5 a day)" in limit and "midnight UTC" in limit
    assert replies.SHOP_PROVIDER_QUOTA != replies.OFFERS_FAILED != replies.OFFERS_NONE


# --- 2. Souvenir and commemorative issues are items of their own; replicas are not ------------------------------------
def test_a_genuine_zero_euro_souvenir_note_is_kept_and_a_replica_is_rejected():
    assert ZERO.value == "0" and ZERO.usable
    pages = [("0 Euro Souvenir Schein Deutschland 2024 Deutschlandmuseum", "https://a.example.com/products/0eur", ""),
             ("Replica 0 Euro Souvenir Schein 2024", "https://b.example.com/products/0eur-copy", ""),
             ("5 Euro Schein Deutschland 2024", "https://c.example.com/products/5eur", "")]
    attempt = offers.assess("tavily", pages, ZERO, GERMANY, judge_says(**{"a.example.com": "exact"}))
    found = {c.site: (c.verdict, c.reason) for c in attempt.candidates}
    assert found["a.example.com"][0] == "relevant"
    assert found["b.example.com"] == ("rejected", "replica_or_souvenir")
    assert found["c.example.com"] == ("rejected", "other_denomination")
    assert not offers.REPLICA.search("Souvenir commemorative fantasy note") and offers.REPLICA.search("a copy")


# --- 3. Shopping for an AI-only identification without a face value -------------------------------------------------
def test_a_token_with_issuer_year_and_design_can_be_searched_never_as_the_exact_issue():
    assert SPITSBERGEN.usable and SPITSBERGEN.missing() == ""
    assert not offers.ShopFacts("coin", "A token", "Spitsbergen", "", "", "").usable  # nothing distinctive
    pages = [("Spitsbergen Arktikugol token 1993", "https://a.example.com/products/arktikugol", "12,00 €"),
             ("Soviet mining token 1993", "https://b.example.com/products/medal", "")]
    attempt = offers.assess("tavily", pages, SPITSBERGEN, GERMANY, judge_says(**{"a.example.com": "exact"}))
    found = {c.site: (c.verdict, c.reason, c.fit) for c in attempt.candidates}
    assert found["a.example.com"][0] == "relevant" and found["a.example.com"][2] != "exact_issue"
    assert found["b.example.com"][:2] == ("rejected", "no_matching_issuer")
    query = SPITSBERGEN.query(GERMANY)
    assert "Spitsbergen" in query and " 0 " not in f" {query} "  # nothing invented for the missing face value


# --- 4. Distinctive words for the catalog's title search, from our own evidence only ----------------------------------
KYIV = Identification(title="0 Euro Souvenir Golden Gate of Kyiv", country="Ukraine", denomination="0",
                      currency="euro", year_from=2023, year_to=2023,
                      description="A souvenir note with the Golden Gate of Kyiv.")


def test_title_words_come_only_from_our_hypotheses_or_the_customers_words():
    allowed = lookup.evidence_words([KYIV], SearchCriteria(denomination="0", currency="euro"))
    assert lookup.title_words("Golden Gate Kyiv", allowed) == "Golden Gate Kyiv"
    assert lookup.title_words("Golden Gate Lviv", allowed) == ""  # a word of no evidence
    assert lookup.title_words("one two three four five six", allowed | set("one two three four five six".split())) == ""
    plain = lookup.Plan(lookup.BY_DESCRIPTION, "customer")
    worded = lookup.Plan(lookup.BY_DESCRIPTION, "customer", words="Golden Gate Kyiv")
    assert plain.key() != worded.key()  # another request, never skipped as already searched


def test_the_numista_title_search_sends_the_words_instead_of_the_generic_value():
    from app.agent.numista import NumistaCatalog

    sent = []

    class Transport:
        def get(self, path, params, family):
            sent.append((path, dict(params or {})))
            return {"issuers": []} if path == "/issuers" else {"types": [], "count": 0}
    NumistaCatalog("k", transport=Transport()).search(
        "banknote", SearchCriteria(denomination="0", currency="euro", year_from=2023, year_to=2023), 10, [],
        words="Golden Gate Kyiv")
    [query] = [p["q"] for path, p in sent if path == "/types"]
    assert query == "Golden Gate Kyiv"


def test_the_search_agent_may_give_title_words_only_with_the_text_search():
    from app.agent.search_agent import with_words

    by_value = lookup.Plan(lookup.BY_COUNTRY, "customer")
    try:
        with_words(by_value, "Golden Gate", [KYIV], SearchCriteria(), "search_catalog")
        raise AssertionError("refused expected")
    except ToolRefused:
        pass
    plan = with_words(lookup.Plan(lookup.BY_DESCRIPTION, "customer"), "Golden Gate", [KYIV], SearchCriteria(),
                      "search_catalog")
    assert plan.words == "Golden Gate"
    assert DemoCatalog().search("banknote", SearchCriteria(), 10, [], words="Nowhere Island") == []


# --- 5. A discovery search defined by an inscription keeps it as its requirement --------------------------------------
def test_banknotes_with_ussr_printed_on_them_stay_a_thematic_search():
    criteria = SearchCriteria(year_from=1992, year_to=1992, sides=[SideDescription(inscriptions=["USSR"])])
    turn = dialogue.apply_turn(SearchObjective(), SearchCriteria(), criteria,
                               CriteriaUpdate(sides=[SideDescription(inscriptions=["USSR"])]),
                               "banknotes of 1992 with USSR printed on them", SearchMode.THEMATIC_SEARCH,
                               lambda text: [])
    assert turn.objective.mode == SearchMode.THEMATIC_SEARCH  # never a currency overview that ignores it
    assert "ussr" in turn.objective.required_themes()


TOKEN = Identification(title="Arktikugol token 1993, Spitsbergen", country="Spitsbergen", year_from=1993,
                       year_to=1993, description="A coal-mining company token.", obverse="Arktikugol",
                       reverse="Polar bear")


def test_where_to_buy_for_an_ai_only_token_searches_with_our_facts_and_invents_nothing(chat):
    def buyer(messages):
        brief, seen = json.loads(messages[1].content), observations(messages)
        if brief["event"]["type"] == "customer_asked" and not seen:
            assert brief["results"][0]["search_options"]  # a search is possible without a face value
            return call("search_tavily_offers", number=brief["event"]["number"])
        return AIMessage("")

    setup(chat, None, buyer, tavily_pages(("Spitsbergen Arktikugol token 1993", "https://a.example.com/products/t",
                                           "12,00 €")))
    chat.brain.identifications = [TOKEN]
    chat.say(intent="describe", criteria_update={"place": "Spitsbergen", "year_from": 1993,
                                                         "unknown_fields": ["denomination", "theme", "colors"]})
    reply = chat.service.where_to_buy("user-1", chat.id, 1)
    [(_, sent)] = provider_calls(chat)
    assert "Spitsbergen" in sent["query"]
    assert not any(w.isdigit() and w != "1993" for w in sent["query"].split())  # no invented face value
    assert reply["goals"]["offers"]["1"]["offers"]


# --- Review: a currency is no issuer; our identification's own names are evidence (chat f6bd0515) -------------------
SVALBARD = offers.ShopFacts("coin", "Spitsbergen Arktikugol token 1993", "Svalbard", "", "ruble", "1993",
                            design=("polar bear, map of Spitsbergen, globe grid lines",))


def test_svalbard_token_listing_named_spitsbergen_arktikugol_reaches_the_semantic_check_russia_does_not():
    assert "Arktikugol" in SVALBARD.features() and SVALBARD.name_words() == ["Spitsbergen", "Arktikugol"]
    judged = []

    def judge(item, pages):
        judged.extend(p["title"] for p in pages)
        return judge_says(**{"a.example.com": "same_type"})(item, pages)

    pages = [("Spitsbergen Arktikugol token 1993", "https://a.example.com/products/arktikugol-1993", "12,00 €"),
             ("Russia 25 Rubles 1993", "https://b.example.com/products/ru-25-1993", "")]
    attempt = offers.assess("tavily", pages, SVALBARD, GERMANY, judge)
    found = {c.site: (c.verdict, c.reason) for c in attempt.candidates}
    assert found["a.example.com"][0] == "relevant" and "issuer" in attempt.candidates[0].matches
    assert found["b.example.com"] == ("rejected", "no_matching_issuer")  # the currency alone is no issuer
    assert judged == ["Spitsbergen Arktikugol token 1993"]  # the semantic check decides about the token page


# --- exact_issue needs a known face value (a zero face value is known); a catalogue reference alone is not enough ---

NO_VALUE = offers.ShopFacts(kind="banknote", name="Hryven, Ukraine", issuer="Ukraine", denomination="",
                            currency="Hryvnia", years="2013", number="P#119A")
ZERO_COLOGNE = offers.ShopFacts(kind="banknote", name="0 Euro Cologne Cathedral", issuer="Germany",
                                denomination="0 euro", currency="Euro", years="2019")
TEN = offers.ShopFacts(kind="banknote", name="10 Hryven, Ukraine", issuer="Ukraine", denomination="10 hryven",
                       currency="Hryvnia", years="2013", number="P#119A")
REF_PAGE = ("Ukraine Hryvnia banknote Pick 119A UNC", "https://ref.example.com/products/ua-119a", "")
YEAR_PAGE = ("Ukraine Hryvnia banknote 2013 UNC", "https://year.example.com/products/ua-2013", "")


def fits(attempt):
    return {c.site: (c.verdict, c.fit) for c in attempt.candidates}


def test_without_a_face_value_a_matching_catalogue_reference_or_year_is_never_the_exact_issue():
    judge = judge_says(**{"ref.example.com": "same_type", "year.example.com": "same_type"})
    attempt = offers.assess("tavily", [REF_PAGE, YEAR_PAGE], NO_VALUE, GERMANY, judge)
    assert fits(attempt) == {"ref.example.com": ("relevant", "same_type"), "year.example.com": ("relevant", "same_type")}
    assert {o.fit for o in attempt.offers} == {"same_type"}  # still offered, as the unconfirmed variant
    # The semantic check said "exact": still not exact without our face value.
    exact = offers.assess("tavily", [REF_PAGE], NO_VALUE, GERMANY, judge_says(**{"ref.example.com": "exact"}))
    assert fits(exact)["ref.example.com"] == ("relevant", "same_type")
    # Cached verdicts (short-term memory) and offers kept with the chat, even if once stored as exact.
    cached = offers.assess("tavily", [REF_PAGE, YEAR_PAGE], NO_VALUE, GERMANY, None, attempt.verdicts)
    assert {c.fit for c in cached.candidates if c.verdict == "relevant"} == {"same_type"}
    kept = [dict(o.to_dict(), fit="exact_issue") for o in attempt.offers]
    again = offers.reassess("tavily", kept, NO_VALUE, GERMANY, offers.judge_key(NO_VALUE, GERMANY))
    assert again.offers and {o.fit for o in again.offers} == {"same_type"}


def test_a_known_face_value_with_our_catalogue_reference_or_one_year_is_the_exact_issue():
    page = ("Ukraine 10 Hryven banknote Pick 119A UNC", "https://ten.example.com/products/ua-10-119a", "")
    attempt = offers.assess("tavily", [page], TEN, GERMANY, judge_says(**{"ten.example.com": "same_type"}))
    assert fits(attempt)["ten.example.com"] == ("relevant", "exact_issue")
    kept = [o.to_dict() for o in attempt.offers]
    again = offers.reassess("tavily", kept, TEN, GERMANY, offers.judge_key(TEN, GERMANY))
    assert [o.fit for o in again.offers] == ["exact_issue"]


def test_a_zero_face_value_is_a_known_face_value():
    page = ("0 Euro Schein Deutschland 2019 Kölner Dom UNC", "https://zero.example.com/products/0-euro-koeln", "")
    attempt = offers.assess("tavily", [page], ZERO_COLOGNE, GERMANY, judge_says(**{"zero.example.com": "yes"}))
    assert fits(attempt)["zero.example.com"] == ("relevant", "exact_issue")
