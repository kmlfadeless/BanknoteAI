"""Where to buy (app/services/offers.py and ChatService.offers): only when the customer ticked "I want to buy one";
our own name of the item and the country are searched; Tavily first, OpenRouter's web search as the backup."""
import pytest

from app.agent.service import ChatStateError
from app.services import offers
from tests.test_graph import OUR_50


class Response:
    def __init__(self, status, body):
        self.status_code, self._body = status, body

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(str(self.status_code))


class Session:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json))
        return self.answers.pop(0)


TAVILY = Response(200, {"results": [
    {"title": "50 Demo Dollars 2010 UNC", "url": "https://www.coinshop.de/demo-50", "content": "Price: 12,50 €"},
    {"title": "Demo Dollars – Wikipedia", "url": "https://en.wikipedia.org/wiki/Demo", "content": ""},
    {"title": "Banknote 50 demo", "url": "https://notes.example.com/50", "content": "only $8 today"},
    {"title": "Another page", "url": "https://www.coinshop.de/other", "content": ""},
    {"title": "Plain http", "url": "http://insecure.example/50", "content": ""}]})
CITED = Response(200, {"choices": [{"message": {"content": "ignored text", "annotations": [
    {"type": "url_citation", "url_citation": {"url": "https://shop.example.org/n", "title": "Note", "content": "9 EUR"}}]}}]})


def search(*answers):
    session = Session(*answers)
    return offers.OfferSearch("t-key", "o-key", "https://openrouter.example/api/v1", "m", session=session), session


def test_tavily_results_become_offers_one_per_site_country_domain_first():
    finder, session = search(TAVILY)
    found = finder.search("50 Demo Dollars 2010, Demo Republic", "banknote", "DE")
    url, body = session.calls[0]
    assert url == "https://api.tavily.com/search" and body["country"] == "germany"
    assert body["query"] == "buy 50 Demo Dollars 2010, Demo Republic banknote"
    assert found["source"] == "tavily" and found["country"] == "Germany"
    assert [(o["site"], o["price"]) for o in found["offers"]] == [("coinshop.de", "12,50 €"),
                                                                ("notes.example.com", "$8")]
    assert finder.search("50 demo dollars 2010, demo republic", "banknote", "DE")["cached"]
    assert len(session.calls) == 1


@pytest.mark.parametrize("status", [432, 433, 429, 401])
def test_used_up_tavily_falls_back_to_openrouter_citations_only(status):
    finder, session = search(Response(status, {}), CITED)
    found = finder.search("5 Demo Dollars", "banknote", "FR")
    assert found["source"] == "openrouter" and session.calls[1][0].endswith("/chat/completions")
    assert session.calls[1][1]["plugins"][0]["id"] == "web" and "France" in session.calls[1][1]["messages"][0]["content"]
    assert found["offers"] == [{"title": "Note", "url": "https://shop.example.org/n", "site": "shop.example.org",
                                "price": "9 EUR"}]


def test_both_failing_is_not_cached():
    finder, session = search(Response(500, {}), Response(500, {}), TAVILY)
    assert finder.search("x", "coin", "XX") == {"offers": [], "source": None, "country": "Germany"}
    assert finder.search("x", "coin", "DE")["source"] == "tavily"


def test_prices_are_read_as_written():
    assert offers.price_in("now € 1.250,00 incl.") == "€1.250,00"
    assert offers.price_in("19.90 EUR") == "19.90 EUR"
    assert offers.price_in("no price here, 1990-1995") is None


class FakeOffers:
    def __init__(self):
        self.asked = []

    def available(self):
        return True

    def search(self, name, kind, country):
        self.asked.append((name, kind, country))
        return {"offers": [], "source": "tavily", "country": offers.COUNTRIES[country][0]}


def listed(chat, wants):
    chat.brain.identifications = [OUR_50]
    chat.service.choose_kind("user-1", chat.id, "banknote", wants)
    chat.say(intent="describe", criteria_update={"place": "Demo Republic", "denomination": "50", "year_from": 2010})
    return chat.service.view(chat.id)


def test_where_to_buy_searches_our_own_name_in_the_customers_country(chat):
    chat.service.offer_search = fake = FakeOffers()
    view = listed(chat, {"buy": True})
    assert view["wants"] == {"history": False, "buy": True}
    assert view["messages"][1]["text"] == "Banknote (also: where to buy it)"
    picker = next(m["picker"] for m in view["messages"] if m.get("picker"))
    assert picker["items"][0]["buyable"]
    chat.service.set_offers_country("user-1", "AT")
    found = chat.service.offers("user-1", chat.id, picker["items"][0]["number"], picker["revision"])
    assert fake.asked == [(OUR_50.title, "banknote", "AT")] and found["country"] == "Austria"
    with pytest.raises(ChatStateError):
        chat.service.set_offers_country("user-1", "Germany")


def test_no_shop_search_unless_the_customer_wants_to_buy(chat):
    chat.service.offer_search = fake = FakeOffers()
    view = listed(chat, None)
    assert view["wants"] == {"history": False, "buy": False}
    with pytest.raises(ChatStateError):
        chat.service.offers("user-1", chat.id, 1)
    assert fake.asked == [] and chat.service.offers_country_of("user-1") == "DE"


def test_the_daily_limit(chat):
    chat.service.offer_search, chat.service.offers_daily_limit = FakeOffers(), 1
    listed(chat, {"buy": True, "history": True})
    chat.service.offers("user-1", chat.id, 1)
    with pytest.raises(ChatStateError):
        chat.service.offers("user-1", chat.id, 1)
