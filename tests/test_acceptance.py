"""Acceptance checks of the refactoring brief (§8), offline: the real Numista adapter and metered transport against a
fake HTTP session with synthetic data, the real graph and service, scripted models. No network, no keys."""

import logging
import threading

import pytest

from app.agent import prompts
from app.agent.numista import NumistaCatalog
from app.agent.schemas import Identification
from app.services.quota import InMemoryQuota, QuotaPolicy
from tests.test_numista import FakeResponse, FakeSession

SENTINEL = "SENTINEL-CATALOG-ONLY-7f3a"  # synthetic restricted catalog text


def note(type_id, title, issuer="ukraine", issuer_name="Ukraine", year=2014):
    return {"id": type_id, "title": title, "issuer": {"code": issuer, "name": issuer_name}, "min_year": year,
            "max_year": year, "category": "banknote"}


class CatalogSession(FakeSession):
    """Issuers for Ukraine and Zimbabwe; /types answers from a queue; details carry a sentinel description."""

    def __init__(self, pages):
        super().__init__(search_results=pages)

    def get(self, url, params=None, timeout=None, allow_redirects=True):
        path = url.removeprefix("https://api.numista.com/v3")
        if path == "/issuers":
            self.calls.append((path, dict(params or {})))
            return FakeResponse(200, {"issuers": [{"code": "ukraine", "name": "Ukraine", "level": 1},
                                                  {"code": "zimbabwe", "name": "Zimbabwe (1980-date)", "level": 1}]})
        if path.startswith("/types/") and not path.endswith("/issues"):
            self.calls.append((path, dict(params or {})))
            type_id = int(path.rsplit("/", 1)[1])
            return FakeResponse(200, note(type_id, f"Note {type_id}") | {
                "obverse": {"description": f"{SENTINEL} portrait"}, "reverse": {"description": "building"},
                "references": [{"catalogue": {"id": 931, "code": "P"}, "number": "122"}]})
        if path.endswith("/issues"):
            self.calls.append((path, dict(params or {})))
            return FakeResponse(200, [{"year": 2014, "mintage": 1000}])
        return super().get(url, params, timeout, allow_redirects)

    def count(self, path):
        return sum(1 for p, _ in self.calls if p == path)


def with_numista(chat, pages, quota=None):
    session = CatalogSession(pages)
    numista = NumistaCatalog("test-key", session=session, quota=quota)
    chat.graph_deps.catalog = numista
    chat.service._catalog = numista
    return session


UAH_100 = {"place": "Ukraine", "denomination": "100", "currency": "hryvnias", "year_from": 2014, "year_to": 2014}


def test_ukrainian_100_hryvnias_2014_is_one_search_details_once_figures_on_request(chat):
    session = with_numista(chat, [[note(1001, "100 Hryven"), note(1002, "200 Hryven")], [note(1003, "50 Hryven")]])
    chat.brain.identifications = [Identification(title="100 Hryvnias 2014", country="Ukraine", denomination="100",
                                                 currency="Hryvnia", year_from=2014, description="ours")]
    chat.start()
    chat.say("Ukrainian 100 hryvnias 2014", intent="describe", criteria_update=UAH_100)
    assert session.count("/types") == 1  # one search
    assert session.count("/issuers") == 1 and session.count("/object_types") == 1  # cold metadata, counted apart
    results = chat.state()["results"]
    assert results[0]["id"] == "numista-1001"  # the 100: evidence (value, years, place)
    chat.service.details(chat.id, 1, "user-1")
    chat.service.details(chat.id, 1, "user-1")
    assert session.count("/types/1001") == 1  # a card opened twice: one details request
    assert session.count("/types/1001/issues") == 0  # figures only on their own action
    chat.service.printing_figures(chat.id, 1, "user-1")
    chat.service.printing_figures(chat.id, 1, "user-1")
    assert session.count("/types/1001/issues") == 1  # and reused
    chat.say("it is the 50", intent="describe", criteria_update={"denomination": "50"})
    assert session.count("/types") == 2 and session.count("/issuers") == 1  # warm: no metadata again


def test_several_zimbabwe_candidates_share_one_page(chat):
    session = with_numista(chat, [[note(n, f"{n} Dollars", "zimbabwe", "Zimbabwe (1980-date)", 2008)
                                   for n in (2001, 2002, 2003)]])
    chat.brain.identifications = [
        Identification(title=f"{v} Dollars 2008", country="Zimbabwe", denomination=v, currency="Dollar",
                       year_from=2008, description="ours") for v in ("100 Trillion", "50 Trillion", "10 Trillion")]
    chat.start()
    chat.say("Zimbabwe trillion dollars", intent="describe",
             criteria_update={"place": "Zimbabwe", "currency": "dollars", "denomination": "100 Trillion",
                              "year_from": 2008, "year_to": 2008})
    assert session.count("/types") == 1  # one page of the country for all three candidates
    assert chat.state()["phase"] == "results"


def test_429_pauses_the_catalog_and_the_chat_stays_usable(chat):
    class Busy(CatalogSession):
        def get(self, url, params=None, timeout=None, allow_redirects=True):
            if "/types" in url and not url.endswith("/issuers"):
                self.calls.append(("/types", {}))
                return FakeResponse(429, {})
            return super().get(url, params, timeout, allow_redirects)

    session = Busy([])
    numista = NumistaCatalog("test-key", session=session)
    chat.graph_deps.catalog = numista
    chat.start()
    reply = chat.say(intent="describe", criteria_update=UAH_100)
    assert prompts.CATALOG_PAUSED in reply["messages"][-1]["text"]
    again = chat.say("what else can you tell me?", intent="describe", criteria_update={"denomination": "200"})
    assert session.count("/types") == 1  # paused: nothing more is sent, but the chat still answers
    assert again["messages"]


def test_an_exhausted_quota_keeps_the_chat_usable_without_requests(chat):
    quota = InMemoryQuota(QuotaPolicy(monthly_limit=100, safety_reserve=100))  # nothing usable
    session = with_numista(chat, [[note(1001, "100 Hryven")]], quota=quota)
    chat.start()
    reply = chat.say(intent="describe", criteria_update=UAH_100)
    assert session.calls == [] and prompts.CATALOG_PAUSED in reply["messages"][-1]["text"]


def test_a_double_click_on_more_details_sends_one_request(chat):
    session = with_numista(chat, [[note(1001, "100 Hryven")]])
    chat.start()
    chat.say(intent="describe", criteria_update=UAH_100)
    threads = [threading.Thread(target=chat.service.details, args=(chat.id, 1, "user-1")) for _ in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert session.count("/types/1001") == 1


def test_banco_nacional_alone_gets_an_informative_question_before_any_request(chat):
    session = with_numista(chat, [[note(1001, "x")]])
    chat.start()
    reply = chat.say("it says Banco Nacional", intent="describe",
                     criteria_update={"place": "Banco Nacional", "era": "unknown", "denomination": "10"})
    text = reply["messages"][-1]["text"]
    assert "Cuba" in text and "Ultramarino" in text and "Which country" in text
    assert session.count("/types") == 0


# The analyzer reads where the item was bought, what is ruled out and what is the issuer (scripted here as the model
# would read it); local code resolves those words to countries. Aliases, scripts and typos are resolved locally from
# the customer's own words when the reading names no place.
@pytest.mark.parametrize("words, update, countries, excluded", [
    ("I bought it in Germany, but it is Austrian", {"place": "Austrian", "bought_in": "Germany"}, ["at"], []),
    ("not Russian, probably Ukrainian", {"place": "Ukrainian", "not_place": "Russian"}, ["ua"], ["ru"]),
    ("a Manchukuo note", {}, ["manchukuo"], []),
    ("a note with СССР on it", {}, ["soviet_union"], []),
    ("it says Національний банк України on it", {}, ["ua"], []),
    ("from Ukrane", {}, ["ua"], []),
    ("German note from 1923", {"year_from": 1923, "year_to": 1923}, ["de"], []),
])
def test_place_context_aliases_scripts_typos_and_history(chat, words, update, countries, excluded):
    chat.start()
    chat.say(words, intent="describe", criteria_update={"denomination": "10", **update})
    criteria = chat.state()["criteria"]
    assert criteria["countries"] == countries and criteria["excluded_countries"] == excluded
    if "bought" in words:
        assert criteria["bought_in"] == "Germany"
    if "1923" in words:
        assert "weimar_republic" in criteria["related_countries"]


def test_sentinel_catalog_text_never_reaches_models_stores_logs_or_tool_observations(chat, caplog):
    from tests.test_tools import ScriptedToolModel, by_conversation

    caplog.set_level(logging.DEBUG)
    model = ScriptedToolModel(by_conversation)
    chat.graph_deps.search_model = model
    session = with_numista(chat, [[note(1001, "100 Hryven")]])
    chat.brain.identifications = [Identification(title="100 Hryvnias 2014", country="Ukraine", denomination="100",
                                                 year_from=2014, description="ours"),
                                  Identification(title="100 Hryvnias 2005", country="Ukraine", denomination="100",
                                                 year_from=2005, pick="P-122", description="ours")]
    chat.start()
    chat.say(intent="describe", criteria_update=UAH_100)
    details = chat.service.details(chat.id, 1, "user-1")  # the sentinel is shown to the customer ...
    assert SENTINEL in str(details)
    chat.say("which one is older?", intent="question", refers_to_all=True)
    seen_by_models = str([m.content for call in model.seen for m in call]) + str(chat.brain.seen)
    seen_by_models += str(chat.qa.contexts) + str([str(m.content) for p in chat.qa.payloads for m in p["messages"]])
    assert SENTINEL not in seen_by_models  # ... but never sent to a model (search agent, brain, QA)
    assert SENTINEL not in caplog.text  # nor logged
    assert SENTINEL not in str(chat.state())  # nor in the checkpoint
    assert SENTINEL not in str(chat.store.of_chat(chat.id)) and SENTINEL not in str(chat.chats.__dict__)
    assert SENTINEL not in str(chat.service.developer_log(chat.id))
    assert session.count("/types/1001") == 1


def test_cross_chat_and_stale_actions_fail_safely(chat):
    from app.agent.service import ChatStateError

    chat.start()
    chat.say(intent="describe", criteria_update={"place": "Demo Republic", "denomination": "Dollar",
                                                  "currency": "Demo Dollar", "era": "unknown"})
    other = chat.service.new_chat("user-2")
    with pytest.raises(ChatStateError):
        chat.service.details(other, 1, "user-2")  # no list in that chat
    assert not chat.service.owns("user-2", chat.id)
    with pytest.raises(ChatStateError):
        chat.service.mark_mine("user-1", chat.id, 1, revision=999)
