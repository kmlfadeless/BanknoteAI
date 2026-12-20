"""Offline acceptance scenarios A-L for the search and dialogue logic (no network, no paid model, no real catalog data).

The catalog is a synthetic fixture: made-up items with made-up ids ("fx-..."); only country names are real, so that
the local country finder and the comparison work as they do in production. Every catalog call is counted by family
(search / browse / number / details / figures), so each scenario states how many requests it may cost.

Passing these scripted scenarios shows that the dialogue logic behaves as designed for these conversations. It does
not prove real-world identification quality, which depends on the language model and the live catalog.
"""


import pytest
from langchain_core.messages import AIMessage

from app.agent import replies
from app.agent.catalog import DemoCatalog
from app.agent.schemas import CatalogIds, CurrencyOverview, Identification, ItemDetails, NoteName
from app.tools.settings import InMemoryToolSettings, ToolSettings
from app.tools import build_registry


def note(id_, country, value, currency, years, title=None, obverse="", reverse=""):
    return ItemDetails(id=id_, kind="banknote", title=title or f"{value} {currency}", country=country, years=years,
                       denomination=value, currency=currency, catalog_ids=CatalogIds(numista=f"N#{id_}"),
                       obverse=obverse, reverse=reverse, short_description="synthetic fixture",
                       material="paper", dimensions="")


# Synthetic catalog content. Titles and sides are invented for the tests; they are not catalog data.
FIXTURE = [
    *[note(f"fx-in-{v}", "India", str(v), "Rupees", "2000-2010") for v in (5, 10, 20, 50, 100, 500, 1000)],
    note("fx-by-50a", "Belarus", "50", "Kapeek", "1992", title="50 Kapeek (fixture A)"),
    note("fx-by-50b", "Belarus", "50", "Kapeek", "1992", title="50 Kapeek (fixture B)"),
    *[note(f"fx-by-{v}", "Belarus", str(v), "Rubles", "1992-2000") for v in (1, 3, 5, 10, 25, 100, 200, 500,
                                                                             1000, 5000, 10000, 20000, 50000)],
    *[note(f"fx-de-{v}", "Germany", str(v), "Mark", "1948-1960") for v in (5, 10, 20, 50, 100)],
    *[note(f"fx-at-{v}", "Austria", str(v), "Schilling", "1950-1970") for v in (20, 50, 100)],
]


class FixtureCatalog(DemoCatalog):
    """The demo catalog's behaviour over the synthetic items, counting every request by family."""

    def __init__(self, items):
        super().__init__()
        self._items = {item.id: item for item in items}
        self.calls = {"search": 0, "browse": 0, "number": 0, "details": 0, "figures": 0}

    def search(self, *args, **kwargs):
        self.calls["search"] += 1
        return super().search(*args, **kwargs)

    def browse(self, *args, **kwargs):
        self.calls["browse"] += 1
        return super().browse(*args, **kwargs)

    def find_by_number(self, *args, **kwargs):
        self.calls["number"] += 1
        return super().find_by_number(*args, **kwargs)

    def get(self, item_id):
        self.calls["details"] += 1
        return super().get(item_id)

    def figures(self, item_id):
        self.calls["figures"] += 1
        return super().figures(item_id)

    @property
    def requests(self) -> int:
        return sum(self.calls.values())


@pytest.fixture
def fx(chat):
    catalog = FixtureCatalog(FIXTURE)
    chat.graph_deps.catalog = catalog
    chat.service._catalog = catalog
    chat.fixture = catalog
    return chat


def texts(reply):
    """The assistant texts of one reply, or of a whole history (a list of messages)."""
    messages = reply["messages"] if isinstance(reply, dict) else reply
    return [m["text"] for m in messages if m.get("role", "assistant") == "assistant"]


def found_visible(chat):
    return [r for r in chat.store.of_chat(chat.id) if r.visible]


def asked_questions(chat):
    return [a.get("fields") for a in chat.state()["objective"].get("history", [])]


# The scenarios script what the analyzer returns (its typed reading of each message) and test what local code does
# with it. Readings the analyzer owns (where it was bought, a removed theme, "worldwide") are scripted as such.

# --- A. The cow conversation: short answers never turn a theme search into a country overview ----------------------
def test_a_cow_conversation_keeps_the_cow_and_never_floods_found(fx):
    fx.start()
    first = fx.say("I have an Indian banknote with a cow", intent="describe",
                   criteria_update={"place": "India", "sides": [{"features": ["cow"]}]})
    assert fx.fixture.requests == 0 and "?" in texts(first)[0]  # one question, nothing searched yet
    # The model misreads the bare "any" as an overview: the local reading of the reply wins.
    fx.say("any", intent="overview", criteria_update={"place": "India"})
    state = fx.state()
    assert state["objective"]["mode"] == "identification" and state.get("overview") is not True
    assert any(t["term"] == "cow" for t in state["objective"]["themes"])
    assert fx.fixture.calls["browse"] == 0  # no currency overview
    for _ in range(3):  # answer whatever is asked with "any" until it searches
        if fx.state()["phase"] == "results" or fx.fixture.requests:
            break
        fx.say("any", intent="describe")
    asked = [tuple(f) for f in asked_questions(fx)]
    assert len(asked) == len(set(asked))  # never the same question twice
    assert fx.fixture.requests <= 1
    assert found_visible(fx) == []  # nothing linked to a cow: nothing in Found, no "found 50 matching"
    assert not any("found 50" in t.lower() or "found 7" in t.lower() for t in texts(fx.service.history(fx.id)))


# --- B. The squirrel: correction, grouped hypothesis, no duplicate titles, honest outcome --------------------------
SQUIRREL = Identification(title="50 Kapeek 1992 (Belarus)", country="Belarus", denomination="50", currency="Kapeek",
                          year_from=1992, year_to=1992, pick="P-1", reverse="squirrel",
                          description="Our model's hypothesis.")


def test_b_squirrel_correction_and_one_hypothesis_with_two_records(fx):
    fx.start()
    fx.say("a small note with a squirrel, probably Russian", intent="describe",
           criteria_update={"place": "Russia", "sides": [{"features": ["squirrel"]}]})
    fx.brain.identifications = [SQUIRREL]
    fx.say("Actually it is Belarusian, from 1992", intent="correct",
           criteria_update={"place": "Belarus", "year_from": 1992, "year_to": 1992})
    for _ in range(2):  # answer a remaining question, if any
        if fx.state()["phase"] == "results":
            break
        fx.say("I don't know", intent="describe")
    state = fx.state()
    assert state["criteria"]["countries"] == ["by"] and "ru" not in state["criteria"]["countries"]
    assert fx.fixture.requests == 1  # one page
    ids = [r["id"] for r in state["results"]]
    assert set(ids) == {"fx-by-50a", "fx-by-50b"}  # the rest of the page is considered, not presented
    assert all(r["shared_hypothesis"] == 2 for r in state["results"])
    assert state["search_outcome"] != "strong"
    reply = texts(fx.service.history(fx.id))[-1]
    assert "that match" not in reply and "one hypothesis" in reply
    saved = fx.store.of_chat(fx.id)
    assert len({(e.title, e.numista_id) for e in saved}) == len(saved)  # never one identity for two records
    assert all(e.description is None for e in saved)  # the hypothesis text is not copied onto each record


# --- C. Steam locomotives: scope question once, then a bounded, honest thematic answer -----------------------------
def test_c_steam_locomotives_ask_the_scope_once_then_stay_bounded(fx):
    fx.start()
    reply = fx.say("show me banknotes with steam locomotives", intent="describe", search_mode="thematic_search",
                   criteria_update={"sides": [{"features": ["steam locomotive"]}]})
    assert texts(reply) == [replies.question_for("country", "thematic_search", "banknote")]
    assert fx.fixture.requests == 0
    reply = fx.say("worldwide", intent="relax_constraint", criteria_update={"unrestricted_fields": ["country"]})
    state = fx.state()
    assert state["objective"]["statuses"].get("country") == "unrestricted"
    # No hypothesis from our model: a catalog page could not show what is depicted, so no request is made.
    assert fx.fixture.requests == 0 and state["search_decision"]["reason"] == "no_plausible_candidates"
    assert "steam locomotive" in texts(reply)[0] and found_visible(fx) == []


def test_c_steam_locomotive_is_not_every_train():
    from app.knowledge.themes import expand

    steam = expand("steam locomotive")
    assert "electric train" not in steam.same and "train" not in steam.same


# --- D. All Indian banknotes: one browse, honest coverage -----------------------------------------------------------
def test_d_all_indian_banknotes_is_one_overview_with_honest_coverage(fx):
    fx.brain.overview_info = CurrencyOverview(country="India", currency="Rupee", catalog_words=["Rupee", "Rupees"],
                                              year_from=1950, notes=[NoteName(title="10 Rupees", denomination="10")])
    fx.start()
    reply = fx.say("show me all Indian banknotes", intent="describe", search_mode="currency_overview",
                   criteria_update={"place": "India"})
    assert fx.fixture.calls == {"search": 0, "browse": 1, "number": 0, "details": 0, "figures": 0}
    text = texts(reply)[0]
    assert "whole collection is saved" not in text and len(fx.state()["results"]) == 5  # examples, not all 7
    assert "5 of the 7" in text and fx.state()["considered"]


# --- E. Cows, then "forget the cows, show all denominations" --------------------------------------------------------
def test_e_forgetting_the_theme_turns_into_an_overview(fx):
    fx.brain.overview_info = CurrencyOverview(country="India", currency="Rupee", catalog_words=["Rupees"])
    fx.start()
    fx.say("Indian banknotes with cows", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", "sides": [{"features": ["cows"]}]})
    assert fx.state()["objective"]["mode"] == "thematic_search"
    fx.say("Actually, forget the cows. Show all denominations.", intent="describe", search_mode="currency_overview",
           criteria_update={"removed_features": ["cows"]})
    state = fx.state()
    assert state["objective"]["themes"] == [] or all(t["status"] != "required" for t in state["objective"]["themes"])
    assert state["objective"]["mode"] == "currency_overview" and fx.fixture.calls["browse"] == 1


# --- F. "I don't know the country, denomination or year" -------------------------------------------------------------
def test_f_unknowns_are_never_asked_again(fx):
    fx.start()
    fx.say("I don't know the country, denomination or year", intent="describe",
           criteria_update={"unknown_fields": ["country", "denomination", "period"]})
    state = fx.state()
    for name in ("country", "denomination", "period"):
        assert state["objective"]["statuses"][name] == "unknown"
    asked = [f for fields in asked_questions(fx) for f in fields]
    assert not {"country", "denomination", "period"} & set(asked)
    assert fx.fixture.requests == 0


# --- G. Any denomination + elephants ----------------------------------------------------------------------------------
def test_g_any_denomination_with_elephants_searches_without_more_questions(fx):
    fx.start()
    fx.brain.identifications = [Identification(title="10 Rupees (hypothesis)", country="India", denomination="10",
                                               currency="Rupees", year_from=2000, year_to=2010, reverse="elephant",
                                               description="Scripted hypothesis.")]
    fx.say("Indian banknotes with elephants, any denomination", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", "unrestricted_fields": ["denomination"],
                            "sides": [{"features": ["elephants"]}]})
    state = fx.state()
    assert state["objective"]["statuses"]["denomination"] == "unrestricted"
    assert fx.fixture.requests == 1 and [r["id"] for r in state["results"]] == ["fx-in-10"]
    assert state["results"][0]["theme_status"] in ("hypothesis", "reference")  # never "verified" from a summary
    assert found_visible(fx) == []  # thematic: saved only when the customer saves one


# --- H. German trains, but not electric trains ------------------------------------------------------------------------
def test_h_an_excluded_theme_is_kept_as_an_exclusion(fx):
    fx.start()
    fx.say("German banknotes with trains, but not electric trains", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "Germany", "sides": [{"features": ["trains"]}],
                            "excluded_features": ["electric trains"]})
    objective = fx.state()["objective"]
    assert objective["mode"] == "thematic_search"
    statuses = {t["term"]: t["status"] for t in objective["themes"]}
    assert statuses.get("electric trains") == "excluded" and statuses.get("trains") == "required"
    assert fx.state()["criteria"]["countries"] == ["de"]


# --- I. Bought in Germany, Austrian ---------------------------------------------------------------------------------
def test_i_where_it_was_bought_is_not_the_issuer(fx):
    fx.start()
    fx.say("I bought it in Germany, but I think it is Austrian", intent="describe",
           criteria_update={"place": "Austria", "bought_in": "Germany"})
    criteria = fx.state()["criteria"]
    assert criteria["countries"] == ["at"] and criteria["bought_in"] and "de" not in criteria["countries"]


# --- J. The model asks instead of searching ---------------------------------------------------------------------------
class ScriptedToolModel:
    def __init__(self, decide):
        self.decide, self.calls = decide, 0

    def bind_tools(self, tools, **kwargs):
        self.offered = sorted(t.name for t in tools)
        return self

    def invoke(self, messages):
        self.calls += 1
        return self.decide(messages)


def tool_call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"{name}-1"}])


def test_j_a_model_question_costs_no_request_and_runs_no_option_zero(fx):
    question = "Is there any text in Cyrillic script on it?"
    fx.graph_deps.search_model = ScriptedToolModel(lambda m: tool_call("ask_customer", field="other",
                                                                       question=question))
    fx.brain.identifications = [SQUIRREL]
    fx.start()
    reply = fx.say("a 1990s note with a squirrel and some coat of arms", intent="describe",
                   criteria_update={"year_from": 1990, "year_to": 1999, "denomination": "50",
                                    "sides": [{"features": ["squirrel", "coat of arms"]}]})
    assert texts(reply) == [question]
    assert fx.fixture.requests == 0 and fx.state()["search_decision"]["outcome"] == "clarify"


def test_j_no_decision_without_a_safe_rule_sends_nothing(fx):
    fx.graph_deps.search_model = ScriptedToolModel(lambda m: AIMessage("I am not sure."))
    fx.brain.identifications = [SQUIRREL]
    fx.start()
    fx.say("a 1990s note with a squirrel and some coat of arms", intent="describe",
           criteria_update={"year_from": 1990, "year_to": 1999, "denomination": "50",
                            "sides": [{"features": ["squirrel", "coat of arms"]}]})
    decision = fx.state()["search_decision"]
    assert decision["code"] == "no_decision" and decision["fallback"] is False and fx.fixture.requests == 0
    # No request, but the plausible hypothesis is not lost: it is shown as an unverified AI suggestion.
    [shown] = fx.state()["results"]
    assert shown["source"] == "ai" and shown["numista_id"] == "" and shown["verification"] == "unverified"


# --- K. Catalog switched off: knowledge only --------------------------------------------------------------------------
def test_k_catalog_off_answers_from_sourced_notes_without_requests(fx):
    fx.service.tool_settings = ToolSettings(build_registry(), InMemoryToolSettings(), {"catalog": "demo"})
    fx.service.tool_settings.update("user-1", {"local_only": True})
    fx.start()
    reply = fx.say("Belarus banknotes with a squirrel", intent="describe", search_mode="thematic_search",
                   criteria_update={"place": "Belarus", "sides": [{"features": ["squirrel"]}]})
    assert fx.fixture.requests == 0
    assert "kapeek" in texts(reply)[0].lower()  # our sourced motif note (Wikipedia), not catalog data


# --- L. Another search after an ambiguous result -----------------------------------------------------------------------
def test_l_searching_again_keeps_the_theme_and_never_repeats_a_paid_request(fx):
    test_b_squirrel_correction_and_one_hypothesis_with_two_records(fx)
    before = fx.fixture.requests
    fx.say("show me other results", intent="request_more_results")
    assert fx.fixture.requests == before  # the rest of the same page, from short-term memory
    assert any(t["term"] == "squirrel" for t in fx.state()["objective"]["themes"])
    fx.say("search again please", intent="describe", criteria_update={"other": []})
    assert fx.fixture.requests == before  # an equivalent request is never paid for twice
    assert any(t["term"] == "squirrel" for t in fx.state()["objective"]["themes"])


# --- Regressions found in the independent review ---------------------------------------------------------------------
def test_saving_in_a_thematic_search_adds_to_found_and_keeps_earlier_saves(fx):
    test_g_any_denomination_with_elephants_searches_without_more_questions(fx)
    fx.say("save number 1", intent="select", selected_numbers=[1])
    fx.say("show me the others", intent="request_more_results")  # a new list, from the same page
    fx.say("save number 1", intent="select", selected_numbers=[1])
    saved = {r.item_id for r in found_visible(fx)}
    assert "fx-in-10" in saved and len(saved) == 2 and fx.fixture.requests == 1


def test_a_number_already_looked_up_is_never_paid_again():
    from app.agent import lookup
    from app.agent.schemas import SearchCriteria
    from app.tools.registry import ToolRefused
    from app.agent.search_agent import SearchJob

    catalog = FixtureCatalog(FIXTURE)
    paid = lookup.Plan(lookup.BY_NUMBER, "hypothesis", codes=["by"], country="Belarus", number="1")
    job = SearchJob(catalog, None, "banknote", [], SearchCriteria(countries=["by"]), [], [],
                    already_searched={tuple(str(v) for v in paid.key())})
    with pytest.raises(ToolRefused):
        job.run_number("P-1", "Belarus")
    assert catalog.requests == 0


def test_the_fast_path_never_requests_a_country_the_customer_did_not_name():
    from app.agent import lookup
    from app.agent.schemas import SearchCriteria
    from app.domain.objective import SearchObjective
    from app.services.search_flow import _fast_path

    german_page = lookup.Plan(lookup.BY_COUNTRY, "hypothesis", codes=["de"], country="Germany")
    assert _fast_path([german_page], SearchCriteria(countries=["at"]), SearchObjective()) is None


def test_the_search_step_cannot_ask_the_same_question_twice(fx):
    question = "Is there a portrait on it?"
    fx.graph_deps.search_model = ScriptedToolModel(lambda m: tool_call("ask_customer", field="theme",
                                                                       question=question))
    fx.brain.identifications = [SQUIRREL]
    fx.start()
    criteria = {"year_from": 1990, "year_to": 1999, "denomination": "50", "sides": [{"features": ["squirrel"]}]}
    assert texts(fx.say("a 1990s 50 note with a squirrel", intent="describe", criteria_update=criteria)) == [question]
    reply = fx.say("I don't know", intent="describe")
    assert texts(reply) != [question]
    decision = fx.state()["search_decision"]
    assert decision["code"] == "question_already_asked_or_no_rounds_left" and fx.fixture.requests == 0


def test_the_issuer_question_is_asked_once(chat):
    chat.start()
    first = chat.say("it says Banco Nacional", intent="describe",
                     criteria_update={"place": "Banco Nacional", "era": "unknown", "denomination": "10"})
    assert "Which country" in texts(first)[-1]
    second = chat.say("no idea", intent="describe")
    assert "Which country" not in texts(second)[-1]


def test_an_unlinked_new_page_keeps_the_list_on_screen(fx):
    test_b_squirrel_correction_and_one_hypothesis_with_two_records(fx)
    before = [r["id"] for r in fx.state()["results"]]
    fx.brain.identifications = []
    fx.say("it might also show a castle", intent="refine", criteria_update={"sides": [{"features": ["castle"]}]})
    assert [r["id"] for r in fx.state()["results"]] == before  # numbers on screen still mean the same items


def test_show_the_others_never_lists_what_the_customer_excluded():
    from app.domain.ranking import Code, Ranked
    from app.domain.objective import SearchMode
    from app.services.presentation import select

    def ranked(item_id, evidence):
        return Ranked(item_id=item_id, customer_score=0, hypothesis_score=0, prior=0, evidence=evidence, conflicts=0,
                      hypothesis=None)

    selection = select([ranked("a", [Code.THEME_EXCLUDED]), ranked("b", [])], {"a": None, "b": None},
                       SearchMode.THEMATIC_SEARCH)
    assert [r.item_id for r in selection.considered] == ["b"] and selection.ruled_out == 1
