"""End-to-end regressions of the four manually found cases (offline; no network, no paid model).

The real graph and service with scripted readings of the customers' exact words (tests/manual_cases.py). The zero
euro cases go through the real Numista adapter over a fake HTTP session, because "no issuer of that name" is a
condition of the adapter; the others use the synthetic catalog. Unit-level checks of the same fixes are in
tests/test_manual_findings.py.
"""

import pytest

from app.agent import replies
from app.agent.schemas import CurrencyOverview, Identification, ResultRef, SearchCriteria
from tests import manual_cases as m
from tests.test_numista import turn as open_budget  # noqa: F401 (autouse fixture: an open turn budget)


def use(chat, catalog):
    chat.graph_deps.catalog = catalog
    chat.service._catalog = catalog
    return catalog


def results(chat) -> list[ResultRef]:
    return [ResultRef(**r) for r in chat.state().get("results", [])]


def last_text(reply) -> str:
    return reply["messages"][-1]["text"]


# --- 1. Zero euro notes ------------------------------------------------------------------------------------------
GATE_READING = {"denomination": "0 euro", "currency": "euro",
                "sides": [{"features": ["Brandenburger Tor", "Brandenburg Gate"]}]}  # no place: read locally
GATE_SUGGESTION = Identification(title="0 Euro - Brandenburger Tor", country="Zero euro souvenir notes",
                                 denomination="0", currency="Euro", year_from=2018, year_to=2018,
                                 obverse="Brandenburg Gate", description="Scripted.")


def test_a_zero_euro_note_with_the_gate_is_found_among_the_souvenir_notes(chat):
    catalog, session = m.zero_euro_numista()
    use(chat, catalog)
    chat.brain.identifications = [GATE_SUGGESTION]
    chat.start()
    chat.say(m.ZERO_EURO_GATE, intent="describe", search_mode="identification", criteria_update=GATE_READING)
    assert SearchCriteria(**chat.state()["criteria"]).countries == ["zero_euro"]  # not the Eurozone ("eu")
    [query] = session.types_queries()
    assert query["object_type"] == m.ZERO_EUROS and query["q"] == "Brandenburger Tor" and "issuer" not in query
    [ref] = results(chat)
    assert ref.id == "numista-3001" and ref.kind == "banknote" and ref.identification.title == GATE_SUGGESTION.title
    assert ref.url == "https://en.numista.com/3001" and {"country", "face value"} <= set(ref.checked)


def test_without_the_type_in_numistas_list_only_zero_euro_notes_are_kept(chat):
    catalog, session = m.zero_euro_numista(typed=False)
    trace = []
    found = catalog.browse("banknote", ["zero_euro", "de"], "", None, None, trace)
    [query] = session.types_queries()
    assert query["category"] == "exonumia" and query["q"] == "0 euro" and query["issuer"] == "germany"
    assert [i.id for i in found] == ["numista-3001", "numista-3005"]  # not the medal
    assert trace[-1] == {"zero_euro_filter": 1}


def test_a_note_that_contradicts_the_customer_never_replaces_our_suggestion(chat):
    """The live case: no zero euro note found, and a second search by the gate's name returns another note with it."""
    catalog, session = m.zero_euro_numista(empty=True)
    gate = catalog._from_search_hit(m.GATE_NOTE, "banknote")
    catalog.browse = lambda *args, **kwargs: [gate]
    use(chat, catalog)
    chat.brain.identifications = [GATE_SUGGESTION]
    chat.start()
    reply = chat.say(m.ZERO_EURO_GATE, intent="describe", search_mode="identification", criteria_update=GATE_READING)
    [ref] = results(chat)
    assert ref.source == "ai" and ref.verification == "unverified" and not ref.numista_id
    assert "The catalog records" not in str(reply["messages"][-1]["text"])  # nothing in the catalog shows the gate
    assert [i.item_id for e in chat.service.found("user-1") for i in e.items] == [ref.id]  # Mark note: not saved
    [left_out] = chat.state()["considered"]
    assert left_out["id"] == gate.id and {"country", "face value"} <= set(left_out["conflicts"])
    chat.say("show the others", intent="request_more_results")
    [shown] = results(chat)
    assert shown.verification == "contradicted" and shown.conflicts  # on request, for what it is


def test_a_zero_euro_note_the_catalog_lacks_is_still_suggested(chat):
    catalog, session = m.zero_euro_numista(empty=True)
    use(chat, catalog)
    chat.brain.identifications = [GATE_SUGGESTION]
    chat.start()
    chat.say(m.ZERO_EURO_GATE, intent="describe", search_mode="identification", criteria_update=GATE_READING)
    assert SearchCriteria(**chat.state()["criteria"]).countries == ["zero_euro"]
    assert len(session.types_queries()) == 1
    [ref] = results(chat)
    assert ref.source == "ai" and ref.identification.title == GATE_SUGGESTION.title  # never an empty answer


def test_zero_euro_notes_about_ukraine_are_the_souvenir_notes_naming_it(chat):
    catalog, session = m.zero_euro_numista()
    use(chat, catalog)
    chat.brain.overview_info = CurrencyOverview(country="Zero euro souvenir notes", currency="Euro",
                                                catalog_words=["Euro"])
    chat.start()
    chat.say(m.ZERO_EURO_UKRAINE, intent="describe", search_mode="thematic_search",
             criteria_update={"place": "Ukraine", "denomination": "0 euro", "currency": "euro"})
    assert SearchCriteria(**chat.state()["criteria"]).countries == ["zero_euro", "ua"]
    [query] = session.types_queries()
    assert query["object_type"] == m.ZERO_EUROS and query["issuer"] == "ukraine"  # not its page of hryvnia notes
    assert [r.id for r in results(chat)] == ["numista-3003"]  # filed under Ukraine


# --- 2. Belarus before the redenomination ------------------------------------------------------------------------
RUBEL = CurrencyOverview(country="Belarus", currency="Rubel", catalog_words=["Rubel"])  # titles say "Rubles"


@pytest.mark.parametrize("text, reading, expected", [
    (m.BELARUS_BEFORE, {"place": "Belarus", "year_to": 2016, "uncertain_fields": ["period"]},
     {i.id for i in m.BELARUS_OLD}),
    (m.BELARUS_AROUND, {"place": "Belarus", "year_from": 2015, "year_to": 2015, "uncertain_fields": ["period"]},
     {"bo-5000-2011", "bo-10000-2011", "bo-200000-2012"}),  # 2010-2020: nothing was issued in 2015 itself
])
def test_belarus_before_the_redenomination_lists_its_notes(chat, text, reading, expected):
    use(chat, m.manual_catalog())
    chat.brain.overview_info = RUBEL
    chat.start()
    reply = chat.say(text, intent="describe", search_mode="currency_overview", criteria_update=reading)
    shown = {r.id for r in results(chat)}
    assert shown and shown <= expected and len(shown) == min(len(expected), 5)
    assert last_text(reply) != replies.OVERVIEW_NOTHING.format(kinds_lower="banknotes")


# --- 3. A Soviet 1 kopek coin among 1 ruble coins ----------------------------------------------------------------
def test_one_kopeika_of_1991_is_the_kopek_coin_alone_without_a_question(chat):
    catalog = use(chat, m.manual_catalog())
    chat.start("coin")
    chat.say(m.KOPEIKA, intent="describe", search_mode="identification",
             criteria_update={"place": "USSR", "denomination": "1 kopeika", "year_from": 1991, "year_to": 1991})
    assert chat.state()["phase"] == "results" and chat.brain.clarifications == 0
    assert [r.id for r in results(chat)] == ["su-1k"]  # no 1 ruble coin: another unit
    assert catalog.calls["search"] + catalog.calls["browse"] == 1


# --- 4. Transnistria's plastic tokens ----------------------------------------------------------------------------
def test_transnistrian_plastic_tokens_are_a_thematic_search_not_the_currency(chat):
    use(chat, m.manual_catalog())
    chat.start("coin")
    chat.say(m.TOKENS, intent="describe", search_mode="currency_overview",
             criteria_update={"place": "Transnistria", "material": "plastic", "category": "tokens"})
    objective = chat.state()["objective"]
    assert objective["mode"] == "thematic_search"
    assert {t["term"] for t in objective["themes"] if t["status"] == "required"} == {"plastic", "tokens"}
    assert not chat.state().get("overview")
    shown = [r.id for r in results(chat)]
    assert not any(i.startswith("pmr-c") for i in shown)  # never the ordinary coins of the currency
