"""Regressions for the simplification (offline: synthetic catalog, scripted model, no network, no paid model).

The analyzer (one structured LLM call per message) owns the reading of the customer's words; these tests script its
typed output as the model would return it and check what local code does with it: validation, the objective, unit
comparison, ranking, filtering of our notes, tool switches, re-evaluation and redaction.

A: the cow conversation        B: the squirrel conversation     C: units
D: India never answered by Kenya  E: periods in customer-facing notes  F: "More details" re-evaluates
G: switched-off tools stay off  H: redaction                     I: short replies keep the objective
J: model calls in a normal search
"""

import logging
from types import SimpleNamespace

import pytest

from app.agent.schemas import Identification, ItemDetails, SearchCriteria
from app.domain.denomination import compare_denominations, same_unit
from app.domain.objective import SearchMode, SearchObjective, ThemeTerm
from app.services import search_flow
from app.services.redaction import redact, redact_obj, sensitive_key
from app.tools import build_registry
from app.tools.settings import InMemoryToolSettings
from tests.test_scenarios import FIXTURE, FixtureCatalog, found_visible, note

ALL = build_registry().enabled({}, {})

# --- Synthetic Belarus records (made up for the tests; not catalog data) ----------------------------------------------
BELARUS = [
    note("fx-by-k50", "Belarus", "50 Kapeek", "Kapeek", "1992", title="50 Kapeek", reverse="a squirrel on a branch"),
    note("fx-by-k50v1", "Belarus", "50 Kapeek", "Kapeek", "1992", title="50 Kapeek (variant 1)", reverse=""),
    note("fx-by-k50v2", "Belarus", "50 Kapeek", "Kapeek", "1992", title="50 Kapeek (variant 2)",
         reverse="a hare in a forest"),
    note("fx-by-r50", "Belarus", "50 Rubles", "Rubles", "1992", title="50 Rubles", reverse="a bear"),
]
SQUIRREL = Identification(title="50 Kapeek 1992 (Belarus)", country="Belarus", denomination="50", unit="kopek",
                          unit_aliases=["kapeek", "kapeyek"], currency="Belarusian ruble", year_from=1992,
                          year_to=1992, reverse="squirrel", description="Our model's hypothesis.")


@pytest.fixture
def fx(chat):
    catalog = FixtureCatalog([*FIXTURE, *BELARUS])
    chat.graph_deps.catalog = catalog
    chat.service._catalog = catalog
    chat.fixture = catalog
    return chat


def brain_calls(chat) -> int:
    b = chat.brain
    return b.identify_calls + b.clarifications + b.overview_calls


# --- A. The exact cow conversation ------------------------------------------------------------------------------------
def test_a_the_cow_conversation_stays_a_theme_search_for_india(fx):
    fx.start()
    fx.say("the banknote contains a cow", intent="describe", criteria_update={"sides": [{"features": ["cow"]}]})
    fx.say("I don't know", intent="describe", criteria_update={"answers_last_question": "unknown"})
    fx.say("Nothing specific, I am interested in general", intent="change_search_mode",
           search_mode="thematic_search", criteria_update={"answers_last_question": "unrestricted"})
    fx.say("India", intent="describe", criteria_update={"place": "India"})
    fx.say("any", intent="overview")  # the model misreads the bare reply: the local safeguard keeps the objective
    state = fx.state()
    assert state["objective"]["mode"] == "thematic_search"
    assert state["criteria"]["countries"] == ["in"]
    assert [t["term"] for t in state["objective"]["themes"] if t["status"] == "required"] == ["cow"]
    assert state.get("overview") is not True and fx.fixture.calls["browse"] <= 1  # no unfiltered overview
    assert found_visible(fx) == []  # nothing claimed to show a cow is saved as found
    assert all(r.get("theme_status") != "verified" for r in state.get("results", []))  # summaries verify nothing


# --- B. The exact squirrel conversation ------------------------------------------------------------------------------
def squirrel_search(fx):
    fx.start()
    fx.brain.identifications = [SQUIRREL]
    fx.say("Belarus, with a squarrel", intent="describe",
           criteria_update={"place": "Belarus", "sides": [{"features": ["squirrel"]}]})
    if fx.state()["phase"] != "results":
        fx.say("1990s", intent="describe", criteria_update={"year_from": 1990, "year_to": 1999})
    return fx.state()


def test_b_the_squirrel_hypothesis_never_links_the_ruble_note(fx):
    state = squirrel_search(fx)
    assert state["criteria"]["countries"] == ["by"] and (state["criteria"]["year_from"], state["criteria"]["year_to"]) \
        == (1990, 1999)
    assert fx.fixture.calls["search"] + fx.fixture.calls["browse"] == 1  # one page
    linked = {r["id"] for r in state["results"] if r.get("identification")}
    assert "fx-by-r50" not in linked  # 50 rubles are not 50 kapeek
    assert {"fx-by-k50", "fx-by-k50v1", "fx-by-k50v2"} & linked
    by_id = {r["id"]: r for r in state["results"]}
    if "fx-by-r50" in by_id:  # shown at most as an unlinked record, after the kapeek ones
        assert by_id["fx-by-r50"]["number"] > min(by_id[i]["number"] for i in linked)
        assert "hypothesis_value_conflict" in fx.memory.get(fx.id, "fx-by-r50").match.evidence
    # Honest about variants: several records for one hypothesis, never one strong answer, none verified unseen.
    assert state["search_outcome"] != "strong"
    assert all(r["shared_hypothesis"] == len(linked) for r in state["results"] if r["id"] in linked)
    assert all(r["theme_status"] != "verified" for r in state["results"])  # summaries: not checked


def test_b_comparator_and_ranking_agree_on_units():
    from app.agent.compare import LocalComparator
    from app.services import evaluation

    kapeek, ruble = BELARUS[0], BELARUS[3]
    comparisons = LocalComparator().compare([SQUIRREL], [kapeek, ruble])
    assert [c.identification for c in comparisons] == [0, None]
    ranked, _ = evaluation.evaluate([(kapeek, None, 0), (ruble, None, 1)], SearchCriteria(countries=["by"]),
                                    [SQUIRREL], "banknote")
    assert ranked[0].item_id == "fx-by-k50" and ranked[0].hypothesis == 0
    assert ranked[1].hypothesis is None and "hypothesis_value_conflict" in ranked[1].evidence


# --- C. Units ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ours, theirs, expected", [
    ("50 cents", "50 dollars", "conflict"), ("50 Pfennig", "50 Deutsche Mark", "conflict"),
    ("10 paise", "10 rupees", "conflict"), ("50 Kapeek", "50 Rubles", "conflict"),
    ("50", "50 Kapeek", "amount"),  # an unknown unit is missing evidence, not a contradiction
    ("5 foo", "5 bar", "amount"),  # units we do not know are not guessed to differ
    ("50 kopecks", "50 Kapeek", "match"), ("1 Rouble", "1 Ruble", "match"), ("1 rupee", "1 Rupees", "match"),
    ("1/2 Penny", "½ Penny", "match"), ("2½ Shillings", "2 1/2 shillings", "match"),
    ("100", "200", "conflict"), ("10 Rupees", None, None),
    # A currency we know against a record printing another word: another currency (the 10 hryven search).
    ("10 hryven", "10 Shahiv", "conflict"), ("10 hryven", "10 Karbowanez", "conflict"),
    ("10 hryven", "10 Hryven", "match"), ("10 hryvnia", "10 Hrywen", "match"),
    ("10 hryven", "10 Lorem", "conflict"), ("10 lorem", "10 Hryven", "amount"),  # only a known unit of ours rules out
])
def test_c_unit_pairs(ours, theirs, expected):
    assert compare_denominations(ours, theirs) == expected


def test_c_a_model_alias_never_overrides_a_known_incompatible_unit():
    assert compare_denominations("50 kapeek", "50 rubles", aliases=["rubles"]) == "conflict"
    assert same_unit("zl", "zlotych", ["zlotych"]) is True  # an alias helps where the table knows nothing


# --- D / E. Our sourced notes fit the customer's place and period -----------------------------------------------------
class Deps:
    @staticmethod
    def knowledge(words, year_from, year_to, limit):
        return []


def objective(*themes) -> SearchObjective:
    return SearchObjective(mode=SearchMode.THEMATIC_SEARCH, themes=[ThemeTerm(term=t) for t in themes])


def test_d_an_india_theme_search_never_shows_a_kenyan_note():
    notes = search_flow.knowledge_notes(Deps, SearchCriteria(countries=["in"]), objective("elephant"), ALL)
    assert notes and all(n["places"] == ["in"] for n in notes)
    reply = search_flow.local_only_reply(Deps, SearchCriteria(countries=["in"]), objective("elephant"), ALL)
    assert "Kenya" not in reply and "Shillings" not in reply.title()


def test_d_an_excluded_country_is_never_shown():
    criteria = SearchCriteria(excluded_countries=["in"])
    assert all("in" not in n["places"] for n in search_flow.knowledge_notes(Deps, criteria, objective("elephant"),
                                                                             ALL))


def test_e_notes_outside_the_period_are_not_shown():
    criteria = SearchCriteria(year_from=1950, year_to=1960)
    assert search_flow.knowledge_notes(Deps, criteria, objective("elephant"), ALL) == []
    assert search_flow.reference_hypotheses(criteria, objective("elephant"), [], ALL) == []


def test_d_e_the_search_step_may_see_labelled_alternatives():
    result = build_registry().call("search_theme_knowledge", {"themes": ["elephant"], "country": "India"},
                                   __import__("tests.test_tools", fromlist=["context"]).context())
    places = {tuple(n["places"]): n["fits_place"] for n in result["reference_notes"]}
    assert places[("in",)] is True and places[("ke",)] is False  # labelled, never presented as a fit


# --- F. "More details" re-evaluates the full record -------------------------------------------------------------------
def test_f_more_details_checks_the_full_record_without_another_search(fx):
    state = squirrel_search(fx)
    numbers = {r["id"]: r["number"] for r in state["results"]}
    before = (fx.fixture.calls["search"] + fx.fixture.calls["browse"], brain_calls(fx), state["result_revision"],
              [(r["id"], r["number"]) for r in state["results"]])
    shows = fx.service.details(fx.id, numbers["fx-by-k50"], "user-1")
    assert "shows squirrel" in shows["check"]  # the full description confirms the theme
    silent = fx.service.details(fx.id, numbers["fx-by-k50v1"], "user-1")
    assert silent["check"] == ""  # no side descriptions at all: nothing to say, nothing claimed
    other = fx.service.details(fx.id, numbers["fx-by-k50v2"], "user-1")
    assert "does not mention squirrel" in other["check"] and "does not rule it out" in other["check"]
    if "fx-by-r50" in numbers:
        ruble = fx.service.details(fx.id, numbers["fx-by-r50"], "user-1")
        assert "does not fit the face value our AI expected" in ruble["check"]
    after = fx.state()
    assert (fx.fixture.calls["search"] + fx.fixture.calls["browse"], brain_calls(fx), after["result_revision"],
            [(r["id"], r["number"]) for r in after["results"]]) == before  # no search, no model call, same list
    assert fx.memory.get(fx.id, "fx-by-k50").match.evidence.count("theme_verified") == 1
    assert "squirrel on a branch" not in str(after)  # the catalog text stays in short-term memory


# --- G. Switched-off tools stay off -----------------------------------------------------------------------------------
def test_g_switched_off_knowledge_is_not_used_by_direct_calls():
    off = ALL - {"search_theme_knowledge", "search_issuer_knowledge"}
    criteria = SearchCriteria(countries=["in"], currency="Rupee")
    assert search_flow.knowledge_notes(Deps, criteria, objective("elephant"), off) == []
    assert search_flow.reference_hypotheses(criteria, objective("elephant"), [], off) == []
    assert search_flow.ambiguous_issuer(Deps, SearchCriteria(place_text="Banco Nacional"), off) is None


def test_g_switched_off_theme_notes_give_no_reference_hypotheses_in_a_chat(fx):
    on = build_registry().enabled({"search_theme_knowledge": False}, {"catalog": "demo"})
    fx.service.tool_settings = SimpleNamespace(enabled=lambda user_id: on, store=InMemoryToolSettings())
    squirrel_search(fx)
    assert all(i["source"] != "reference" for i in fx.state()["identifications"])


# --- H. Redaction -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, secret", [
    ("token=SYNTHETIC_12345", "SYNTHETIC_12345"),
    ("OPENROUTER_API_KEY=SYNTHETIC_12345", "SYNTHETIC_12345"),
    ("Cookie: foo=abc123; other=SYNTHETIC_12345", "abc123"),
    ("Cookie: foo=abc123; other=SYNTHETIC_12345", "SYNTHETIC_12345"),
    ('password: "abc SYNTHETIC_12345"', "SYNTHETIC_12345"),
    ('password: "abc SYNTHETIC_12345"', "abc "),
    ("key AIzaSyNTHETIC0123456789abcdefghijklmnop in a URL", "AIzaSyNTHETIC0123456789abcdefghijklmnop"),
])
def test_h_secrets_in_text(text, secret):
    assert secret not in redact(text)


def test_h_keys_are_normalised_and_counts_stay():
    data = {"token": "S1", "refreshToken": "S2", "secret_key": "S3", "numista_api_key": "S4", "Refresh-Token": "S5",
            "X-Api-Key": "S6", "nested": [{"clientSecret": "S7"}],
            "tokens_in": 10, "tokens_out": 20, "total_tokens": 30, "token_count": 40, "model": "m", "cost": 0.1,
            "duration": 2}
    out = redact_obj(data)
    assert not any(f"S{i}" in str(out) for i in range(1, 8))
    assert {k: out[k] for k in ("tokens_in", "tokens_out", "total_tokens", "token_count", "model", "cost",
                                "duration")} == {"tokens_in": 10, "tokens_out": 20, "total_tokens": 30,
                                                 "token_count": 40, "model": "m", "cost": 0.1, "duration": 2}
    assert not sensitive_key("max_tokens") and sensitive_key("GOOGLE_CLIENT_SECRET")


def test_h_the_developer_log_allowlists_nested_diagnostics():
    from app.agent import devlog

    shaped = devlog._shape("last_search", {"mode": "identification", "internal": {"raw": "SENTINEL"},
                                           "queries": [{"hits": 2, "payload": "SENTINEL"}],
                                           "agent": {"outcome": "searched", "debug": "SENTINEL",
                                                     "tool_calls": [{"tool": "x", "args": "SENTINEL"}]}})
    assert "SENTINEL" not in str(shaped) and shaped["queries"] == [{"hits": 2}]


def test_h_the_real_langsmith_client_redacts_before_sending(monkeypatch):
    """The real client object our tracing setup creates (no mock), with a network layer that refuses: the hooks
    redact what would be sent, and nothing is sent."""
    from langsmith import run_trees

    from app.services.redaction import install_tracing

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_pt_SYNTHETIC0000000000000000_000000")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "http://127.0.0.1:9")
    monkeypatch.setattr(run_trees, "_CLIENT", None, raising=False)
    attempted = []

    def refuse(self, method, url, *args, **kwargs):  # every HTTP request of the client: refused, recorded
        attempted.append(url)
        raise ConnectionError("no network in tests")

    monkeypatch.setattr("requests.Session.request", refuse)
    try:
        assert install_tracing()
        client = run_trees.get_cached_client()
        inputs = client._hide_run_inputs({"messages": ["my token=SYNTHETIC_12345"], "refreshToken": "SYNTHETIC_2"})
        outputs = client._hide_run_outputs({"text": "Cookie: a=SYNTHETIC_3; b=SYNTHETIC_4"})
        metadata = client._hide_run_metadata({"user_email": "someone@example.org", "tokens_in": 5})
        assert "SYNTHETIC" not in str(inputs) + str(outputs) and "@" not in str(metadata)
        assert metadata["tokens_in"] == 5
        assert all(url.endswith("/info") for url in attempted)  # at most the client's own info probe, no run data
    finally:
        monkeypatch.setattr(run_trees, "_CLIENT", None, raising=False)


# --- I. Short replies keep the objective ----------------------------------------------------------------------------
def test_i_a_short_reply_never_drops_a_theme_or_switches_the_mode(fx):
    fx.start()
    fx.say("Indian notes with cows", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", "sides": [{"features": ["cow"]}]})
    # A misreading that would drop the theme and relax everything: a short answer cannot do that.
    fx.say("any", intent="relax_constraint", search_mode="currency_overview",
           criteria_update={"removed_features": ["cow"], "unrestricted_fields": ["country", "period"]})
    state = fx.state()
    assert state["objective"]["mode"] == "thematic_search"
    assert any(t["term"] == "cow" and t["status"] == "required" for t in state["objective"]["themes"])
    assert state["criteria"]["countries"] == ["in"]  # a value we did not ask about stays


def test_i_a_named_relaxation_in_a_longer_message_applies(fx):
    fx.start()
    fx.say("Indian notes with cows", intent="describe", search_mode="thematic_search",
           criteria_update={"place": "India", "sides": [{"features": ["cow"]}]})
    fx.say("actually the country does not matter to me", intent="relax_constraint",
           criteria_update={"unrestricted_fields": ["country"]})
    state = fx.state()
    assert state["criteria"]["countries"] == [] and state["objective"]["statuses"]["country"] == "unrestricted"
    assert any(t["term"] == "cow" for t in state["objective"]["themes"])


def test_i_the_analyzer_is_told_what_we_asked(fx):
    fx.start()
    fx.say("the banknote contains a cow", intent="describe", criteria_update={"sides": [{"features": ["cow"]}]})
    asked = fx.state()["objective"]["asked"]
    fx.say("I don't know", intent="describe")
    assert fx.brain.last_known["asked"] == asked and fx.brain.last_known["themes"] == ["cow"]


# --- J. Model calls in a normal search --------------------------------------------------------------------------------
def test_j_a_normal_search_turn_makes_no_extra_model_calls(fx, caplog):
    caplog.set_level(logging.DEBUG)
    fx.start()
    fx.brain.identifications = [SQUIRREL]
    fx.say("a Belarusian 50 kapeek note from 1992 with a squirrel", intent="describe",
           criteria_update={"place": "Belarus", "denomination": "50 kapeek", "year_from": 1992, "year_to": 1992,
                            "sides": [{"features": ["squirrel"]}]})
    assert fx.state()["phase"] == "results"
    assert len(fx.brain.analyses) == 0  # one analysis for the message
    assert (fx.brain.identify_calls, fx.brain.clarifications, fx.brain.overview_calls) == (1, 0, 0)
    fx.service.details(fx.id, 1, "user-1")
    assert (fx.brain.identify_calls, fx.brain.clarifications, fx.brain.overview_calls) == (1, 0, 0)


def test_j_reference_hypotheses_need_no_model_and_respect_units():
    found = search_flow.reference_hypotheses(SearchCriteria(countries=["by"], year_from=1990, year_to=1999),
                                             objective("squirrel"), [], ALL)
    assert len(found) == 1 and found[0].source == "reference"
    assert compare_denominations(found[0].denomination, "50 Rubles") == "conflict"
    assert isinstance(found[0], Identification) and not isinstance(found[0], ItemDetails)
