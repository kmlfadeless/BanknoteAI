"""The steps of one search turn (app/services/search_flow.py) and from its records to the list
(app/services/search_results.py), one at a time. Whole turns are in test_search_workflow.py and test_scenarios.py."""

from types import SimpleNamespace

import pytest

from app.agent import lookup, picture_check, search_agent
from app.agent.catalog import CatalogError
from app.agent.compare import LocalComparator
from app.agent.memory import ShortTermMemory
from app.agent.schemas import CatalogIds, Identification, ItemDetails, ResultRef, SearchCriteria, ai_id
from app.agent.search_agent import AgentRun, SearchJob
from app.domain.objective import Asked, SearchMode, SearchObjective, ThemeTerm
from app.domain.ranking import Code, Ranked
from app.services import budget, search_flow, search_results
from app.tools import build_registry
from app.tools.graph import make_graph_tools
from app.tools.registry import ToolContext

REGISTRY = build_registry()
ALL = REGISTRY.enabled({}, {})
IDENTIFY = SearchObjective()
THEMATIC = SearchObjective(mode=SearchMode.THEMATIC_SEARCH, themes=[ThemeTerm(term="cow")])


def guess(title="50 Rubles 1961", country="Soviet Union", value="50 rubles", year=1961, **fields):
    return Identification(title=title, country=country, denomination=value, year_from=year, year_to=year,
                          description=fields.pop("description", "Ours."), **fields)


def item(item_id="n1", country="Soviet Union", value="50 rubles", years="1961"):
    return ItemDetails(id=item_id, kind="banknote", title=value, country=country, years=years, denomination=value,
                       currency="ruble", short_description="", obverse="", reverse="",
                       catalog_ids=CatalogIds(numista="N#1"))


class Shelf:
    """A catalog that returns the same page for every request, and counts them."""

    def __init__(self, items=(), error=None):
        self.items, self.error, self.requests = list(items), error, 0

    def _page(self, trace):
        self.requests += 1
        if self.error:
            raise self.error
        trace.append({"hits": len(self.items)})
        return list(self.items)

    def browse(self, kind, codes, country, year_from, year_to, trace, value=None):
        return self._page(trace)

    def find_by_number(self, kind, codes, country, number, trace):
        return self._page(trace)

    def search(self, kind, criteria, limit, trace, words=""):
        return self._page(trace)

    def get(self, item_id):
        return None


def made(catalog=None, **fields):
    base = {"catalog": catalog or Shelf(), "comparator": LocalComparator(), "memory": ShortTermMemory(3600),
            "search_model": None, "registry": REGISTRY, "tools": make_graph_tools(None),
            "knowledge": lambda *args: []}
    return SimpleNamespace(**base | fields)


def state(criteria=None, *guesses, **fields):
    return {"item_kind": "banknote", "criteria": SearchCriteria(**(criteria or {})).model_dump(),
            "identifications": [g.model_dump() for g in guesses], **fields}


def search(deps, given, objective=IDENTIFY, more=False, enabled=ALL, **fields):
    with budget.opened(budget.TurnBudget()):
        return search_flow.run_search(deps, given, "u", "c", enabled, more=more, objective=objective, **fields)


SOVIET = {"countries": ["soviet_union"], "denomination": "50 rubles"}


# --- Plan -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("criteria, soft, countries, years, source", [
    ({"countries": ["ca"], "year_from": 1961}, {}, ["ca"], 1961, "customer"),
    ({"countries": ["ca"], "year_from": 1961}, {"period": "uncertain"}, ["ca"], None, "customer"),
    ({"year_from": 1961}, {}, ["soviet_union"], 1961, "hypotheses")])
def test_what_the_plans_are_made_from(criteria, soft, countries, years, source):
    planning, place_from = search_flow.planning_criteria(made(), SearchCriteria(**criteria), [guess()],
                                                         SearchObjective(statuses=soft))
    assert (planning.countries, planning.year_from, place_from) == (countries, years, source)


def test_a_thematic_search_never_asks_for_titles():
    criteria = SearchCriteria(**SOVIET)
    methods = [{p.method for p in search_flow.new_plans(made(), "banknote", [guess()], criteria, objective, [])}
               for objective in (IDENTIFY, THEMATIC)]
    assert lookup.BY_DESCRIPTION in methods[0] and methods[1] == methods[0] - {lookup.BY_DESCRIPTION}


@pytest.mark.parametrize("asked, outcome, code", [([], "clarify", "thematic_scope"),
                                                  (["country"], "finished", "thematic_ready")])
def test_a_theme_without_an_example_costs_no_request(asked, outcome, code):
    history = [Asked(fields=asked, mode=SearchMode.THEMATIC_SEARCH)]
    deps = made()
    update = search(deps, state(), THEMATIC.model_copy(update={"history": history}))
    assert (update["search_decision"]["outcome"], update["search_decision"]["code"]) == (outcome, code)
    assert ("agent_question" in update) is (outcome == "clarify") and deps.catalog.requests == 0


# --- Look up and remember ---------------------------------------------------------------------------------------------
def test_a_request_is_remembered_and_never_paid_twice():
    deps, given = made(Shelf([item()])), state(SOVIET, guess())
    first = search(deps, given)
    assert [h["id"] for h in first["catalog_hits"]] == ["n1"] and first["last_search"]["requests"] == 1
    assert len(first["searched_keys"]) == len(first["searched_pages"]) == len(first["plans_done"]) == 1
    # The same facts again: the plans not tried yet, then the pages in memory; never the same request.
    paid = {**given, **first}
    for _ in range(4):
        update = search(deps, paid)
        paid |= update
    assert update["search_decision"]["code"] == "reused_equivalent_search" and update["catalog_hits"]
    assert deps.catalog.requests == len(paid["searched_keys"]) == len(set(map(tuple, paid["searched_keys"])))
    deps.memory.forget("c")
    assert search(deps, paid)["search_decision"]["code"] == "equivalent_search_done"  # expired: still not paid again


def test_a_failed_request_may_be_repeated():
    update = search(made(Shelf(error=CatalogError("down"))), state(SOVIET, guess()))
    assert update["search_failed"] and update["plans_done"] == [] and "searched_keys" not in update


def test_rejected_records_and_ruled_out_countries_are_left_out_but_the_page_is_kept():
    deps = made(Shelf([item("n1"), item("n2"), item("n3", country="Canada")]))
    given = state(SOVIET | {"excluded_countries": ["ca"]}, guess(), rejected_item_ids=["n1"])
    update = search(deps, given)
    assert [h["id"] for h in update["catalog_hits"]] == ["n2"] and update["last_search"]["left_out"] == 2
    [page] = update["searched_pages"].values()
    assert [h["id"] for h in page] == ["n1", "n2", "n3"] and "rubles" not in str(page)  # ids only
    assert deps.memory.get("c", "n1") is None


def test_the_chosen_plan_of_the_review_step_runs_only_while_it_is_left():
    deps, given = made(Shelf([item()])), state(SOVIET, guess())
    given |= search(deps, given)
    [left] = [i for i in range(len(given["search_plans"])) if i not in given["plans_done"]][:1]
    chosen = search(deps, given, more=True, plan_index=left)
    assert chosen["search_decision"] == {"by": "model", "outcome": "searched", "code": "review_search_again"}
    again = search(deps, {**given, **chosen}, more=True, plan_index=given["plans_done"][0])
    assert again["search_decision"]["code"] in ("review_plan_not_left", "no_plan_left") and not again["catalog_hits"]
    assert deps.catalog.requests == 2


# --- The search agent's choice ----------------------------------------------------------------------------------------
QUESTION = {"action": "clarify", "field": "denomination", "question": "Which value?"}
CANADA = SearchCriteria(countries=["ca"])


@pytest.mark.parametrize("outcome, chosen, criteria, rounds, go_on, expected", [
    ("searched", None, CANADA, 0, True, {"outcome": "searched"}),
    ("clarify", QUESTION, CANADA, 0, False, {"outcome": "clarify"}),
    ("finished", {"action": "finish", "reason": "insufficient_information"}, CANADA, 0, False,
     {"outcome": "finished", "reason": "insufficient_information"}),
    ("catalog_off", None, CANADA, 0, False, {"outcome": "catalog_off", "reason": "catalog_off"}),
    *[(failure, None, CANADA, 0, True, {"fallback": True, "fallback_rule": "customer_country_page"})
      for failure in search_agent.FAILURES],
    ("no_decision", None, SearchCriteria(), 0, False, {"outcome": "finished", "reason": "no_safe_fallback"}),
    ("clarify", QUESTION, CANADA, 3, True, {"outcome": "clarify_refused", "fallback": True})])  # no rounds left
def test_a_decision_is_final_and_only_a_failure_falls_back(monkeypatch, outcome, chosen, criteria, rounds, go_on,
                                                           expected):
    page = lookup.Plan(lookup.BY_COUNTRY, "hypothesis", codes=["ca"], country="Canada")
    job = SearchJob(Shelf(), LocalComparator(), "banknote", [guess(country="Canada")], criteria, [page], [])
    job.decision, log = dict(chosen) if chosen else None, {}
    monkeypatch.setattr(search_agent, "run", lambda *args: AgentRun(outcome=outcome))
    context = ToolContext(user_id="u", chat_id="c", phase="describe", enabled=ALL)
    decision, on = search_flow._agent_decision(made(), {"clarification_rounds": rounds}, criteria, IDENTIFY, job,
                                               context, log)
    assert on is go_on and decision.items() >= expected.items() and decision["by"] == "model"
    assert log["agent"]["outcome"] == outcome and job.catalog.requests == 0


# --- From records to the list -----------------------------------------------------------------------------------------
def ranked(item_id="n1", **fields):
    base = {"customer_score": 1.0, "hypothesis_score": 0.0, "prior": 0.0, "evidence": [Code.VALUE_MATCH],
            "conflicts": 0, "hypothesis": None}
    return Ranked(item_id=item_id, **base | fields)


def test_a_hit_is_linked_to_its_hypothesis_and_an_expired_one_is_skipped():
    deps, guesses = made(), [guess(country="Canada", value="5 dollars"), guess()]
    deps.memory.put("c", [item("n1"), item("n2", country="Germany", value="7 marks")])
    hits = [{"id": "gone", "identification": None}, {"id": "n1", "identification": None},
            {"id": "n1", "identification": 0}, {"id": "n2", "identification": None}]
    entries = search_results.linked_records(deps, {"catalog_hits": hits}, "c", guesses)
    assert [(i.id, linked, prior) for i, linked, prior in entries] == [
        ("n1", 1, 1), ("n1", None, 4), ("n2", None, 5)]  # found for hypothesis 0: compared with that one only


@pytest.mark.parametrize("status, hypothesis, expected", [
    ("hypothesis", guess(source="reference"), "reference"), ("hypothesis", guess(), "hypothesis"),
    ("verified", guess(source="reference"), "verified"), ("unverified", None, "unverified")])
def test_a_reference_holds_statuses_and_no_catalog_text(status, hypothesis, expected):
    ref = search_results.record_ref(ranked(theme_status=status), item(), hypothesis, number=1, found_by="x")
    assert ref.theme_status == expected and ref.checked == ["face value"] and ref.numista_id == "N#1"
    assert "short_description" not in ref.model_dump() and "match" not in ref.model_dump()


def listed(number, hypothesis=None, **fields):
    return ResultRef(id=f"n{number}", number=number, kind="banknote", numista_id=f"N#{number}", found_by="x",
                     identification=hypothesis, **fields)


def suggested(refs, links, objective, *guesses):
    return search_results.with_suggestions(refs, links, list(guesses), SearchCriteria(), objective, state(), 1)


def test_suggestions_when_identifying_only_without_a_record():
    a, b = guess(), guess("5 Dollars", "Canada", "5 dollars", 2014)
    assert suggested([listed(1, a)], {"n1": 0}, IDENTIFY, a, b) == ([listed(1, a)], 0)
    refs, added = suggested([], {}, IDENTIFY, a, b)
    assert added == 2 and [(r.number, r.id, r.ai_only) for r in refs] == [(1, ai_id(a), True), (2, ai_id(b), True)]


def test_a_discovery_list_is_filled_in_the_models_order_without_covered_ones():
    cow = {"description": "a cow", "obverse": "cow"}
    first, covered, plain = guess("A", **cow), guess("B", value="10 rubles", **cow), guess("C", value="3 rubles")
    refs, added = suggested([listed(1), listed(2, covered)], {"n1": None, "n2": 1}, THEMATIC, first, covered, plain)
    assert added == 1  # `plain` does not claim the theme
    assert [(r.number, r.id) for r in refs] == [(1, ai_id(first)), (2, "n2"), (3, "n1")]  # no hypothesis: last


@pytest.mark.parametrize("refs, outcome, expected", [
    ([listed(1, guess())], "strong", "strong"), ([listed(1, guess()), listed(2, guess())], "strong", "ambiguous"),
    ([listed(1, guess()), listed(2)], "strong", "strong"), ([listed(1, guess()), listed(2, guess())], "weak", "weak"),
    ([listed(1, guess(), source="ai")], "strong", "ai_only")])
def test_the_outcome_says_what_the_list_shows(refs, outcome, expected):
    assert search_results.list_outcome(refs, outcome) == expected


@pytest.mark.parametrize("photos, scorer, available, expected", [
    ([], len, True, "no_customer_photo"), (["p"], None, True, "off"), (["p"], len, False, "unavailable"),
    (["p"], len, True, "available")])
def test_why_the_photo_tool_is_not_offered(monkeypatch, photos, scorer, available, expected):
    monkeypatch.setattr(picture_check, "available", lambda: available)
    assert search_results.photo_comparison(SimpleNamespace(picture_similarity=scorer), photos) == expected


@pytest.mark.parametrize("fields, count, expected", [
    ({"search_model": None}, 3, {}), ({}, 1, {"ranking": {"skipped": "fewer than two catalog results"}})])
def test_nothing_to_order_asks_no_model(fields, count, expected):
    deps = made(**{"search_model": object()} | fields)
    deps.memory.put("c", [item(f"n{n}") for n in range(1, count + 1)])
    given = state(results=[listed(n).model_dump() for n in range(1, 4)])
    assert search_results.rank_with_agent(deps, given, "u", "c", ALL) == expected
