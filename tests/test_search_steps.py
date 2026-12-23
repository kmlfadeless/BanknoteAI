"""The steps of one search turn (app/services/search_flow.py) and from its records to the list
(app/services/search_results.py), one at a time. Whole turns are in test_search_workflow.py and test_scenarios.py."""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.agent import lookup, picture_check, search_agent
from app.agent.catalog import CatalogError
from app.agent.compare import LocalComparator
from app.agent.memory import ShortTermMemory
from app.agent.numista import NumistaCatalog
from app.agent.schemas import CatalogIds, Identification, ItemDetails, ResultRef, SearchCriteria, ai_id
from app.agent.search_agent import AgentRun, SearchJob
from app.domain.objective import Asked, SearchMode, SearchObjective, ThemeTerm
from app.domain.ranking import Code, Ranked
from app.services import budget, search_flow, search_results
from app.services.quota import InMemoryQuota, QuotaPolicy
from app.tools import build_registry
from app.tools.graph import make_graph_tools
from app.tools.registry import ToolContext
from tests.test_numista import TYPE_420, FakeSession, hit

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
    requests = deps.catalog.requests
    deps.memory.forget("c")
    again = search(deps, paid)  # expired: asking again is a new request, one per message like any other
    assert [h["id"] for h in again["catalog_hits"]] == ["n1"] and deps.catalog.requests == requests + 1
    assert again["searched_keys"] == paid["searched_keys"]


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
    assert deps.memory.get("c", "n1") is not None  # the whole page stays in memory: it is not taken for expired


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


# --- A catalogue number the search agent looks up on its own ----------------------------------------------------------
class Numbers(Shelf):
    """Only number lookups find something: one record per number. Records what was asked."""

    def __init__(self):
        super().__init__()
        self.asked = []

    def find_by_number(self, kind, codes, country, number, trace):
        self.asked.append((*codes, number))
        self.items = [] if number == "404" else [item(f"n{number}")]
        return self._page(trace)


class Agent:
    """A scripted search agent: calls search_by_catalog_number with `number`, then says nothing more."""

    def __init__(self, number=None, country="Soviet Union"):
        self.number, self.country, self.told = number, country, []

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            self.told.append(str(messages[-1].content))
            return AIMessage("done")
        return AIMessage("", tool_calls=[{"name": "search_by_catalog_number", "id": "1",
                                          "args": {"number": self.number, "country": self.country}}])


UNSURE = {"year_from": 1961}  # no country: no page is preferred to a number, and nothing is a safe fallback


def numbers():
    agent, catalog = Agent(), Numbers()
    deps, paid = made(catalog, search_model=agent), state(UNSURE, guess())

    def turn(number, **changed):
        agent.number = number
        paid.update(changed)
        update = search(deps, paid)
        paid.update(update)
        return update
    return SimpleNamespace(agent=agent, catalog=catalog, deps=deps, state=paid, turn=turn)


def ids(update):
    return [h["id"] for h in update["catalog_hits"]]


def test_a_number_the_agent_adds_is_recorded_like_a_planned_one():
    chat = numbers()
    update = chat.turn("P-222")
    assert ids(update) == ["n222"] and update["last_search"]["requests"] == 1
    [index] = update["plans_done"]
    assert update["search_plans"][index]["number"] == "222" and index == update["last_search"]["plan"]
    [key], [(page_key, page)] = update["searched_keys"], update["searched_pages"].items()
    assert "|".join(key) == page_key and page == [{"id": "n222", "found_by": lookup.BY_NUMBER}]  # ids only


def test_the_same_number_in_later_turns_is_reused_without_a_request():
    chat = numbers()
    chat.turn("P-222")
    for criteria in (UNSURE, {"year_from": 1962}):  # also after the customer changed something
        again = chat.turn("222", criteria=SearchCriteria(**criteria).model_dump())
        assert ids(again) == ["n222"] and again["last_search"]["requests"] == 0
        assert again["search_decision"] == {"by": "model", "outcome": "searched", "code": "reused_equivalent_search"}
    assert chat.catalog.asked == [("soviet_union", "222")] and len(chat.state["searched_keys"]) == 1


def test_a_later_plan_for_the_same_number_is_not_another_request():
    chat = numbers()
    chat.turn("P-222")
    chat.turn("P-222", identifications=[guess(pick="P-222").model_dump()])  # planned now, with the hypothesis's years
    [planned] = [i for i, p in enumerate(chat.state["search_plans"]) if p["number"] == "222"]
    assert planned in chat.state["plans_done"] and chat.catalog.asked == [("soviet_union", "222")]


def test_different_numbers_are_different_requests():
    chat = numbers()
    found = [ids(chat.turn(number)) for number in ("P-222", "P-222a", "P-223", "P-222a")]
    assert found == [["n222"], ["n222a"], ["n223"], ["n222a"]]
    assert [number for _, number in chat.catalog.asked] == ["222", "222a", "223"]
    assert len(chat.state["searched_pages"]) == 3


def test_an_expired_page_is_looked_up_again_when_asked_for():
    chat, now = numbers(), [0.0]
    chat.deps.memory = ShortTermMemory(3600, clock=lambda: now[0])
    chat.turn("P-222")
    now[0] = 3601
    update = chat.turn("P-222")
    assert ids(update) == ["n222"] and update["last_search"]["requests"] == 1 and chat.catalog.requests == 2
    now[0] += 3500
    assert ids(chat.turn("P-222")) == ["n222"] and chat.catalog.requests == 2  # in memory again: free


def test_an_empty_answer_expires_like_a_page():
    chat, now = numbers(), [0.0]
    chat.deps.memory = ShortTermMemory(3600, clock=lambda: now[0])
    for _ in range(2):
        assert chat.turn("P-404")["catalog_hits"] == [] and chat.catalog.requests == 1
    now[0] = 3601
    assert chat.turn("P-404")["catalog_hits"] == [] and chat.catalog.requests == 2


def test_a_repeated_search_counts_and_stops_at_the_quota():
    chat = numista_chat({"countries": ["ca"], "catalog_number": "P-222"})
    chat.turn("search_by_catalog_number", number="P-222", country="Canada")
    used = sum(chat.quota.by_family.values())
    chat.deps.memory.forget("c")
    chat.turn("search_by_catalog_number", number="P-222", country="Canada")
    assert chat.requests() == 2 and sum(chat.quota.by_family.values()) > used
    chat.deps.memory.forget("c")
    chat.quota.policy = QuotaPolicy(monthly_limit=1, safety_reserve=0)
    chat.turn("search_by_catalog_number", number="P-222", country="Canada")
    assert chat.requests() == 2 and chat.state["search_failed"]


def test_an_empty_answer_is_remembered_and_a_failed_one_is_not():
    chat = numbers()
    chat.turn("P-404")
    assert chat.turn("P-404")["catalog_hits"] == [] and chat.catalog.requests == 1
    chat.catalog.error = CatalogError("down")
    assert chat.turn("P-222")["search_failed"] and len(chat.state["searched_keys"]) == 1
    chat.catalog.error = None
    assert ids(chat.turn("P-222")) == ["n222"]  # retried


def test_a_reused_page_leaves_out_what_the_customer_rejected():
    chat = numbers()
    chat.turn("P-222")
    assert chat.turn("P-222", rejected_item_ids=["n222"])["catalog_hits"] == [] and chat.catalog.requests == 1


def test_the_tool_says_no_catalogue_text_about_reused_records():
    key = lookup.Plan(lookup.BY_NUMBER, "hypothesis", codes=["soviet_union"], number="222").key()
    job = SearchJob(Shelf(), LocalComparator(), "banknote", [], SearchCriteria(), [], [],
                    already_searched={tuple(str(v) for v in key)}, earlier_hits=lambda plan: [{"id": "n222"}])
    told = job.run_number("P-222", "Soviet Union")
    assert told["items_found"] == 1 and "without a new request" in told["note"] and "n222" not in str(told)
    assert job.settled and job.catalog.requests == 0


def test_a_reused_number_uses_no_quota():
    session = FakeSession(search_results=[[hit(TYPE_420)]])
    quota = InMemoryQuota()
    chat = numbers()
    chat.agent.country = "Canada"
    chat.deps.catalog = NumistaCatalog("test-key", session=session, quota=quota)
    assert len(chat.turn("P-222")["catalog_hits"]) == 1
    sent, used = len(session.calls), dict(quota.by_family)
    assert len(chat.turn("P-222")["catalog_hits"]) == 1
    assert len(session.calls) == sent and quota.by_family == used and used
    assert [path for path, _ in session.calls].count("/types") == 1


def test_hypotheses_with_one_number_share_its_request():
    guesses = [guess(pick="P-222"), guess("50 Rubles 1991", year=1991, pick="P-222"), guess(pick="P-223")]
    plans = search_flow.new_plans(made(), "banknote", guesses, SearchCriteria(countries=["soviet_union"]), IDENTIFY, [])
    assert [(p.number, p.members) for p in plans if p.method == lookup.BY_NUMBER] == [("222", [0, 1]), ("223", [2])]


# --- A reused page is presented like a new one, and costs nothing -----------------------------------------------------
class Script:
    """A search agent that makes one tool call per message: `call` = (tool, arguments)."""

    def __init__(self):
        self.call = None

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages):
        if isinstance(messages[-1], ToolMessage):
            return AIMessage("done")
        name, args = self.call
        return AIMessage("", tool_calls=[{"name": name, "id": "1", "args": args}])


def numista_chat(criteria, *guesses):
    """A chat on the real Numista adapter with a fake session and a counted quota; every /types page is the same
    record (the 5 Cents, in the customer's year if they gave one)."""
    record = hit(TYPE_420) | ({"min_year": criteria["year_from"], "max_year": criteria["year_to"]}
                              if "year_from" in criteria else {})
    session, quota, agent = FakeSession(search_results=[[record] for _ in range(9)]), InMemoryQuota(), Script()
    deps = made(NumistaCatalog("test-key", session=session, quota=quota), search_model=agent)
    chat = SimpleNamespace(deps=deps, state=state(criteria, *guesses), quota=quota)

    def turn(tool=None, more=False, **args):
        agent.call = (tool, args)
        chat.state.update(search(deps, chat.state, more=more))
        return shown(chat)
    chat.turn, chat.agent = turn, agent
    chat.requests = lambda: [path for path, _ in session.calls].count("/types")
    return chat


def shown(chat):
    """The catalog records the customer sees now."""
    update = search_results.rank_and_present(chat.deps, chat.state, "c", IDENTIFY)
    return [r["id"] for r in update.get("results", []) if r["source"] != "ai"]


def says(chat, **criteria):
    chat.state["criteria"] = SearchCriteria(**criteria).model_dump()


ARKTIKUGOL = guess("10 Roubles Arktikugol 1993", "Spitsbergen", "10 roubles", 1993)
MINE = {"year_from": 1993, "year_to": 1993}


def text_option(chat):
    plans = search_flow.new_plans(chat.deps, "banknote", [Identification(**g) for g in chat.state["identifications"]],
                                  SearchCriteria(**chat.state["criteria"]), IDENTIFY, [])
    return next(i for i, p in enumerate(plans) if p.method == lookup.BY_DESCRIPTION)


def test_the_same_title_words_are_searched_once():
    chat = numista_chat(MINE, ARKTIKUGOL)
    first = chat.turn("search_catalog", option=text_option(chat), title_words="Arktikugol")
    used, keys = dict(chat.quota.by_family), chat.state["searched_keys"]
    assert first and chat.requests() == 1 and len(keys) == 1
    for words in ("Arktikugol", "arktikugol"):
        assert chat.turn("search_catalog", option=text_option(chat), title_words=words) == first
        assert chat.state["search_decision"]["code"] == "reused_equivalent_search"
    assert chat.requests() == 1 and chat.quota.by_family == used and chat.state["searched_keys"] == keys
    chat.turn("search_catalog", option=text_option(chat), title_words="Spitsbergen")  # other words: another request
    assert chat.requests() == 2 and len(chat.state["searched_keys"]) == 2


def test_expired_title_words_are_searched_again():
    chat = numista_chat(MINE, ARKTIKUGOL)
    chat.turn("search_catalog", option=text_option(chat), title_words="Arktikugol")
    chat.deps.memory.forget("c")
    assert chat.turn("search_catalog", option=text_option(chat), title_words="Arktikugol")
    assert chat.requests() == 2 and len(chat.state["searched_keys"]) == 1


def test_the_review_step_reuses_title_words_too():
    chat = numista_chat(MINE, ARKTIKUGOL)
    first = chat.turn("search_catalog", option=text_option(chat), title_words="Arktikugol")
    chat.turn("finish_without_catalog", reason="insufficient_information")  # a new message, nothing searched yet
    used = dict(chat.quota.by_family)
    assert chat.state["catalog_hits"] == []
    chat.state["review"] = {"decision": {"action": "search", "plan": text_option(chat), "words": "Arktikugol"}}
    with budget.opened(budget.TurnBudget()):
        chat.state.update(search_flow.follow_up_search(chat.deps, chat.state, "u", "c", ALL, IDENTIFY))
    assert chat.state["search_decision"] == {"by": "model", "outcome": "searched", "code": "reused_equivalent_search"}
    assert shown(chat) == first and chat.requests() == 1 and chat.quota.by_family == used


NUMBER = {"number": "P-222", "country": "Canada"}


def test_the_customers_own_number_shows_the_same_record_again():
    chat = numista_chat({"catalog_number": "P-222"})
    assert chat.turn("search_by_catalog_number", **NUMBER) == ["numista-420"]
    used = dict(chat.quota.by_family)
    assert chat.turn("search_by_catalog_number", **NUMBER) == ["numista-420"]
    assert chat.state["search_decision"]["code"] == "reused_equivalent_search"
    assert chat.requests() == 1 and chat.quota.by_family == used


def test_the_customers_own_number_is_shown_again_when_every_plan_was_run():
    chat = numista_chat({"catalog_number": "P-222", "countries": ["ca"]})
    chat.deps.search_model = None
    assert chat.turn() == ["numista-420"]
    chat.turn(more=True)  # the text search
    requests = chat.requests()
    assert chat.turn() == ["numista-420"] and chat.requests() == requests == 2
    assert chat.state["catalog_hits"][0]["customer_number"]


def test_whose_number_it_is_follows_what_the_customer_says_now():
    chat = numista_chat({})
    assert chat.turn("search_by_catalog_number", **NUMBER) == []  # our model's idea: nothing supports the record
    assert chat.turn("search_by_catalog_number", **NUMBER) == []  # and a reused one is no better
    says(chat, catalog_number="P-222")
    assert chat.turn("search_by_catalog_number", **NUMBER) == ["numista-420"]
    says(chat, catalog_number="P-9")  # corrected: P-222 is not their number any more
    assert chat.turn("search_by_catalog_number", **NUMBER) == []
    assert chat.requests() == 1


@pytest.mark.parametrize("source, number, given, expected", [
    ("customer", "222", "P-222", True), ("customer", "222", "P-222a", False), ("customer", "222", None, False),
    ("hypothesis", "222", "P-222", False)])
def test_a_number_from_the_customer(source, number, given, expected):
    plan = lookup.Plan(lookup.BY_NUMBER, source, codes=["ca"], number=number)
    assert lookup.from_customer(plan, SearchCriteria(catalog_number=given)) is expected


def test_a_follow_up_that_finds_the_customers_record_again_keeps_it_and_adds_no_unrelated_ones():
    number_page, country_page = [item("mine")], [item("mine"), item("other", country="Canada", value="7 marks")]
    deps = made(Shelf(number_page))
    given = state({"countries": ["soviet_union"], "catalog_number": "P-222"}, guess(value="3 rubles"))
    given |= search(deps, given)
    deps.catalog.items = country_page
    given["review"] = {"decision": {"action": "search", "plan": 1}}
    with budget.opened(budget.TurnBudget()):
        given |= search_flow.follow_up_search(deps, given, "u", "c", ALL, IDENTIFY)
    assert {h["id"]: h["customer_number"] for h in given["catalog_hits"]} == {"mine": True, "other": False}
    update = search_results.rank_and_present(deps, given, "c", IDENTIFY)
    assert [r["id"] for r in update["results"] if r["source"] != "ai"] == ["mine"]


def test_checking_a_suggestion_reuses_a_page_with_a_rejected_record():
    ours, deps = guess(), made(Shelf([item("n1"), item("n2")]))
    given = state(SOVIET | {"year_from": 1961, "year_to": 1961}, ours, rejected_item_ids=["n1"])
    given |= search(deps, given)
    card = ResultRef(id=ai_id(ours), number=1, kind="banknote", numista_id="", found_by="", identification=ours,
                     source="ai")
    with budget.opened(budget.TurnBudget()):
        update = search_flow.verify_candidate(deps, {**given, "results": [card.model_dump()]}, "c", 1, ALL)
    assert update["last_verify"]["reused"] and deps.catalog.requests == 1


def test_a_left_out_record_already_in_memory_keeps_its_details():
    deps = made(Shelf([item("n1"), item("n2")]))
    deps.memory.put("c", [item("n1").model_copy(update={"record": "full", "obverse": "Lenin"})])  # opened before
    search(deps, state(SOVIET, guess(), rejected_item_ids=["n1"]))
    assert deps.memory.get("c", "n1").obverse == "Lenin" and deps.memory.get("c", "n2") is not None
