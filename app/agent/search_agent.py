"""The tool-calling search step: the model chooses what to do; the server decides what it may do.

The model sees the customer's objective (search mode, required and excluded themes, which fields are unknown or do not
matter), our hypotheses (our own model's, or our sourced reference notes) and the numbered catalog options (each ONE
request). It may:
- consult local tools (country, period, reference notes on issuers and themes, currency, calendar years), whose
  observations it receives and may act on;
- run ONE catalog lookup (`search_catalog` / `search_by_catalog_number`);
- ask the customer one question instead (`ask_customer`): no request;
- stop without a request (`finish_without_catalog`): not enough to search, answered from our notes, or nothing a
  catalog summary could verify.

`SearchJob` executes at most one catalog lookup per turn, whatever the model asks (the metered transport enforces the
same for Numista). Catalog records go to `job.hits` for the graph, never to the model.

The outcome is explicit (`AgentRun.outcome`), so the caller never confuses a decision with a failure:
searched | clarify | finished | no_decision (text without a tool call) | provider_error | budget_exhausted
| round_limit (also after refused or broken calls only) | catalog_off. Only for the failure outcomes may the caller use its
documented deterministic fallback; a decision (clarify, finished) is never overridden by a search.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass, field

from app.agent import countries, lookup, prompts
from app.agent.catalog import Catalog, CatalogError, catalog_number
from app.agent.compare import Comparator
from app.agent.schemas import Identification, ItemKind, SearchCriteria
from app.agent.tool_loop import ToolLoop
from app.tools.builtin import SEARCH_AGENT_TOOLS
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry

CATALOG_TOOLS = ("search_catalog", "search_by_catalog_number")
FAILURES = ("no_decision", "provider_error", "budget_exhausted", "round_limit")


def with_words(plan: lookup.Plan, wanted: str, candidates: list, criteria, tool: str) -> lookup.Plan:
    """The text search with an agent's title words, refused unless all of them are our own evidence."""
    if plan.method != lookup.BY_DESCRIPTION:
        raise ToolRefused(tool, "title_words only go with the text search option", "invalid_arguments")
    words = lookup.title_words(wanted, lookup.evidence_words(candidates, criteria))
    if not words:
        raise ToolRefused(tool, "title_words must be up to 5 words of our hypotheses or the customer's description",
                          "invalid_arguments")
    return dataclasses.replace(plan, words=words)


@dataclass
class SearchJob:
    catalog: Catalog
    comparator: Comparator
    kind: ItemKind
    candidates: list[Identification]
    criteria: SearchCriteria
    plans: list[lookup.Plan]
    trace: list[dict]
    limit: int = 24
    hits: list[lookup.Hit] = field(default_factory=list)
    done: list[int] = field(default_factory=list)  # plan indexes executed
    error: CatalogError | None = None
    objective: dict = field(default_factory=dict)  # SearchObjective.summary(): our own data
    decision: dict | None = None  # {"action": "clarify", "field", "question"} | {"action": "finish", "reason"}
    already_searched: set = field(default_factory=set)  # request keys of this chat whose page short-term memory has
    earlier_hits: Callable[[lookup.Plan], list[dict]] | None = None  # its hits still in short-term memory
    reused: list[dict] = field(default_factory=list)  # the hits of an earlier request, instead of a new one
    # The countries the customer named or their photo showed (with related issuers): what a page must stay within
    # to be preferred over a catalogue number our model inferred (lookup.stronger_page).
    observed_countries: set = field(default_factory=set)
    automatic: bool = True  # this turn's search was not asked for by the customer ("One more search" is)

    @property
    def searched(self) -> bool:
        return bool(self.done or self.reused) or self.error is not None

    @property
    def settled(self) -> bool:
        return self.searched or self.decision is not None

    def options(self) -> list[dict]:
        """The plans in our own words, for the model: what each request actually asks for."""
        out = []
        for index, plan in enumerate(self.plans):
            years = plan.year_from or plan.year_to
            what = {lookup.BY_COUNTRY: "one page of the country's items"
                    + (f" with face value {plan.value}" if plan.value else "")
                    + (f" with \"{plan.words}\" in the title" if plan.words else "") + (" in these years" if years else ""),
                    lookup.BY_NUMBER: f"catalogue number {plan.number}" + (
                        " (the customer's)" if plan.source == "customer"
                        else " (our model's guess: catalogue numbers are not printed on the item; unverified)"),
                    lookup.BY_DESCRIPTION: "text search of catalog titles: the face value and currency, or "
                                           "title_words you give (up to 5 distinctive words of our hypotheses or "
                                           "the customer's description: an issuer, place, organisation, series "
                                           "or monument a catalog title would name)"}[plan.method]
            stronger = self._stronger(plan)
            out.append({"option": index, "lookup": what, "countries": [countries.name_of(c) for c in plan.codes],
                        **({"face_value": plan.value} if plan.value else {}),
                        "years": [plan.year_from, plan.year_to], "source": plan.source,
                        **({"text_search": True} if plan.method == lookup.BY_DESCRIPTION else {}),
                        "covers_hypotheses": [self.candidates[i].title for i in plan.members
                                              if i < len(self.candidates)],
                        **({"not_now": f"option {stronger} covers the same hypotheses with "
                                          + ("the issuer the item itself shows" if plan.fallback else
                                             "the country and face value the customer gave or the photo showed")}
                           if stronger is not None else {})})
        return out

    def first_option(self) -> int:
        """The deterministic choice (a fast path, a fallback after a model failure): the first plan allowed now."""
        return next((i for i, plan in enumerate(self.plans) if self._stronger(plan) is None), 0)

    def run_option(self, option: int, title_words: str = "") -> dict:
        self._open("search_catalog")
        if option >= len(self.plans):
            raise ToolRefused("search_catalog", f"no option {option}; options are 0-{len(self.plans) - 1}")
        plan = self.plans[option]
        self._refuse_guess("search_catalog", plan)
        if title_words:
            plan = with_words(plan, title_words, self.candidates, self.criteria, "search_catalog")
        if earlier := self._earlier("search_catalog", plan):
            return earlier
        self.plans[option] = plan
        return self._execute(option)

    def _earlier(self, tool: str, plan: lookup.Plan) -> dict | None:
        """An equivalent request is not paid again while short-term memory has its page: the page, or a refusal when
        nothing of it is left to show. None: a new request. plan: as it would be sent, title words included."""
        if lookup.request_key(plan, self.criteria) not in self.already_searched:
            return None
        self.reused = self.earlier_hits(plan) if self.earlier_hits else []
        if not self.reused:
            raise ToolRefused(tool, "this was already looked up in this chat")
        return {"outcome": "found", "items_found": len(self.reused),
                "note": "looked up earlier in this chat: the same records again, without a new request"}

    def _stronger(self, plan: lookup.Plan) -> int | None:
        """A plan to run instead of this inferred catalogue number (only for the turn's automatic request)."""
        return lookup.stronger_page(plan, self.plans, self.observed_countries) if self.automatic else None

    def _refuse_guess(self, tool: str, plan: lookup.Plan) -> None:
        stronger = self._stronger(plan)
        if stronger is not None and plan.fallback:
            raise ToolRefused(tool, f"the photo reader's country is kept for a later search; option {stronger} looks "
                                    f"up the issuer the item itself shows, covering the same hypotheses: use it")
        if stronger is not None:
            raise ToolRefused(tool, f"catalogue number {plan.number} is our model's guess (catalogue numbers are not "
                                    f"printed on the item); option {stronger} looks up the country's items with the "
                                    f"face value the customer gave or the photo showed, covering the same "
                                    f"hypotheses: use it")

    def run_number(self, number: str, country: str | None) -> dict:
        self._open("search_by_catalog_number")
        wanted = catalog_number(number)
        if not wanted:
            raise ToolRefused("search_by_catalog_number", "not a catalogue number")
        codes = countries.find_places(country).countries if country else []
        codes = codes or list(self.criteria.countries)
        country = country or self.criteria.place_text or ""
        if not (codes or country):
            raise ToolRefused("search_by_catalog_number", "which country? A number alone is not unique")
        source = "customer" if catalog_number(self.criteria.catalog_number) == wanted else "hypothesis"
        members = [i for i, c in enumerate(self.candidates)
                   if catalog_number(c.pick if self.kind == "banknote" else c.km) == wanted]
        plan = lookup.Plan(lookup.BY_NUMBER, source, codes=codes, country=country, number=wanted,
                           members=members)
        self._refuse_guess("search_by_catalog_number", plan)
        for index, known in enumerate(self.plans):
            if known.key() == plan.key():
                return self._execute(index)
        if earlier := self._earlier("search_by_catalog_number", plan):
            return earlier
        self.plans.append(plan)
        return self._execute(len(self.plans) - 1)

    def ask(self, field_name: str, question: str) -> dict:
        self._open("ask_customer")
        self.decision = {"action": "clarify", "field": field_name, "question": " ".join(question.split())[:240]}
        return {"outcome": "the question will be sent; stop here"}

    def finish(self, reason: str) -> dict:
        self._open("finish_without_catalog")
        self.decision = {"action": "finish", "reason": reason}
        return {"outcome": "finished without a catalog request; stop here"}

    def _open(self, tool: str) -> None:
        if self.searched:  # one catalog lookup per turn, whatever the model asks
            raise ToolRefused(tool, "this message's catalog lookup is used; offer one more search")
        if self.decision is not None:
            raise ToolRefused(tool, "a decision was already made in this step")

    def _execute(self, index: int) -> dict:
        self.done.append(index)
        try:
            self.hits = lookup.execute(self.plans[index], self.catalog, self.comparator, self.kind, self.candidates,
                                       self.criteria, self.trace, self.limit)
        except CatalogError as error:
            self.error = error
            return {"outcome": "unavailable", "reason": getattr(error, "reason", "unavailable")}
        confirmed = sorted({self.candidates[h.identification].title for h in self.hits
                            if h.identification is not None and h.identification < len(self.candidates)})
        return {"outcome": "found" if self.hits else "nothing found", "items_found": len(self.hits),
                "linked_to_hypotheses": confirmed,
                "note": "catalog summaries carry no design descriptions: a theme is never verified by this lookup",
                "other_options_left": len([i for i in range(len(self.plans)) if i not in self.done])}


@dataclass
class AgentRun:
    steps: list[dict] = field(default_factory=list)  # tool, arguments (our data), outcome, chosen by the model
    model_calls: int = 0
    outcome: str = ""
    tools_offered: list[str] = field(default_factory=list)
    retrieval: list[str] = field(default_factory=list)  # local knowledge tools the model consulted

    def to_dict(self) -> dict:
        return {"outcome": self.outcome, "model_calls": self.model_calls, "tools_offered": self.tools_offered,
                "steps": self.steps, "retrieval": self.retrieval, "selected_by": "model"}


KNOWLEDGE_TOOLS = ("search_issuer_knowledge", "resolve_currency", "search_theme_knowledge")


def run(model, registry: ToolRegistry, context: ToolContext, job: SearchJob, max_rounds: int = 4) -> AgentRun:
    """The shared loop (tool_loop.py) until a catalog lookup ran, the model decided to ask or to stop, or a limit was
    reached. Failures are reported as outcomes, never turned into a search here."""
    context.services["search"] = job
    tools = registry.offered(context, SEARCH_AGENT_TOOLS)
    names = [t.name for t in tools]
    agent_run = AgentRun(tools_offered=names)
    if not any(n in names for n in CATALOG_TOOLS):
        agent_run.outcome = "catalog_off"
        return agent_run
    loop = ToolLoop("search", model, tools, registry, context, prompts.SEARCH_AGENT, _brief(job), max_rounds)
    while calls := loop.next_calls():
        for call in calls:
            # Nothing after a lookup or a decision runs in this turn (recorded as refused).
            result = loop.run_tool(call, refused="this turn already has a catalog lookup or a decision"
                                   if job.settled else None)
            agent_run.steps.append({"tool": result.name, "args": _safe_args(result.args), "outcome": result.status})
            if result.name in KNOWLEDGE_TOOLS and result.status == "ok":
                agent_run.retrieval.append(result.name)
        if job.settled:
            loop.outcome = "searched" if job.searched else \
                "clarify" if job.decision and job.decision["action"] == "clarify" else "finished"
            break
    agent_run.outcome, agent_run.model_calls = loop.outcome, loop.model_calls
    return agent_run


def _brief(job: SearchJob) -> str:
    """What the model needs to choose: the objective, the customer's criteria (their words), our hypotheses (with
    their source), the options. Our own data only."""
    criteria = job.criteria
    said = {k: v for k, v in {
        "place": criteria.place_text, "countries": [countries.name_of(c) for c in criteria.countries],
        "excluded_countries": [countries.name_of(c) for c in criteria.excluded_countries],
        "value": criteria.denomination, "currency": criteria.currency, "years": [criteria.year_from, criteria.year_to],
        "era": criteria.era, "catalogue_number": criteria.catalog_number, "bought_in": criteria.bought_in,
        "sides": [s.model_dump(exclude_defaults=True) for s in criteria.sides],
    }.items() if v and v != [None, None]}
    hypotheses = [{"n": i, "title": c.title, "country": c.country, "value": c.denomination, "years": c.years(),
                   "pick": c.pick, "km": c.km, "source": c.source} for i, c in enumerate(job.candidates)]
    return json.dumps({"item": job.kind, "objective": job.objective, "customer_said": said,
                       "our_hypotheses": hypotheses,
                       "about_catalogue_numbers": "pick and km in our hypotheses are our model's recollection, never "
                                                  "read from the item: unverified",
                       "search_options": job.options()},
                      ensure_ascii=False, default=str)


def _safe_args(args: dict | None) -> dict:
    return {k: (v if isinstance(v, (int, float, bool)) or v is None else str(v)[:80]) for k, v in (args or {}).items()}
