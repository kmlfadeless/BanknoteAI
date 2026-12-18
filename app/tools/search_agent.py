"""The tool-calling search step: the model chooses which tools to use; the server decides what it may use.

`SearchJob` holds one turn's search (our plans, the customer's criteria, our model's hypotheses) and executes at most
ONE catalog lookup, whatever the model asks (the metered transport enforces the same for Numista). The model sees
the options described in our own data (our country codes, years, numbers), calls local tools (country, period,
reference notes, currency) to decide, then one catalog tool, and receives every tool's observation. Catalog records
go to `job.hits` for the graph, never to the model: it learns counts and which of OUR hypotheses were confirmed.

Bounded: model calls and tool calls are charged to the turn budget; the loop ends after the catalog lookup (no
extra model call just to say "done"). If the model searches nothing, the caller runs the best plan (fast path).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent import countries, lookup, prompts
from app.agent.catalog import Catalog, CatalogError, catalog_number
from app.agent.compare import Comparator
from app.agent.schemas import Identification, ItemKind, SearchCriteria
from app.services import budget
from app.tools.builtin import SEARCH_AGENT_TOOLS
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry

log = logging.getLogger(__name__)
CATALOG_TOOLS = ("search_catalog", "search_by_catalog_number")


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

    @property
    def searched(self) -> bool:
        return bool(self.done) or self.error is not None

    def options(self) -> list[dict]:
        """The plans in our own words, for the model."""
        out = []
        for index, plan in enumerate(self.plans):
            what = {lookup.BY_COUNTRY: "one page of the country's items in these years",
                    lookup.BY_NUMBER: f"catalogue number {plan.number}",
                    lookup.BY_DESCRIPTION: "text search with the customer's description"}[plan.method]
            out.append({"option": index, "lookup": what, "countries": [countries.name_of(c) for c in plan.codes],
                        "years": [plan.year_from, plan.year_to], "source": plan.source,
                        "covers_hypotheses": [self.candidates[i].title for i in plan.members
                                              if i < len(self.candidates)]})
        return out

    def run_option(self, option: int) -> dict:
        if option >= len(self.plans):
            raise ToolRefused("search_catalog", f"no option {option}; options are 0-{len(self.plans) - 1}")
        return self._execute(option)

    def run_number(self, number: str, country: str | None) -> dict:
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
        for index, known in enumerate(self.plans):
            if known.key() == plan.key():
                return self._execute(index)
        self.plans.append(plan)
        return self._execute(len(self.plans) - 1)

    def _execute(self, index: int) -> dict:
        if self.searched:  # one catalog lookup per turn, whatever the model asks
            raise ToolRefused("search_catalog", "this message's catalog lookup is used; offer one more search")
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
                "confirms_hypotheses": confirmed,
                "other_options_left": len([i for i in range(len(self.plans)) if i not in self.done])}


@dataclass
class AgentRun:
    steps: list[dict] = field(default_factory=list)  # tool, arguments (our data), outcome
    model_calls: int = 0
    stopped: str = ""

    def to_dict(self) -> dict:
        return {"steps": self.steps, "model_calls": self.model_calls, "stopped": self.stopped}


def run(model, registry: ToolRegistry, context: ToolContext, job: SearchJob, max_rounds: int = 4) -> AgentRun:
    """The loop: model -> tool calls -> observations -> model ..., until a catalog lookup ran, the model stops
    calling tools, or the turn's model / tool budget is used."""
    context.services["search"] = job
    tools = registry.as_langchain(context, SEARCH_AGENT_TOOLS)
    names = {t.name for t in tools}
    agent_run = AgentRun()
    if not any(n in names for n in CATALOG_TOOLS):
        agent_run.stopped = "catalog tools off"
        return agent_run
    bound = model.bind_tools(tools)
    messages = [SystemMessage(prompts.SEARCH_AGENT), HumanMessage(_brief(job))]
    turn = budget.current()
    for _ in range(max_rounds):
        if turn is not None:
            try:
                turn.charge("model_calls")
            except budget.BudgetExhausted:
                agent_run.stopped = "model budget"
                break
        reply: AIMessage = bound.invoke(messages)
        agent_run.model_calls += 1
        messages.append(reply)
        if not reply.tool_calls:
            agent_run.stopped = "model finished"
            break
        for call in reply.tool_calls:
            try:
                observation = registry.call(call["name"], call.get("args") or {}, context)
                status = "ok"
            except ToolRefused as error:
                observation, status = {"refused": error.reason}, "refused"
            except Exception as error:  # a tool failure is an observation, not a crash
                log.warning("search tool %s failed: %s", call["name"], type(error).__name__)
                observation, status = {"error": type(error).__name__}, "error"
            agent_run.steps.append({"tool": call["name"], "args": _safe_args(call.get("args")), "outcome": status})
            messages.append(ToolMessage(json.dumps(observation, ensure_ascii=False, default=str),
                                        tool_call_id=call["id"], name=call["name"],
                                        status="success" if status == "ok" else "error"))
        if job.searched:
            agent_run.stopped = "catalog lookup done"
            break
    else:
        agent_run.stopped = agent_run.stopped or "round limit"
    return agent_run


def _brief(job: SearchJob) -> str:
    """What the model needs to choose: the customer's criteria (their words), our hypotheses, the options."""
    criteria = job.criteria
    said = {k: v for k, v in {
        "place": criteria.place_text, "countries": [countries.name_of(c) for c in criteria.countries],
        "excluded": [countries.name_of(c) for c in criteria.excluded_countries], "value": criteria.denomination,
        "currency": criteria.currency, "years": [criteria.year_from, criteria.year_to], "era": criteria.era,
        "catalogue_number": criteria.catalog_number, "bought_in": criteria.bought_in,
        "sides": [s.model_dump(exclude_defaults=True) for s in criteria.sides],
    }.items() if v and v != [None, None]}
    hypotheses = [{"n": i, "title": c.title, "country": c.country, "value": c.denomination, "years": c.years(),
                   "pick": c.pick, "km": c.km} for i, c in enumerate(job.candidates)]
    return json.dumps({"item": job.kind, "customer_said": said, "our_hypotheses": hypotheses,
                       "search_options": job.options()}, ensure_ascii=False, default=str)


def _safe_args(args: dict | None) -> dict:
    return {k: (v if isinstance(v, (int, float, bool)) or v is None else str(v)[:80]) for k, v in (args or {}).items()}
