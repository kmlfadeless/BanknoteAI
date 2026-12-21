"""The goals agent: what the customer wants beyond the identification (history, buying), pursued with tools.

When it runs (program logic: is there a goal to pursue at all?):
- a new result list, in a chat started with "Tell me about its history" and/or "I want to buy one";
- the customer confirmed a result ("Confirm match"), in such a chat;
- the customer pressed **History** or **Where to buy** under a result (that request is the goal of this run).
Without a goal it does not run: there is nothing to decide. Questions in the chat ("where can I buy it?", "tell me its
story") reach the question-answering agent, which is offered the same tools.

What the MODEL decides (tool calls, observations, next step): whether a goal is worth pursuing for which results
(how sure the identification is, what the customer asked), whether to write short introductions for several results
or a fuller story of one, which shop provider and search strategy (market language or English, currency spelling,
with or without the year or the catalogue reference) to try, whether the checked candidates of a search met the
goal or another strategy or provider is worth a try (partial matches, nothing relevant, quota exhausted, a temporary
failure), and when to stop.

What the SERVER enforces (GoalJob): the result numbers in scope; only our own identification facts go to the history
writer and the shop search (never Numista text; the catalog record's own Pick / KM number and years only for the shop search);
the shop query is built from permitted fields (the model picks options, never words); every page a search returns
is checked (app/services/offers.assess) before it is shown; the profile country; the customer's daily shop limit (both providers together); at most
MAX_SHOP_REQUESTS provider requests and MAX_HISTORY_CALLS writer calls per run; no repeat of a search already made in
this chat (same provider, query and country); nothing regenerated that exists. Model rounds: MAX_ROUNDS.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.agent import prompts
from app.services import budget, offers
from app.services.quota import QuotaRefused
from app.tools.builtin import GOAL_AGENT_TOOLS
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry, known_tool

log = logging.getLogger(__name__)

MAX_ROUNDS = 5
MAX_SHOP_REQUESTS = 3  # provider requests per run (each may add one semantic check of its results)
MAX_HISTORY_CALLS = 2
NOTE_CHARS = 300
LANGUAGE_NAMES = {"de": "German", "cs": "Czech", "da": "Danish", "es": "Spanish", "fi": "Finnish", "fr": "French",
                  "hu": "Hungarian", "it": "Italian", "nl": "Dutch", "no": "Norwegian", "pl": "Polish",
                  "pt": "Portuguese", "ro": "Romanian", "sv": "Swedish", "sk": "Slovak", "uk": "Ukrainian",
                  "en": "English"}


@dataclass
class GoalItem:
    """One listed result as the goals agent sees it: our own data only."""

    number: int
    ref_id: str
    status: str  # our coarse label: how sure the identification is
    facts: offers.ShopFacts | None  # None: no identification of our own (nothing to write or search with)
    history_facts: dict = field(default_factory=dict)  # our identification, for the history writer
    confirmed: bool = False


@dataclass
class GoalJob:
    kind: str
    items: dict[int, GoalItem]
    country: str  # the profile country code (trusted, from Settings)
    wants: dict  # {"history": bool, "buy": bool}: ticked at the start of the chat
    event: dict  # {"type": "new_list"} | {"type": "confirmed", "numbers": [...]} | {"type": "customer_asked", ...}
    user_id: str
    history_writer: Callable[[str, list[dict], bool], dict[int, str]] | None
    offer_search: offers.OfferSearch | None
    allowance: object | None  # the customer's daily shop searches (check / add), both providers
    offer_judge: offers.Judge | None = None  # the semantic check of the pages a search returned (one model call)
    history: dict = field(default_factory=dict)  # ref id -> {"intro": str, "detail": str}
    shop: dict = field(default_factory=dict)  # ref id -> {"provider", "country", "outcome", "offers": [...]}
    searched: list = field(default_factory=list)  # offers.query_key of the searches made in this chat
    shop_requests: int = 0
    history_calls: int = 0
    written: list = field(default_factory=list)  # (ref id, "intro" | "detail") written in this run
    diagnostics: list = field(default_factory=list)  # per shop search: strategy, counts, reason codes (dev log)

    # --- what the model is told ----------------------------------------------------------------------------------
    def brief(self) -> str:
        providers = (self.offer_search.configured() if self.offer_search else {})
        return json.dumps({
            "event": self.event,
            "customer_goals": {"history": bool(self.wants.get("history")), "buy": bool(self.wants.get("buy"))},
            "profile_country": offers.COUNTRIES[self.country].name,
            "shop_providers_configured": providers,
            "results": [{
                "number": item.number, "our_name": item.facts.name if item.facts else None,
                "how_sure": item.status, "confirmed_by_customer": item.confirmed,
                "only_result": len(self.items) == 1,
                "has_our_identification": item.facts is not None,
                "history_intro_written": bool(self.history.get(item.ref_id, {}).get("intro")),
                "history_detail_written": bool(self.history.get(item.ref_id, {}).get("detail")),
                "shop_search": self._shop_state(item),
                "search_options": self._options(item),
            } for item in self.items.values()],
        }, ensure_ascii=False)

    def _options(self, item: GoalItem) -> dict | None:
        if item.facts is None or not item.facts.usable:
            return None
        country = offers.COUNTRIES[self.country]
        return {"market_language": LANGUAGE_NAMES.get(country.lang, "English"),
                "currency_spellings": item.facts.spellings(country),
                "catalogue_reference_verified": item.facts.reference() is not None,
                "year_known": item.facts.year_range() is not None}

    def _shop_state(self, item: GoalItem) -> str:
        done = self.shop.get(item.ref_id)
        if not done:
            return "not searched"
        return f"{done['provider']}: {done['outcome']}, {len(done.get('offers') or [])} offers"

    # --- the tools' work -------------------------------------------------------------------------------------------
    def _item(self, number: int) -> GoalItem:
        item = self.items.get(number)
        if item is None:
            raise ToolRefused("goals", f"result {number} is not in the list")
        return item

    def write_intros(self, numbers: list[int]) -> dict:
        wanted = [self._item(n) for n in dict.fromkeys(numbers)]
        skipped = [{"number": i.number, "reason": "no identification of our own"} for i in wanted if i.facts is None]
        skipped += [{"number": i.number, "reason": "already written"} for i in wanted
                    if i.facts is not None and self.history.get(i.ref_id, {}).get("intro")]
        todo = [i for i in wanted if i.facts is not None and not self.history.get(i.ref_id, {}).get("intro")]
        if not todo:
            return {"outcome": "nothing_to_write", "skipped": skipped}
        texts = self._write(todo, detail=False)
        if texts is None:
            return {"outcome": "temporary_failure", "skipped": skipped}
        written = []
        for item in todo:
            if text := texts.get(item.number):
                self.history.setdefault(item.ref_id, {})["intro"] = text
                self.written.append((item.ref_id, "intro"))
                written.append(item.number)
        return {"outcome": "written" if written else "no_text", "written": written, "skipped": skipped}

    def write_detail(self, number: int) -> dict:
        item = self._item(number)
        if item.facts is None:
            return {"outcome": "insufficient_identification"}
        if self.history.get(item.ref_id, {}).get("detail"):
            return {"outcome": "already_written"}
        texts = self._write([item], detail=True)
        if texts is None:
            return {"outcome": "temporary_failure"}
        if not texts.get(number):
            return {"outcome": "no_text"}
        self.history.setdefault(item.ref_id, {})["detail"] = texts[number]
        self.written.append((item.ref_id, "detail"))
        return {"outcome": "written", "number": number}

    def _write(self, items: list[GoalItem], detail: bool) -> dict[int, str] | None:
        if self.history_writer is None:
            raise ToolRefused("write_history", "the history writer is not available")
        if self.history_calls >= MAX_HISTORY_CALLS:
            raise ToolRefused("write_history", "history was written twice in this step already")
        self.history_calls += 1
        try:
            return self.history_writer(self.kind, [i.history_facts | {"number": i.number, "how_sure": i.status}
                                                   for i in items], detail)
        except Exception as error:  # the observation says so; the agent decides what next
            log.warning("history writer failed: %s", type(error).__name__)
            return None

    def search_shops(self, provider: str, number: int, strategy: dict) -> dict:
        item = self._item(number)
        country = offers.COUNTRIES[self.country]
        language = strategy.get("language") if strategy.get("language") in offers.LANGUAGES else "local"
        spelling = str(strategy.get("currency_spelling") or "")
        base = {"provider": provider, "number": number, "country": country.name}
        if item.facts is None or not item.facts.usable:
            return base | {"outcome": "insufficient_identification"}
        if spelling and spelling.casefold() not in {s.casefold() for s in item.facts.spellings(country)}:
            raise ToolRefused(f"search_{provider}_offers", "currency_spelling must be one of the search_options")
        with_year = bool(strategy.get("include_year", True)) and item.facts.year_range() is not None
        with_reference = bool(strategy.get("include_catalogue_reference", True)) and item.facts.reference() is not None
        query = item.facts.query(country, language, spelling, with_year, with_reference)
        used = {"language": language, "currency_spelling": spelling or "usual", "year": with_year,
                "catalogue_reference": with_reference}
        base["strategy"] = used
        key = offers.query_key(provider, query, self.country)
        if key in self.searched:
            return base | {"outcome": "already_searched"}
        if self.offer_search is None:
            return base | {"outcome": "provider_unavailable"}
        if self.shop_requests >= MAX_SHOP_REQUESTS:
            raise ToolRefused(f"search_{provider}_offers", "shop search limit of this step reached")
        if self.allowance is not None:
            try:
                self.allowance.check(self.user_id)
            except QuotaRefused:
                return base | {"outcome": "daily_limit_reached"}
        before = self.offer_search.requests
        attempt = self.offer_search.search(provider, item.facts, self.country, query, self._judge())
        made = self.offer_search.requests - before
        if made:
            self.shop_requests += made
            if self.allowance is not None:
                self.allowance.add(self.user_id, made)
        if attempt.outcome in ("relevant_offers_found", "partial_matches_only", "no_relevant_offers"):
            self.searched.append(key)
        self.diagnostics.append({"provider": provider, "country": self.country, "strategy": used,
                                 "parameters": [n for n, v in (("issuer", item.facts.issuer),
                                                               ("face_value", item.facts.value),
                                                               ("currency", True), ("year", with_year),
                                                               ("catalogue_reference", with_reference)) if v],
                                 "outcome": attempt.outcome, **attempt.diagnostics()})
        kept = self.shop.get(item.ref_id)
        if attempt.outcome == "relevant_offers_found" or not (kept and kept.get("offers")):
            self.shop[item.ref_id] = {"provider": provider, "country": country.name,
                                      "outcome": offers.SHOWN_OUTCOME.get(attempt.outcome, attempt.outcome),
                                      "offers": [o.to_dict() for o in attempt.offers]}
        return base | attempt.observation()

    def _judge(self) -> offers.Judge | None:
        """The semantic check, within this message's model-call budget (refused: the deterministic checks decide)."""
        if self.offer_judge is None:
            return None

        def judge(facts: dict, candidates: list[dict]) -> dict[int, dict]:
            turn = budget.current()
            if turn is not None:
                turn.charge("model_calls")
            return self.offer_judge(facts, candidates)
        return judge


@dataclass
class GoalRun:
    outcome: str = "finished"  # finished | no_tools | provider_error | budget_exhausted | round_limit
    model_calls: int = 0
    steps: list[dict] = field(default_factory=list)  # tool, outcome, and the provider's outcome (our own codes)
    note: str = ""  # the agent's closing sentence for the customer (may be empty)

    def to_dict(self) -> dict:
        return {"outcome": self.outcome, "model_calls": self.model_calls, "steps": self.steps}


def run(model, registry: ToolRegistry, context: ToolContext, job: GoalJob) -> GoalRun:
    """model -> tool calls -> observations (ToolMessages) -> model ... until it answers without a tool call."""
    context.services["goals"] = job
    configured = job.offer_search.configured() if job.offer_search is not None else {}
    providers = {"search_tavily_offers": "tavily", "search_openrouter_offers": "openrouter"}
    # A provider that is not configured here is not offered (its tool would only report provider_unavailable).
    tools = [t for t in registry.offered(context, GOAL_AGENT_TOOLS)
             if t.name not in providers or configured.get(providers[t.name])]
    names = [t.name for t in tools]
    result = GoalRun()
    if not any(n in names for n in ("write_history_intros", "write_history", "search_tavily_offers",
                                    "search_openrouter_offers")):
        result.outcome = "no_tools"
        return result
    bound = model.bind_tools(tools)
    messages = [SystemMessage(prompts.GOAL_AGENT), HumanMessage(job.brief())]
    turn = budget.current()
    for _ in range(MAX_ROUNDS):
        if turn is not None:
            try:
                turn.charge("model_calls")
            except budget.BudgetExhausted:
                result.outcome = "budget_exhausted"
                return result
        try:
            reply: AIMessage = bound.invoke(messages)
        except Exception as error:  # the list stays as it is; nothing is lost
            log.warning("goals model failed: %s", type(error).__name__)
            result.outcome = "provider_error"
            return result
        result.model_calls += 1
        messages.append(reply)
        if not reply.tool_calls:
            result.note = " ".join(str(reply.content or "").split())[:NOTE_CHARS]
            return result
        for call in reply.tool_calls:
            name = known_tool(call["name"], registry.names())
            try:
                if call["name"] not in names:
                    raise ToolRefused(call["name"], "not a tool of this step")
                observation = registry.call(call["name"], call.get("args") or {}, context)
                status = "ok"
            except ToolRefused as error:
                observation, status = {"refused": error.reason}, "refused"
            except Exception as error:
                log.warning("goals tool %s failed: %s", name, type(error).__name__, exc_info=True)
                observation, status = {"error": type(error).__name__}, "error"
            step = {"tool": name, "outcome": status}
            if isinstance(observation, dict) and isinstance(observation.get("outcome"), str):
                step["result"] = observation["outcome"][:40]
            if isinstance(observation, dict) and observation.get("provider"):
                step["provider"] = observation["provider"]
            if status == "ok" and job.diagnostics and call["name"] in providers:
                step["search"] = job.diagnostics.pop()
            result.steps.append(step)
            messages.append(ToolMessage(json.dumps(observation, ensure_ascii=False, default=str),
                                        tool_call_id=call["id"], name=call["name"],
                                        status="success" if status == "ok" else "error"))
    result.outcome = "round_limit"
    return result


# --- From the chat's results to the agent's items (our own data only) ---------------------------------------------
def facts_of(ref, kind: str, record=None) -> tuple[offers.ShopFacts | None, dict]:
    """The permitted facts of a result: our model's identification (never the catalog record's text). For the shop
    search only, two facts of the catalog record in short-term memory (`record`, never persisted or sent to the
    history writer): its own Pick / KM number (a verified, standard catalogue reference; a lookup summary has no
    verified numbers) and the type's years. Our model's own number counts only when the record confirmed it."""
    one = ref.identification
    if one is None:
        return None, {}
    number = (one.pick if kind == "banknote" else one.km) if "catalogue number" in ref.checked else None
    type_years = ""
    if record is not None and getattr(record, "record", "full") == "full":
        ids = record.catalog_ids
        number = (ids.pick if kind == "banknote" else ids.krause) or number
        type_years = record.years or ""
    shop = offers.ShopFacts(kind=kind, name=one.title, issuer=one.country or "",
                            denomination=str(one.denomination or ""), currency=one.currency or "",
                            years=one.years() or "", number=number or "", type_years=type_years)
    history = {k: v for k, v in {"name": one.title, "issuer": one.country, "value": one.denomination,
                                 "currency": one.currency, "years": one.years(), "front": one.obverse,
                                 "back": one.reverse, "summary": one.description}.items() if v}
    return shop, history


def items_of(refs: dict, kind: str, selected_ids: set[str], status: Callable,
             record_of: Callable | None = None) -> dict[int, GoalItem]:
    found = {}
    for number, ref in refs.items():
        shop, history = facts_of(ref, kind, record_of(ref) if record_of else None)
        found[number] = GoalItem(number=number, ref_id=ref.id, status=status(ref), facts=shop,
                                 history_facts=history, confirmed=ref.id in selected_ids)
    return found


def view(state: dict, refs: dict) -> dict:
    """What the pages show for the current list: history texts and shop offers by list number."""
    history, shop = state.get("history") or {}, state.get("shop") or {}
    return {"history": {str(n): history[r.id] for n, r in refs.items() if history.get(r.id)},
            "offers": {str(n): shop[r.id] for n, r in refs.items() if shop.get(r.id)}}
