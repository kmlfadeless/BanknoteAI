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
the year strategy, with or without the catalogue reference) to try, whether the checked offers of a search are good
enough (the exact item, sellers serving the customer's country) or another strategy or provider is worth a try, and
when to stop: `finish_goals` with a reason code.

What the SERVER enforces (GoalJob): the result numbers in scope; only our own identification facts go to the history
writer and the shop search (never Numista text; the catalog record's own Pick / KM number for the query, its years
only for local checks); the shop query is built from permitted fields (the model picks options, never words); a year
range is never replaced by one year of it; every page a search returns is checked (app/services/offers.assess),
including the seller's market, before it is shown; the profile country; the customer's daily shop limit (both
providers together); at most MAX_SHOP_REQUESTS provider requests and MAX_HISTORY_CALLS writer calls per run; no repeat
of a search already made in this chat (same provider, query and country): for another result with the same search
facts the pages (this run) or the kept offers (an earlier message) are checked again for that result instead, without
a request, and the semantic check's verdicts are reused only for the same judging inputs (offers.judge_key); the
offers of every useful search of one run are combined per result (offers.combine); provider requests are counted per
call (the provider client is shared by all chats); nothing regenerated that exists. Model rounds: MAX_ROUNDS.

What the customer reads about shopping is ours, in English (app/agent/replies.py): the agent ends with a reason code
(finish_goals), its own words are not shown; history texts are written in English by the history writer. A
customer's request (a button, a question) is answered with a NEW message at the end of the chat; the goals of the
start of the chat are shown on the result cards.
"""

from __future__ import annotations

import functools
import json
import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from app.agent import prompts, replies
from app.agent.state import ReadState
from app.agent.tool_loop import ToolLoop, ToolResult
from app.services import budget, offers
from app.services.quota import ModelAllowance, QuotaRefused
from app.tools.builtin import GOAL_AGENT_TOOLS
from app.tools.registry import ToolContext, ToolRefused, ToolRegistry

log = logging.getLogger(__name__)

MAX_ROUNDS = 5
MAX_SHOP_REQUESTS = 3  # provider requests per run (each may add one semantic check of its results)
MAX_HISTORY_CALLS = 2
PROVIDERS = {"search_tavily_offers": "tavily", "search_openrouter_offers": "openrouter"}  # by tool
LANGUAGE_NAMES = {"de": "German", "cs": "Czech", "da": "Danish", "es": "Spanish", "fi": "Finnish", "fr": "French",
                  "hu": "Hungarian", "it": "Italian", "nl": "Dutch", "no": "Norwegian", "pl": "Polish",
                  "pt": "Portuguese", "ro": "Romanian", "sv": "Swedish", "sk": "Slovak", "uk": "Ukrainian",
                  "en": "English"}
# Why the agent stopped (finish_goals): each has a fixed English message where the customer needs one.
STOP_REASONS = ("goal_met", "no_suitable_offers", "results_not_told_apart", "not_sure_enough", "provider_problem",
                "limit_reached", "nothing_to_do")
SHOWN = ("relevant_offers_found", "partial_matches_only", "no_relevant_offers")  # the provider answered
DAILY_LIMIT_REACHED = {"outcome": "daily_limit_reached", "applies_to": "every shop provider: stop shopping"}


def _in_turn(lock: str):
    """A GoalJob method that runs one call at a time: a model may ask for several tools in one reply, and their threads
    would otherwise all read a limit, or the searches made, before any of them counts."""
    def decorate(method):
        @functools.wraps(method)
        def locked(self, *args, **kwargs):
            with getattr(self, lock):
                return method(self, *args, **kwargs)
        return locked
    return decorate


def _shop_query(tool: str, facts: offers.ShopFacts, country: offers.Country, strategy: dict) -> tuple[str, dict]:
    """(the query, the strategy used). The model picks among the result's own search options; anything else is
    refused, never searched."""
    language = strategy.get("language") if strategy.get("language") in offers.LANGUAGES else "local"
    spelling = str(strategy.get("currency_spelling") or "")
    if spelling and spelling.casefold() not in {s.casefold() for s in facts.spellings(country)}:
        raise ToolRefused(tool, "currency_spelling must be one of the search_options", "invalid_arguments")
    year = str(strategy.get("year_strategy") or "auto")
    if strategy.get("include_year") is False:
        year = "none"
    if year == "auto":
        year = facts.default_year()
    if year not in facts.year_options():
        raise ToolRefused(tool, f"year_strategy must be one of {facts.year_options()} for this result "
                                "(a year range is never searched as one year of it)", "invalid_arguments")
    with_reference = bool(strategy.get("include_catalogue_reference", True)) and facts.reference() is not None
    feature = facts.feature_words(str(strategy.get("feature") or ""))
    if strategy.get("feature") and not feature:
        raise ToolRefused(tool, "feature must be a few words of one of search_options.identifying_features",
                          "invalid_arguments")
    return facts.query(country, str(language), spelling, year, with_reference, feature), {
        "language": language, "currency_spelling": spelling or "usual", "year_strategy": year,
        "catalogue_reference": with_reference, "feature": bool(feature)}


@dataclass
class GoalItem:
    """One listed result as the goals agent sees it: our own data only."""

    number: int
    ref_id: str
    status: str  # our coarse label: how sure the identification is
    facts: offers.ShopFacts | None  # None: no identification of our own (nothing to write or search with)
    history_facts: dict = field(default_factory=dict)  # our identification, for the history writer
    confirmed: bool = False
    source: str = ""  # what the customer sees as the result's source ("Numista N#202676"); never sent to a model

    def known(self) -> offers.ShopFacts:
        """The facts of a result a shop search is made for (`_shop` refuses one without)."""
        if self.facts is None:
            raise ValueError(f"result {self.number} has no identification of our own")
        return self.facts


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
    allowance: ModelAllowance | None  # the customer's daily shop searches (check / add), both providers
    offer_judge: offers.Judge | None = None  # the semantic check of the pages a search returned (one model call)
    history: dict = field(default_factory=dict)  # ref id -> {"intro": str, "detail": str}
    shop: dict = field(default_factory=dict)  # ref id -> {"provider", "country", "outcome", "offers": [...], ...}
    searched: list = field(default_factory=list)  # offers.query_key of the searches made in this chat
    shop_requests: int = 0
    history_calls: int = 0
    written: list = field(default_factory=list)  # (ref id, "intro" | "detail") written in this run
    diagnostics: list = field(default_factory=list)  # per shop search: strategy, counts, reason codes (dev log)
    run: str = field(default_factory=lambda: uuid.uuid4().hex[:12])  # this run: its shop entries and messages
    # A search's candidates (pages and the semantic check's verdicts) for the other results with the same search
    # facts: this run's, and the chat's short-term memory (in this process only, dropped with the chat's catalog
    # data; never persisted, logged or sent anywhere).
    pages: dict = field(default_factory=dict)  # query key -> {"number", "pages", "judged": {judge key: verdicts}}
    remember: Callable[[str, dict], None] | None = None
    recall: Callable[[str], dict | None] | None = None
    searched_refs: list = field(default_factory=list)  # ref ids searched in this run, in order
    finish: dict | None = None  # finish_goals: {"reason", "numbers"}
    # Requests of this run that left no offers to show, and why (daily_limit_reached, insufficient_identification):
    # the customer reads our message for each, never a generic one.
    blocked: dict = field(default_factory=dict)  # ref id -> outcome code
    kept_after: dict = field(default_factory=dict)  # ref id -> the outcome of a search that left the older offers
    shop_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    history_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    limit_reached: bool = False  # the customer's daily shop limit: no provider is asked again in this run

    @property
    def placement(self) -> str:
        """Where the customer sees this run's answer: a request (a button or a question) gets a new chat message;
        the goals of the start of the chat go on the result cards."""
        return "chat" if self.event.get("type") in ("customer_asked", "conversation") else "card"

    # --- what the model is told ----------------------------------------------------------------------------------
    def brief(self) -> str:
        providers = (self.offer_search.configured() if self.offer_search else {})
        return json.dumps({
            "event": self.event,
            "customer_goals": {"history": bool(self.wants.get("history")), "buy": bool(self.wants.get("buy"))},
            "profile_country": offers.COUNTRIES[self.country].name,
            "shop_providers_configured": providers,
            "shop_requests_left": MAX_SHOP_REQUESTS - self.shop_requests,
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
                "our_years": item.facts.years or None,
                "year_strategies": item.facts.year_options(),
                "identifying_features": item.facts.query_features(),
                "same_search_facts_as": self.shares_facts_with(item)}

    def shares_facts_with(self, item: GoalItem) -> list[int]:
        """Other listed results whose permitted search facts are the same: one query fits them all, and the shop
        search cannot tell them apart (only our local checks can, where the catalog entries' years differ)."""
        if item.facts is None:
            return []
        mine = item.facts.fingerprint()
        return [other.number for other in self.items.values()
                if other.number != item.number and other.facts is not None and other.facts.fingerprint() == mine]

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

    @_in_turn("history_lock")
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
                entry = self.history.setdefault(item.ref_id, {})
                entry["intro"] = text
                if self.placement == "chat":
                    entry["intro_in_chat"] = True
                self.written.append((item.ref_id, "intro"))
                written.append(item.number)
        return {"outcome": "written" if written else "no_text", "written": written, "skipped": skipped}

    @_in_turn("history_lock")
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

    @_in_turn("shop_lock")
    def search_shops(self, provider: str, number: int, strategy: dict) -> dict:
        """One shop search for one result: the observation for the model. The same search is never sent twice in a
        chat; the pages of an earlier one are checked again for this result instead."""
        item = self._item(number)
        country = offers.COUNTRIES[self.country]
        tool = f"search_{provider}_offers"
        base = {"provider": provider, "number": number, "country": country.name}
        if item.facts is None or not item.facts.usable:
            self.blocked[item.ref_id] = "insufficient_identification"
            return base | {"outcome": "insufficient_identification"}
        if self.limit_reached:  # the same limit for both providers: nothing is asked again
            return base | DAILY_LIMIT_REACHED
        query, used = _shop_query(tool, item.facts, country, strategy)
        base["strategy"] = used
        shared = self.shares_facts_with(item)
        key = offers.query_key(provider, query, self.country)

        duplicate = None
        if earlier := self._earlier_search(item, key):
            if earlier["answered"]:
                self._log(item, provider, used, shared, "already_searched", {}, {
                    "of_result": earlier["number"], "reason": earlier["answered"], "request_made": False})
                self._show_kept(item)
                return base | {"outcome": "already_searched", "same_search_facts_as": shared}
            attempt, checked_again = self._check_again(item, provider, key, earlier)
            duplicate = {"of_result": earlier["number"], "reason": "same_query", "request_made": False,
                         "checked_again": checked_again}
        else:
            if self.offer_search is None:
                return base | {"outcome": "provider_unavailable"}
            if self.shop_requests >= MAX_SHOP_REQUESTS:
                raise ToolRefused(tool, "shop search limit of this step reached", "tool_budget")
            if not self._reserve_request():
                self._log(item, provider, used, shared, "daily_limit_reached", {}, None)
                self.limit_reached = True
                self.blocked[item.ref_id] = "daily_limit_reached"
                return base | DAILY_LIMIT_REACHED
            attempt = self._new_search(item, provider, query, key)

        if attempt.outcome in SHOWN and key not in self.searched:
            self.searched.append(key)
        self._log(item, provider, used, shared, attempt.outcome, attempt.diagnostics(), duplicate)
        self._keep(item, provider, attempt, key, used, shared, duplicate)
        observation = base | attempt.observation() | {"same_search_facts_as": shared,
                                                      "shop_requests_left": MAX_SHOP_REQUESTS - self.shop_requests,
                                                      "offers_for_this_result": self._kept_quality(item)}
        if duplicate:
            observation["checked_again_from_result"] = duplicate["of_result"]
        return observation

    def _earlier_search(self, item: GoalItem, key: str) -> dict | None:
        """The same search made before in this chat, or None: a request is needed. {"number": the result it was made
        for, "stored": its pages while short-term memory has them, "answered": why there is nothing to check again
        for this result ("" when there is)}.
        Kept offers answer only for the country they were found for (the key has the country; the kept offers are
        replaced when the profile country changes): a search of this country whose offers were replaced by another
        country's is made again, or checked again on its pages still in short-term memory."""
        here = offers.COUNTRIES[self.country].name
        stored = self._candidates(key)
        mine = self.shop.get(item.ref_id) or {}
        if mine.get("country") == here and key in (mine.get("keys") or []):
            found = {"number": item.number, "stored": stored, "answered": "same_result_same_query"}
            return found if stored or key in self.searched else None
        if stored:
            return {"number": stored["number"], "stored": stored, "answered": ""}
        if key not in self.searched:
            return None
        number = self._searched_by(key)
        if number is not None:
            return {"number": number, "stored": None, "answered": ""}
        replaced = any(key in (s.get("keys") or []) and s.get("country") != here for s in self.shop.values())
        return None if replaced else {"number": None, "stored": None, "answered": "earlier_search_not_kept"}

    def _check_again(self, item: GoalItem, provider: str, key: str, earlier: dict) -> tuple[offers.Attempt, str]:
        """An earlier search checked for this result (its own years), without a request: (the attempt, on what)."""
        country, stored = offers.COUNTRIES[self.country], earlier["stored"]
        if stored:  # ALL of that search's pages; the semantic check's verdicts only where it was told the same about
            # the item (same design words, years, ...)
            judged = dict(stored.get("judged") or {})
            told = offers.judge_key(item.known(), country)
            attempt = offers.assess(provider, stored["pages"], item.known(), country, self._judge(), judged.get(told))
            judged[told] = (judged.get(told) or {}) | attempt.verdicts
            self._keep_candidates(key, stored["number"], stored["pages"], judged)
            return attempt, "candidates"
        # Its candidates expired with the chat's short-term memory: only the shown offers are left.
        kept = self.shop.get(self.items[earlier["number"]].ref_id) or {}
        return offers.reassess(provider, kept.get("offers") or [], item.known(), country,
                               kept.get("judged_for", "")), "kept_offers"

    def _reserve_request(self) -> bool:
        """One search of the customer's daily allowance, checked and counted in one step: two searches at once cannot
        both take the last one. False: used up."""
        if self.allowance is not None:
            try:
                self.allowance.reserve(self.user_id, 1)
            except QuotaRefused:
                return False
        return True

    def _new_search(self, item: GoalItem, provider: str, query: str, key: str) -> offers.Attempt:
        """The provider request (one is reserved), its pages checked for this result and kept for the others."""
        sent: list = []  # this call's own requests (the provider client is shared by all chats)
        if self.offer_search is None:  # its tools are offered only with a configured provider
            return offers.Attempt(provider, "provider_unavailable")
        pages = self.offer_search.fetch(provider, query, self.country, sent)
        made = len(sent)
        self.shop_requests += made
        if self.allowance is not None and made != 1:  # reserved one; a request not sent is given back
            (self.allowance.release if made < 1 else self.allowance.add)(self.user_id, abs(made - 1))
        if isinstance(pages, str):
            return offers.Attempt(provider, pages)
        country = offers.COUNTRIES[self.country]
        attempt = offers.assess(provider, pages, item.known(), country, self._judge())
        self._keep_candidates(key, item.number, pages, {offers.judge_key(item.known(), country): attempt.verdicts})
        return attempt

    def _candidates(self, key: str) -> dict | None:
        found = self.pages.get(key)
        if found is None and self.recall is not None:
            found = self.recall(key)
        return found

    def _keep_candidates(self, key: str, number: int, pages: list, judged: dict) -> None:
        self.pages[key] = {"number": number, "pages": pages, "judged": judged}
        if self.remember is not None:
            self.remember(key, self.pages[key])

    def _show_kept(self, item: GoalItem) -> None:
        """The customer asked again for a result whose search was made before: its kept offers are the answer (a
        new message; no second identical request)."""
        kept = self.shop.get(item.ref_id)
        if self.placement == "chat" and kept and item.ref_id not in self.searched_refs:
            kept["placement"] = "chat"
            self.searched_refs.append(item.ref_id)

    def _searched_by(self, key: str) -> int | None:
        """The listed result whose kept shop search used this query (kept with the chat: hashes, not words), with
        its offers still of the current country."""
        here = offers.COUNTRIES[self.country].name
        for item in self.items.values():
            kept = self.shop.get(item.ref_id) or {}
            if kept.get("country") == here and key in kept.get("keys", []):
                return item.number
        return None

    def _log(self, item: GoalItem, provider: str, used: dict, shared: list, outcome: str, counts: dict,
             duplicate: dict | None) -> None:
        """The developer log of one search: where the facts came from, the year strategy, duplicates, the
        location filter and the market evidence (codes and counts; never words, pages or catalog values)."""
        facts = item.known()
        years = facts.year_range()
        sent = bool(facts.year_words(used["year_strategy"]))
        self.diagnostics.append({
            "provider": provider, "country": self.country, "strategy": used,
            "parameters": [n for n, v in (("issuer", facts.issuer), ("face_value", facts.value), ("currency", True),
                                          ("year", sent), ("catalogue_reference", used["catalogue_reference"]),
                                          ("identifying_feature", used.get("feature"))) if v],
            "facts_source": {"identification": "our_model", "years": "our_model" if years else "none",
                             "catalogue_reference": "catalog_record" if used["catalogue_reference"] else "none",
                             "local_year_check": "our_years+catalog_entry" if facts.entry_range() else "our_years"},
            "year": {"strategy": used["year_strategy"], "ours": "none" if years is None else
                     "exact" if years[0] == years[1] else "range", "sent": sent},
            "shared_facts_with": shared, "duplicate": duplicate, "outcome": outcome, **counts})

    def _keep(self, item: GoalItem, provider: str, attempt: offers.Attempt, key: str, used: dict, shared: list,
              duplicate: dict | None) -> None:
        if item.ref_id not in self.searched_refs:
            self.searched_refs.append(item.ref_id)
        kept = self.shop.get(item.ref_id)
        country = offers.COUNTRIES[self.country].name
        this_run = kept if kept and kept.get("run") == self.run and kept.get("country") == country else {}
        if this_run.get("offers") and attempt.outcome != "relevant_offers_found":
            return  # a weaker later answer of this step does not replace offers already found
        if kept and kept.get("country") == country and kept.get("offers") and not attempt.offers:
            # Nor does a later message's search that failed or found nothing. Its key is not theirs: `searched` has it
            # when the provider answered, and a failed one may be made again.
            self.kept_after[item.ref_id] = offers.SHOWN_OUTCOME.get(attempt.outcome, "failed")
            if self.placement == "chat":
                kept["placement"] = "chat"
            return
        found = attempt.offers
        if this_run.get("offers"):  # another useful search of this run: both kept, best first
            found = offers.combine(this_run["offers"], found)
        self.kept_after.pop(item.ref_id, None)  # found now, after a failure earlier in this step
        keys = list(dict.fromkeys([*((kept or {}).get("keys") or []), key]))
        self.shop[item.ref_id] = {
            "provider": provider, "country": country,
            "outcome": offers.SHOWN_OUTCOME.get(attempt.outcome, attempt.outcome),
            "offers": [o.to_dict() for o in found], "keys": keys, "run": self.run,
            "placement": self.placement, "year_strategy": used["year_strategy"], "shared_with": shared,
            "checked_again_from": duplicate["of_result"] if duplicate else None,
            "left_out_elsewhere": attempt.quality()["left_out_not_available"],
            # What the semantic check was told about the item (a hash): its verdicts on these offers count for
            # another result only when that is the same, also after the pages expired (offers.reassess).
            "judged_for": offers.judge_key(item.facts, offers.COUNTRIES[self.country]) if item.facts else ""}

    def _kept_quality(self, item: GoalItem) -> dict:
        """The offers the customer will see for this result after every search of this run (what the agent judges
        before stopping): counts only."""
        shown = (self.shop.get(item.ref_id) or {}).get("offers") or []
        return {"shown": len(shown), "exact_issue": sum(1 for o in shown if o.get("fit") == "exact_issue"),
                "serving_profile_country": sum(1 for o in shown if o.get("market") in ("local", "ships_here")),
                "page_not_checked": sum(1 for o in shown if o.get("checked") is False)}

    def nothing_left(self) -> list[int]:
        """The numbers the work was for, when it is plainly complete and no decision is left for the model: history
        only (buying neither a goal nor asked for) and every text it was asked for written in this step. Shopping
        always ends with the agent's own judgement (finish_goals)."""
        if self.wants.get("buy") or self.event.get("goal") == "buy" or self.shop_requests or not self.written:
            return []
        if self.event.get("type") == "customer_asked":
            item = self.items.get(self.event.get("number") or 0)
            return [item.number] if item is not None and any(r == item.ref_id for r, _ in self.written) else []
        if self.event.get("type") in ("new_list", "confirmed"):
            return list(dict.fromkeys(n for n, i in self.items.items() if any(r == i.ref_id for r, _ in self.written)))
        return []

    def finish_goals(self, reason: str, numbers: list[int]) -> dict:
        if self.finish is not None:
            raise ToolRefused("finish_goals", "already finished", "already_finished")
        if reason not in STOP_REASONS:
            raise ToolRefused("finish_goals", f"reason must be one of {list(STOP_REASONS)}", "invalid_arguments")
        self.finish = {"reason": reason, "numbers": [n for n in dict.fromkeys(numbers) if n in self.items]}
        return {"outcome": "finished; stop here"}

    def _judge(self) -> offers.Judge | None:
        """The semantic check, within this message's model-call budget (refused: the deterministic checks decide)."""
        ask = self.offer_judge
        if ask is None:
            return None

        def judge(facts: dict, candidates: list[dict]) -> dict[int, dict]:
            turn = budget.current()
            if turn is not None:
                turn.charge("model_calls")
            return ask(facts, candidates)
        return judge

    # --- what the customer reads: ours, in English -------------------------------------------------------------------
    def customer_messages(self) -> list[dict]:
        """This run's answer for the chat: [{"text", "offers": {...}} | {"text", "history": {...}} | {"text"}]. A
        request gets its offers and history introductions as new messages (a fuller story always is one); the
        start-of-chat goals only a short note when shopping was left out, saying why and how to continue."""
        out: list[dict] = []
        by_ref = {item.ref_id: item for item in self.items.values()}
        if self.placement == "chat":
            for ref_id, part in self.written:
                item = by_ref.get(ref_id)
                if part == "intro" and item is not None and item.facts is not None:
                    text = self.history[ref_id]["intro"]
                    out.append({"text": f"**History: number {item.number}, {item.facts.name}**\n\n{text}",
                                "history": {"number": item.number, "name": item.facts.name, "text": text,
                                            "part": "intro"}})
            for ref_id in self.searched_refs:
                item = by_ref[ref_id]
                if ref_id in self.shop:
                    out.append({"text": self._offers_text(item), "model_text": self._offers_text(item, source=False),
                                "offers": {"number": item.number, "ref_id": ref_id, "run": self.shop[ref_id]["run"]}})
            for ref_id, code in self.blocked.items():  # asked, and nothing to show: why, in our words
                if ref_id not in self.searched_refs and ref_id in by_ref:
                    out.append({"text": self.blocked_text(by_ref[ref_id], code)})
        elif self.limit_reached:  # the start-of-chat goals: one short note why shopping stopped
            out.append({"text": self.blocked_text(None, "daily_limit_reached")})
        elif self.wants.get("buy") and not self.searched_refs and self.event.get("type") == "new_list":
            if note := self._deferred_note():
                out.append({"text": note})
        return out

    def blocked_text(self, item: GoalItem | None, code: str) -> str:
        """Our English message for a shop request that could not search (no model words)."""
        if code == "daily_limit_reached":
            now = datetime.now(UTC)
            hours = max(1, round((24 * 3600 - (now.hour * 3600 + now.minute * 60 + now.second)) / 3600))
            limit = getattr(self.allowance, "daily_limit", offers.DAILY_LIMIT)
            return replies.SHOP_DAILY_LIMIT.format(limit=limit, hours=hours, s="" if hours == 1 else "s")
        missing = item.facts.missing() if item is not None and item.facts is not None else ""
        return replies.SHOP_NEEDS_MORE.format(number=item.number if item else "", missing=missing or (
            "the country or issuer, and its face value or its year and what is shown on it"))

    def _offers_text(self, item: GoalItem, source: bool = True) -> str:
        """The message's heading and summary. source False: without the N# (what a model may see later)."""
        shop = self.shop[item.ref_id]
        country = shop["country"]
        about = " · ".join(v for v in ((item.facts.years if item.facts else ""), item.source if source else "") if v)
        lines = [f"**Where to buy number {item.number}: {item.facts.name if item.facts else ''}**"
                 + (f" ({about})" if about else "")]
        found = shop.get("offers") or []
        if found:
            lines.append(replies.OFFERS_FOUND.format(count=len(found), s="" if len(found) == 1 else "s",
                                                     country=country))
            if any(o.get("market") == "unknown" for o in found):
                lines.append(replies.OFFERS_MARKET_UNKNOWN.format(country=country))
            if any(o.get("fit") == "same_type" for o in found):
                lines.append(replies.OFFERS_SAME_TYPE)
            if any(o.get("checked") is False for o in found):
                lines.append(replies.OFFERS_NOT_CHECKED)
        elif shop["outcome"] == "no_relevant_results":
            lines.append(replies.OFFERS_NONE.format(country=country))
        elif shop["outcome"] == "quota_exhausted":  # that provider's own allowance, not the customer's limit
            lines.append(replies.SHOP_PROVIDER_QUOTA)
        else:  # a temporary failure or a provider not available
            lines.append(replies.OFFERS_FAILED)
        if shop.get("left_out_elsewhere"):
            lines.append(replies.OFFERS_LEFT_OUT.format(count=shop["left_out_elsewhere"], country=country))
        if after := self.kept_after.get(item.ref_id):
            lines.append(replies.OFFERS_KEPT_AFTER[after])
        elif shop.get("run") != self.run:
            lines.append(replies.OFFERS_ALREADY)
        elif shop.get("checked_again_from"):
            lines.append(replies.OFFERS_SAME_SEARCH.format(other=shop["checked_again_from"]))
        if shop.get("shared_with"):
            lines.append(replies.OFFERS_NOT_TOLD_APART.format(numbers=_listed([item.number, *shop["shared_with"]])))
        return "\n".join(lines)

    def _deferred_note(self) -> str:
        """Why shopping was left out after a new list, and how to continue (the agent's reason code, else what
        the list shows)."""
        reason = (self.finish or {}).get("reason")
        numbers = [i.number for i in self.items.values() if i.facts is not None]
        alike = any(self.shares_facts_with(i) for i in self.items.values())
        if reason == "results_not_told_apart" or (reason is None and len(numbers) > 1 and alike):
            shown = (self.finish or {}).get("numbers") or numbers
            return replies.SHOP_DEFERRED_ALIKE.format(numbers=_listed(shown), kind=self.kind)
        if reason in ("not_sure_enough", None) and numbers:
            return replies.SHOP_DEFERRED_UNSURE.format(kind=self.kind)
        return ""


@dataclass
class GoalRun:
    outcome: str = "finished"  # finished | no_tools | provider_error | budget_exhausted | round_limit
    model_calls: int = 0
    steps: list[dict] = field(default_factory=list)  # tool, outcome, and the provider's outcome (our own codes)
    stop: dict = field(default_factory=dict)  # why the agent stopped: its reason code, what was left (codes only)

    def to_dict(self) -> dict:
        return {"outcome": self.outcome, "model_calls": self.model_calls, "steps": self.steps} | (
            {"stop": self.stop} if self.stop else {})


def _stop(job: GoalJob) -> dict:
    """Why the run ended, for the developer log: the agent's reason code (finish_goals) or none, the last search's
    outcome and quality, and the provider requests still left."""
    last = job.diagnostics[-1] if job.diagnostics else {}
    return {"reason": (job.finish or {}).get("reason") or "no_finish_call",
            "finished_by": (job.finish or {}).get("by", "agent") if job.finish else None,
            "shop_requests_left": MAX_SHOP_REQUESTS - job.shop_requests,
            "last_search_outcome": last.get("outcome"), "last_search_quality": last.get("quality")}


def instructions(offered: list[str]) -> str:
    """The system prompt for the tools this run is offered: how to shop only when a shop can be searched."""
    shopping = prompts.GOAL_SHOPPING if any(name in PROVIDERS for name in offered) else prompts.GOAL_NO_SHOPPING
    return prompts.GOAL_AGENT.format(shopping=shopping)


def run(model, registry: ToolRegistry, context: ToolContext, job: GoalJob) -> GoalRun:
    """The shared loop (tool_loop.py) until finish_goals or an answer without a tool call (its words are not shown:
    the customer reads our fixed English replies). A successful finish_goals ends the run at once: later calls of
    the same reply are refused before they run (`already_finished`)."""
    context.services["goals"] = job
    configured = job.offer_search.configured() if job.offer_search is not None else {}
    # A provider that is not configured here is not offered (its tool would only report provider_unavailable), and
    # the shop tools only when buying is a goal or the customer asked (measured: about 900 tokens a call otherwise).
    shopping = bool(job.wants.get("buy")) or job.event.get("goal") == "buy"
    tools = [t for t in registry.offered(context, GOAL_AGENT_TOOLS)
             if t.name not in PROVIDERS or (configured.get(PROVIDERS[t.name]) and shopping)]
    names = [t.name for t in tools]
    result = GoalRun()
    if not any(n in names for n in ("write_history_intros", "write_history", *PROVIDERS)):
        result.outcome = "no_tools"
        return result
    loop = ToolLoop("goals", model, tools, registry, context, instructions(names), job.brief(), MAX_ROUNDS,
                    tracebacks=True)
    while calls := loop.next_calls():
        for call in calls:  # nothing runs after finish_goals: no budget, request or allowance used
            done = loop.run_tool(call, refused="the goals step is finished" if job.finish is not None else None)
            result.steps.append(_step(done, job))
        _finish_by_program(job)
        if job.finish is not None:
            loop.outcome = "finished"
            break
    # An answer without a tool call ends the step too: its words are not shown.
    result.outcome = "finished" if loop.outcome == "no_decision" else loop.outcome
    result.model_calls, result.stop = loop.model_calls, _stop(job)
    return result


def _step(done: ToolResult, job: GoalJob) -> dict:
    """One tool call for the developer log: outcome, provider and reason codes, never the arguments."""
    step = {"tool": done.name, "outcome": done.status}
    seen = done.observation if isinstance(done.observation, dict) else {}
    if isinstance(seen.get("outcome"), str):
        step["result"] = seen["outcome"].split(";")[0][:40]
    if seen.get("provider"):
        step["provider"] = seen["provider"]
    if done.status == "ok" and job.diagnostics and done.name in PROVIDERS:
        step["search"] = job.diagnostics[-1]
    if done.status == "ok" and done.name == "finish_goals" and job.finish:
        step["reason"] = job.finish["reason"]
    elif done.code == "already_finished":  # blocked before it ran: visible in the developer log
        step["reason"] = done.code
    return step


def _finish_by_program(job: GoalJob) -> None:
    """After a round: end the step when nothing is left to decide (no model round just to say so)."""
    if job.finish is None and (done := job.nothing_left()):
        job.finish = {"reason": "goal_met", "numbers": done, "by": "program"}
    if job.finish is None and job.limit_reached and job.event.get("goal") == "buy":
        # Where to buy, and today's shop limit is used up.
        job.finish = {"reason": "limit_reached", "numbers": [job.event.get("number")], "by": "program"}


# --- From the chat's results to the agent's items (our own data only) ---------------------------------------------
def _listed(numbers: list[int]) -> str:
    """1 / 1 and 2 / 1, 2 and 3"""
    words = [str(n) for n in sorted(set(numbers))]
    return (", ".join(words[:-1]) + f" and {words[-1]}") if len(words) > 1 else words[0]


def facts_of(ref, kind: str, record=None) -> tuple[offers.ShopFacts | None, dict]:
    """The permitted facts of a result: our model's identification (never the catalog record's text). For the shop
    search only, two facts of the catalog record in short-term memory (`record`, never persisted or sent to the
    history writer): its own Pick / KM number (a verified, standard catalogue reference; a lookup summary has no
    verified numbers) and the entry's years (local checks only: never in a query or to a model). Our model's own
    number counts only when the record confirmed it."""
    one = ref.identification
    if one is None:
        return None, {}
    number = (one.pick if kind == "banknote" else one.km) if "catalogue number" in ref.checked else None
    type_years = ""
    if record is not None:
        type_years = getattr(record, "years", "") or ""
        if getattr(record, "record", "full") == "full":
            ids = record.catalog_ids
            number = (ids.pick if kind == "banknote" else ids.krause) or number
    shop = offers.ShopFacts(kind=kind, name=one.title, issuer=one.country or "",
                            denomination=str(one.denomination or ""), currency=one.currency or "",
                            years=one.years() or "", number=number or "", type_years=type_years,
                            design=tuple(s for s in (one.obverse, one.reverse) if s))
    history = {k: v for k, v in {"name": one.title, "issuer": one.country, "value": one.denomination,
                                 "currency": one.currency, "years": one.years(), "front": one.obverse,
                                 "back": one.reverse, "summary": one.description}.items() if v}
    return shop, history


def items_of(refs: dict, kind: str, selected_ids: set[str], status: Callable,
             record_of: Callable | None = None) -> dict[int, GoalItem]:
    found = {}
    for number, ref in refs.items():
        shop, history = facts_of(ref, kind, record_of(ref) if record_of else None)
        source = f"Numista {ref.numista_id}" if getattr(ref, "numista_id", None) and not ref.ai_only else ""
        found[number] = GoalItem(number=number, ref_id=ref.id, status=status(ref), facts=shop,
                                 history_facts=history, confirmed=ref.id in selected_ids, source=source)
    return found


PAGE_FIELDS = ("provider", "country", "outcome", "offers")


def view(state: ReadState, refs: dict) -> dict:
    """What the pages show for the current list: history texts and shop offers by list number. What the customer
    asked for is in its own chat message; the card only learns that it exists (in_chat: no second copy)."""
    history, shop = state.get("history") or {}, state.get("shop") or {}
    return {"history": {str(n): history[r.id] for n, r in refs.items() if history.get(r.id)},
            "offers": {str(n): {k: shop[r.id].get(k) for k in PAGE_FIELDS}
                       | {"in_chat": shop[r.id].get("placement") == "chat"}
                       for n, r in refs.items() if shop.get(r.id)}}


def offers_view(state: ReadState, message_offers: dict) -> dict | None:
    """The offers of a request's chat message, from the chat's kept shop search (not a second copy). A newer
    search for the same result replaced them: the message says so."""
    shop = (state.get("shop") or {}).get(message_offers.get("ref_id")) or {}
    if not shop:
        return None
    current = shop.get("run") == message_offers.get("run")
    return {"number": message_offers.get("number"), "replaced": not current} | (
        {k: shop.get(k) for k in PAGE_FIELDS} if current else {})
