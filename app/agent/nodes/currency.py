"""A currency in general: its banknotes or coins in one overview (app/agent/overview.py), from one catalog request."""

from __future__ import annotations

from datetime import date

from langchain_core.messages import HumanMessage
from langgraph.runtime import Runtime

from app.agent import countries, overview, render, replies
from app.agent.catalog import CatalogError, record_url
from app.agent.dependencies import Dependencies, tools_on
from app.agent.periods import search_years
from app.agent.render import say
from app.agent.schemas import CurrencyOverview, ResultRef
from app.agent.state import ChatContext, SearchState
from app.agent.state_view import PUBLISHED, criteria_of, drafted, kind_of
from app.domain.denomination import stated_value
from app.services import evaluation, search_flow
from app.services.dialogue import objective_of
from app.services.search_flow import unavailable_reply

UNCERTAIN_YEAR_SPAN = 5  # "approximately 2015": an overview searches this many years either side
BROAD_EXAMPLES = 5  # a broad answer (overview) shows this many ranked examples, the rest on request


def _plan_of(state: SearchState) -> dict:
    """The overview prepared by `name_currency`: its currency, countries and years."""
    plan = state["overview_plan"]
    if plan is None:
        raise ValueError("no overview was prepared")
    return plan


def _country_codes(deps: Dependencies, text: str, year_from: int | None, year_to: int | None) -> list[str]:
    return deps.tools["find_country"].invoke({"text": text, "year_from": year_from, "year_to": year_to})["countries"]


def _question(state: SearchState) -> str:
    """What the customer asks: their last message, with the one before when we only asked for its place."""
    messages = state["messages"]
    asked = [n for n, m in enumerate(messages) if isinstance(m, HumanMessage)][-2:]
    if len(asked) == 2 and any(m.content == replies.OVERVIEW_NEED_PLACE for m in messages[asked[0]:asked[1]]):
        return "\n".join(str(messages[n].content) for n in asked)
    return str(messages[asked[-1]].content) if asked else ""


def name_currency(deps: Dependencies, state: SearchState) -> dict:
    """A currency in general: all its banknotes / coins in one list (app/agent/overview.py). Here our LLM names
    the currency, its country, years and notes; then ONE Numista request (`browse_currency`), the names and the
    pictures (`name_items`, `find_pictures`) and the list (`present_overview`)."""
    criteria = criteria_of(state)
    info = deps.brain.overview(kind_of(state), criteria, _question(state))
    this_year = date.today().year
    year_from: int | None
    year_to: int | None
    if criteria.year_from and criteria.year_from == criteria.year_to \
            and "period" in objective_of(state).soft_fields():
        # "Approximately 2015": one uncertain year is never the only year searched.
        year_from = criteria.year_from - UNCERTAIN_YEAR_SPAN
        year_to = min(criteria.year_to + UNCERTAIN_YEAR_SPAN, this_year)
    elif criteria.year_from or criteria.year_to or criteria.era in ("current", "old"):
        year_from, year_to = search_years(criteria.year_from, criteria.year_to, criteria.era, this_year)
    elif info is not None and (years := [y for c in info.currencies() for y in (c.year_from, c.year_to) if y]):
        still_used = any(c.year_to is None for c in info.currencies() if c.year_from)
        year_from, year_to = min(years), this_year if still_used else max(years)
    else:
        year_from, year_to = None, None
    # The customer's own place wins over our model's reading of it (a historical issuer is never replaced by a
    # modern successor the model named); the model's country only when the customer named none.
    customer_place = criteria.place_text or criteria.place_words or ""
    country = (info.country if info else "") or customer_place
    codes = criteria.countries or (_country_codes(deps, customer_place, year_from, year_to) if customer_place else []) \
        or (_country_codes(deps, info.country, year_from, year_to) if info and info.country else [])
    if not (codes or country):
        return {**say(replies.OVERVIEW_NEED_PLACE), "overview_plan": None}
    return {"overview_plan": {"info": info.model_dump() if info else None, "country": country, "codes": codes,
                              "years": [year_from, year_to]}}


def browse_currency(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """The one Numista request of an overview; program logic keeps the currency's items, sorted by face value.
    The data goes to the short-term memory; the state gets the item ids (as the new result list) only."""
    plan, kind, criteria = _plan_of(state), kind_of(state), criteria_of(state)
    info = CurrencyOverview(**plan["info"]) if plan["info"] else None
    year_from, year_to = plan["years"]
    trace: list[dict] = []
    last_search = {"mode": "currency_overview", "overview": plan["info"], "countries": plan["codes"],
                   "years": plan["years"], "queries": trace}
    if "browse_currency" not in tools_on(deps, runtime):  # switched off (or local-only mode): no catalog request
        return {"search_failed": True,
                "search_error": search_flow.local_only_reply(deps, criteria, objective_of(state),
                                                             tools_on(deps, runtime)),
                "last_search": last_search | {"skipped": "catalog switched off", "requests": 0}}
    # The same overview request made earlier in this chat is not paid again: its page comes from short-term
    # memory, an empty one too (search_flow.cached_page).
    # Our codes name the place; the customer's wording ("Ukraine", "Ukrainian") matters only without them.
    place = "" if plan["codes"] else (plan["country"] or "").casefold().strip()
    key = ("overview", kind, *sorted(plan["codes"]), place, str(year_from), str(year_to))
    items = search_flow.cached_page(deps, state, runtime.context.chat_id, key)
    cache: dict = {}
    if items is not None:
        last_search["reused"] = True
    else:
        try:
            items = deps.catalog.browse(kind, plan["codes"], plan["country"], year_from, year_to, trace)
        except CatalogError as error:
            return {"search_failed": True, "search_error": unavailable_reply(error),
                    "last_search": last_search | {"error": getattr(error, "reason", "unavailable")}}
        deps.memory.put(runtime.context.chat_id, items)
        cache = search_flow.page_update(deps, state, runtime.context.chat_id, key, items, "currency overview")
    names = [*(name for c in (info.currencies() if info else []) for name in c.names()),
             *([criteria.currency] if criteria.currency else [])]
    rejected = search_flow.still_rejected(state, criteria, {i.id: i for i in items}.get)
    kept = overview.by_face_value([i for i in overview.of_currency(items, names) if i.id not in rejected])
    if items and not kept and not criteria.currency and not overview.of_currency(items, names):
        # Our model's currency words name none of the country's items (a spelling it did not know): the page of
        # the customer's own country and years is kept rather than thrown away. A currency the customer named
        # still filters.
        kept = overview.by_face_value([i for i in items if i.id not in rejected])
        last_search["currency_filter"] = "no currency word matched: the country's page kept"
    if countries.ZERO_EURO in plan["codes"] and len(plan["codes"]) > 1:
        # Zero euro notes of one country: the catalog's issuer is the souvenir notes; the country is in each
        # note's title or design.
        kept = overview.naming_places(kept, [c for c in plan["codes"] if c != countries.ZERO_EURO])
        last_search["place_filter"] = [c for c in plan["codes"] if c != countries.ZERO_EURO]
    if criteria.denomination and stated_value(criteria.denomination) is not None \
            and "denomination" not in objective_of(state).soft_fields():
        # A face value the customer named narrows the overview to it (an empty result says so honestly).
        kept = overview.of_value(kept, criteria.denomination)
        last_search["value_filter"] = criteria.denomination
    coverage = next((q.get("coverage") for q in trace if "hits" in q), "unknown")
    last_search |= {"requests": len([q for q in trace if "hits" in q]), "found": len(items), "kept": len(kept),
                    "page_coverage": coverage}
    if not kept:
        return {"search_failed": False, "last_search": last_search, "catalog_hits": [], **cache}
    deps.memory.put(runtime.context.chat_id, kept)
    # A few examples, the ones showing what the customer prefers ("something related to Berlin") first; the rest
    # spread over the face values; all of them on request.
    preferred = evaluation.theme_alternatives(objective_of(state).preferred_themes())
    liked, others = overview.preferred_first(kept, preferred)
    room = BROAD_EXAMPLES - len(liked)
    if info is not None and info.is_history:  # a few of each currency, in the order they were used
        groups = overview.by_currency(others, info.currencies())
        examples = overview.representatives_of_each(groups, room)
        on_page = overview.by_currency(kept, info.currencies())
        last_search["currencies_missing"] = [c.currency for c, found in zip(info.currencies(), on_page, strict=True)
                                             if not found]
    else:
        examples = overview.representatives(others, room)
    shown_items = (liked + examples)[:BROAD_EXAMPLES]
    refs = []
    revision = state.get("result_revision", 0) + 1
    for number, item in enumerate(shown_items, 1):
        numista_id = item.catalog_ids.numista or item.id
        refs.append(ResultRef(id=item.id, number=number, kind=item.kind, numista_id=numista_id,
                              url=record_url(item), found_by="currency overview",
                              revision=revision))
    return {"search_failed": False, "last_search": last_search, "catalog_hits": [{"id": i.id} for i in kept],
            "draft": {"results": [r.model_dump() for r in refs], "overview": True}, "results_saved": False,
            "result_revision": revision, **cache,
            "considered": [{"id": i.id, "found_by": "currency overview"} for i in kept if i not in shown_items]}


def present_overview(deps: Dependencies, state: SearchState, runtime: Runtime[ChatContext]) -> dict:
    """The overview's answer: a few representative examples of the page (lowest to highest value), saved in
    Found, with the scope in counts we really have: one catalog page is never called the whole collection."""
    plan, kind, chat_id = _plan_of(state), kind_of(state), runtime.context.chat_id
    refs = [ResultRef(**r) for r in drafted(state)["results"]]
    deps.store.add(chat_id, runtime.context.user_id, kind, refs)
    info = CurrencyOverview(**plan["info"]) if plan["info"] else None
    year_from, year_to = plan["years"]
    history = info is not None and info.is_history
    if info is not None and history:
        intro = history_text(info) + "\n\n" + replies.HISTORY_INTRO.format(kinds=f"{kind}s", shown=len(refs))
    else:
        intro = replies.OVERVIEW_INTRO.format(
            kinds=f"{kind.capitalize()}s",
            currency=(info.currency if info else criteria_of(state).currency) or "currency",
            country=plan["country"] or ", ".join(plan["codes"]), years=overview.years_text(year_from, year_to),
            shown=len(refs))
    coverage = state.get("last_search", {}).get("page_coverage", "unknown")
    full_page = state.get("last_search", {}).get("found", 0) >= overview.PAGE_SIZE
    count = state.get("last_search", {}).get("kept", len(refs))
    template = replies.OVERVIEW_FOOTER_PAGE if coverage == "partial" or (coverage == "unknown" and full_page) \
        else replies.OVERVIEW_FOOTER
    footer = template.format(shown=len(refs), count=count, kinds_lower=f"{kind}s", kind=kind)
    if history:
        missing = state.get("last_search", {}).get("currencies_missing") or []
        footer = replies.these_currencies(footer) + (
            "\n\n" + replies.HISTORY_MISSING.format(kinds=f"{kind}s", currencies=" or the ".join(missing))
            if missing else "")
    message = render.results_message(refs, kind, intro, footer, mine_buttons=False,
                                     revision=state.get("result_revision", 0))
    return PUBLISHED | {"messages": [message], "results": [r.model_dump() for r in refs], "overview": True,
                        "published_revision": state.get("result_revision", 0), "selected_item_ids": [],
                        "identifications": [], "catalog_hits": []}


def history_text(info: CurrencyOverview) -> str:
    """The currencies in the order they were used: our model's knowledge, and said so."""
    listed = [f"- **{c.currency}** ({c.country}, {overview.years_text(c.year_from, c.year_to)})" for c in info.currencies()]
    return "\n".join([replies.HISTORY_LIST, *listed])


def report_no_overview(state: SearchState) -> dict:
    nothing = replies.OVERVIEW_NOTHING.format(kinds_lower=f"{state['item_kind']}s")
    plan = state.get("overview_plan") or {}
    info = CurrencyOverview(**plan["info"]) if plan.get("info") else None
    if info is not None and info.is_history:  # the question itself is still answered
        return say(history_text(info) + "\n\n" + replies.HISTORY_NOTHING.format(kinds=f"{state['item_kind']}s"))
    return say(nothing)
