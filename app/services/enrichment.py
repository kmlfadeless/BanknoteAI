"""Picture enrichment after a lookup: Wikimedia Commons pictures for the shown items (the `find_pictures` tool),
used by the graph's `find_pictures` node or after the list is published (`ChatService.enrich_pictures`)."""

from __future__ import annotations

from app.agent import pictures
from app.agent.schemas import CatalogIds, CurrencyOverview, ItemDetails, Picture, ResultRef, SearchCriteria
from app.agent.state import MAX_RESULTS_SHOWN
from app.services import budget


def attach_pictures(deps, state: dict, chat_id: str, enabled: frozenset[str]) -> dict:
    """Wikimedia Commons pictures for the shown items (the `find_pictures` tool), searched with our own data only
    (the items' names from our LLM, the currency's names), matched to the items locally by their file names and then
    compared with Numista's pictures (in memory only): a picture that looks different is never used (rejected), one
    that could not be compared is "unverified" and never replaces a catalog picture on the page.
    Used by the graph node, or after the list is published (`ChatService.enrich_pictures`)."""
    refs = [ResultRef(**r) for r in state.get("results", [])]
    if "find_pictures" not in enabled:  # switched off (or local-only mode): no Commons request
        return {"picture_search": {"skipped": "switched off"}}
    shown = refs if state.get("overview") else refs[:MAX_RESULTS_SHOWN]
    plan = state.get("overview_plan") if state.get("overview") else None
    info = CurrencyOverview(**plan["info"]) if plan and plan.get("info") else None
    named = list({r.identification.title: r.identification for r in shown if r.identification}.values())
    queries = pictures.queries(state["item_kind"], named, SearchCriteria(**state.get("criteria", {})), info)
    turn = budget.current()
    if turn is not None and queries:
        allowed = max(0, min(len(queries), turn.remaining("picture_queries")))
        queries = queries[:allowed]
        if allowed:
            turn.charge("picture_queries", allowed)
    found = [Picture(**p) for p in deps.tools["find_pictures"].invoke({"queries": queries})] if queries else []
    checked: dict[str, str] = {}
    rejected = 0
    for ref in shown:
        if ref.ai_only and ref.identification is not None:
            # An AI suggestion: files that name its value, years and currency or country (our model's claim). There
            # is no catalog picture to compare them with: they stay "unverified", and they verify nothing.
            claim = _claim(ref)
            ref.pictures = [p.model_copy(update={"check": "unverified"})
                            for p in pictures.front_and_back(pictures.fitting(claim, found))]
            continue
        item = deps.memory.get(chat_id, ref.catalog_key)
        if item is None:
            continue
        fitting = pictures.fitting(item, found)
        kept, verdict = deps.pictures_check(fitting, item.image_urls) if fitting else ([], "")
        rejected += len(fitting) - len(kept)
        state_of = "verified" if verdict and not verdict.startswith("not checked") else "unverified"
        ref.pictures = [p.model_copy(update={"check": state_of}) for p in pictures.front_and_back(kept)]
        if verdict:
            checked[ref.numista_id] = verdict
    return {"results": [r.model_dump() for r in refs],
            "picture_search": {"queries": queries, "files": len(found), "checked": checked, "rejected": rejected}}


def _claim(ref: ResultRef) -> ItemDetails:
    """Our model's claim about an AI suggestion, in the shape the file-name matcher reads (our own data only)."""
    known = ref.identification
    return ItemDetails(id=ref.id, kind=ref.kind, title=known.title, country=known.country, years=known.years() or "",
                       catalog_ids=CatalogIds(pick=known.pick, krause=known.km), denomination=known.denomination or "",
                       currency=known.currency or "", short_description="", obverse="", reverse="")
