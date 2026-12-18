"""Picture enrichment after a lookup: open-licence pictures and museum records for the shown items (the
`find_pictures` tool), used by the graph's `find_pictures` node or after the list is published
(`ChatService.enrich_pictures`).

The sources, in priority order: Wikimedia Commons, then the fallback sources whose credentials are set
(Smithsonian Open Access, Europeana, Openverse: app/integrations/open_sources.py). An item's picture search stops at
the first source whose pictures fit it and pass the check; museum facts are collected from Smithsonian first, and
Europeana only fills the fields still missing. One switch (`find_pictures`, off in local-only mode) turns them all
off.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from app.agent import pictures
from app.agent.schemas import (CatalogIds, CurrencyOverview, ItemDetails, OpenSourceFact, Picture, ResultRef,
                               SearchCriteria)
from app.agent.state import MAX_RESULTS_SHOWN
from app.services import budget

OPEN_SOURCE_QUERIES = 2  # per fallback source: its best queries


def attach_pictures(deps, state: dict, chat_id: str, enabled: frozenset[str]) -> dict:
    """Open-licence pictures for the shown items, searched with our own data only (the items' names from our LLM,
    the currency's names), matched to the items locally by their file names (record titles) and then compared with
    Numista's pictures (in memory only): a picture that looks different is never used (rejected), one that could
    not be compared is "unverified" and never replaces a catalog picture on the page. Museum facts are kept only
    from records whose picture fitted the item and was not rejected.
    Used by the graph node, or after the list is published (`ChatService.enrich_pictures`)."""
    refs = [ResultRef(**r) for r in state.get("results", [])]
    if "find_pictures" not in enabled:  # switched off (or local-only mode): no external request at all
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
        kept, verdict, gone = _match(deps, chat_id, ref, found)
        rejected += gone
        if kept is not None:
            ref.pictures = kept
        if verdict:
            checked[ref.numista_id] = verdict
    report = {"queries": queries, "files": len(found), "checked": checked, "rejected": rejected}
    if deps.open_sources and queries:
        report["sources"] = _cascade(deps, chat_id, shown, queries, turn)
    return {"results": [r.model_dump() for r in refs], "picture_search": report}


def _match(deps, chat_id: str, ref: ResultRef, found: list[Picture]) -> tuple[list[Picture] | None, str, int]:
    """(the pictures that show this item, the check's verdict, how many fitting ones were rejected); None: the item
    is no longer in the short-term memory (nothing to match with)."""
    if ref.ai_only and ref.identification is not None:
        # An AI suggestion: files that name its value, years and currency or country (our model's claim). There
        # is no catalog picture to compare them with: they stay "unverified", and they verify nothing.
        return [p.model_copy(update={"check": "unverified"})
                for p in pictures.front_and_back(pictures.fitting(_claim(ref), found))], "", 0
    item = deps.memory.get(chat_id, ref.catalog_key)
    if item is None:
        return None, "", 0
    fitting = pictures.fitting(item, found)
    kept, verdict = deps.pictures_check(fitting, item.image_urls) if fitting else ([], "")
    state_of = "verified" if verdict and not verdict.startswith("not checked") else "unverified"
    return ([p.model_copy(update={"check": state_of}) for p in pictures.front_and_back(kept)], verdict,
            len(fitting) - len(kept))


def _cascade(deps, chat_id: str, shown: list[ResultRef], queries: list[str], turn) -> dict:
    """The fallback sources in their order, each only while a shown item still needs pictures (or, for a museum
    source, facts): at most OPEN_SOURCE_QUERIES searches each, within the turn's `open_source_queries`."""
    report: dict[str, dict] = {}
    for source in deps.open_sources:
        wants_pictures = [r for r in shown if not r.pictures]
        wants_facts = [r for r in shown if source.has_facts and _facts_missing(r)]
        if not (wants_pictures or wants_facts):
            break
        asked = queries[:OPEN_SOURCE_QUERIES]
        if turn is not None:
            asked = asked[:max(0, turn.remaining("open_source_queries"))]
            try:
                if asked:
                    turn.charge("open_source_queries", len(asked))
            except budget.BudgetExhausted:
                asked = []
        if not asked:
            report[source.name] = {"skipped": "budget"}
            break
        finds = _search(source, asked)
        by_image = {f.picture.image: f for f in finds}
        found = [f.picture for f in finds]
        given, rejected = 0, 0
        for ref in {id(r): r for r in wants_pictures + wants_facts}.values():
            kept, _, gone = _match(deps, chat_id, ref, found)
            rejected += gone
            if not kept:
                continue
            if not ref.pictures:  # the first source whose pictures fit stops this item's picture search
                ref.pictures = kept
                given += 1
            for picture in kept:
                facts = by_image[picture.image].facts if picture.image in by_image else None
                if facts is not None:
                    _add_facts(ref, facts)
        report[source.name] = {"queries": len(asked), "records": len(finds), "pictures_for": given,
                               "rejected": rejected}
    return report


def _search(source, queries: list[str]) -> list:
    """The queries in parallel; each record once (by its picture link), in the order found."""
    with ThreadPoolExecutor(max_workers=min(len(queries), pictures.PARALLEL)) as pool:
        results = list(pool.map(source.search, queries))
    seen, merged = set(), []
    for found in results:
        for find in found:
            if find.picture.image not in seen:
                seen.add(find.picture.image)
                merged.append(find)
    return merged


def _facts_missing(ref: ResultRef) -> bool:
    """Is any museum fact still unknown for this item (no record yet, or the records so far lack one)?"""
    if not ref.open_sources:
        return True
    return bool(set.intersection(*(f.missing() for f in ref.open_sources)))


def _add_facts(ref: ResultRef, facts: OpenSourceFact) -> None:
    """The first record keeps all its facts; a later one (Europeana after Smithsonian) adds only the fields none
    of the earlier records has, never overwriting them. A record adding nothing is not kept."""
    if any(f.url == facts.url for f in ref.open_sources):
        return
    if not ref.open_sources:
        ref.open_sources.append(facts)
        return
    known = {name for f in ref.open_sources for name in OpenSourceFact.FIELDS if getattr(f, name)}
    added = {name: getattr(facts, name) for name in OpenSourceFact.FIELDS
             if name not in known and getattr(facts, name)}
    if added:
        ref.open_sources.append(facts.model_copy(update={name: "" for name in OpenSourceFact.FIELDS
                                                         if name not in added}))


def _claim(ref: ResultRef) -> ItemDetails:
    """Our model's claim about an AI suggestion, in the shape the file-name matcher reads (our own data only)."""
    known = ref.identification
    return ItemDetails(id=ref.id, kind=ref.kind, title=known.title, country=known.country, years=known.years() or "",
                       catalog_ids=CatalogIds(pick=known.pick, krause=known.km), denomination=known.denomination or "",
                       currency=known.currency or "", short_description="", obverse="", reverse="")
