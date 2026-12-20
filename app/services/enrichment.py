"""Picture enrichment after a lookup: open-licence pictures and museum records for the shown items (the
`find_pictures` tool), used by the graph's `find_pictures` node or after the list is published
(`ChatService.enrich_pictures`).

The sources, in priority order: Wikimedia Commons, then the museum sources whose credentials are set
(Smithsonian Open Access, Europeana: app/integrations/open_sources.py).
* Pictures: an item keeps the pictures of the first source whose pictures fit it and pass the check (Commons,
  Smithsonian, Europeana; Numista's in memory otherwise): a later source never replaces them.
* Museum records: Smithsonian and Europeana are always asked (when configured), also for items that already have a
  picture or every fact, so the item gets the link to its page there. Smithsonian's record keeps all its facts;
  Europeana's adds its link and only the facts still missing.
* A search by photo: Commons pictures that fit a result by their names but that the catalog's picture could not
  confirm (no picture to compare with, or not downloadable; or, for a strong match, a comparison that failed) are
  compared with the customer's photos by our vision model, one call (`Dependencies.photo_check`): those that show
  the photographed item are shown as checked.
One switch (`find_pictures`, off in local-only mode) turns them all off.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from app.agent import pictures
from app.agent.schemas import (CatalogIds, CurrencyOverview, ItemDetails, OpenSourceFact, Picture, ResultRef,
                               SearchCriteria)
from app.agent.state import MAX_RESULTS_SHOWN
from app.services import budget

OPEN_SOURCE_QUERIES = 2  # per fallback source: its best queries
PHOTO_CHECK_PER_ITEM = 3  # a result's pictures compared with the customer's photos (front and back first)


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
        if kept is not None and (kept or not ref.pictures):  # the ranking step's pictures stay if nothing fits
            ref.pictures = kept
        if verdict:
            checked[ref.numista_id] = verdict
    report = {"queries": queries, "files": len(found), "checked": checked, "rejected": rejected}
    if deps.photo_check is not None and found:
        by_photo = _check_with_photo(deps, chat_id, shown, found, checked, state["item_kind"])
        if by_photo:
            report["photo_check"] = by_photo
    if deps.open_sources:  # the developer log shows which fallback sources were on and what each one did
        report["active"] = [source.name for source in deps.open_sources]
        report["sources"] = _cascade(deps, chat_id, shown, queries, turn) if queries else {
            source.name: {"skipped": "no queries"} for source in deps.open_sources}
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


def _check_with_photo(deps, chat_id: str, shown: list[ResultRef], found: list[Picture], checked: dict[str, str],
                      kind: str) -> str:
    """The pictures the catalog's picture did not confirm, compared with the customer's photos (one vision call for
    all results): only for catalog results without a confirmed picture, whose catalog picture could not be compared
    or, for a strong match without conflicts, did not look alike (that comparison misses about a third of the same
    notes: photos at an angle, other scans). The verdict for the developer log; "" when nothing was asked."""
    asked: list[tuple[ResultRef, list[Picture]]] = []
    for ref in shown:
        if ref.ai_only or any(p.check == "verified" for p in ref.pictures):
            continue
        item = deps.memory.get(chat_id, ref.catalog_key)
        if item is None:
            continue
        verdict = checked.get(ref.numista_id, "")
        compared = bool(verdict) and not verdict.startswith("not checked")
        if compared and not (ref.confidence == "strong" and not ref.conflicts):
            continue
        fitting = pictures.fitting(item, found)
        first = pictures.front_and_back(fitting)
        candidates = (first + [p for p in fitting if p not in first])[:PHOTO_CHECK_PER_ITEM]
        if candidates:
            asked.append((ref, candidates))
    if not asked:
        return ""
    kept, verdict = deps.photo_check(chat_id, [p for _, group in asked for p in group], kind)
    confirmed = {p.image for p in kept}
    for ref, group in asked:
        mine = [p for p in group if p.image in confirmed]
        if mine:
            ref.pictures = [p.model_copy(update={"check": "verified"}) for p in pictures.front_and_back(mine)]
    return verdict


def _cascade(deps, chat_id: str, shown: list[ResultRef], queries: list[str], turn) -> dict:
    """The museum sources in their order, for every shown item (its record links; pictures where none yet). At most
    OPEN_SOURCE_QUERIES searches each, within the turn's
    `open_source_queries`. Per source, for the developer log: its searches, raw hits, usable records, the items
    matched (pictures given, records linked, pictures rejected) and the errors' kinds (never a key or a URL)."""
    report: dict[str, dict] = {}
    for source in deps.open_sources:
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
            continue
        finds, status = _search(source, asked)
        by_image = {f.picture.image: f for f in finds}
        found = [f.picture for f in finds]
        given, linked, rejected, matched = 0, 0, 0, 0
        for ref in shown:
            kept, _, gone = _match(deps, chat_id, ref, found)
            rejected += gone
            if not kept:
                continue
            matched += 1
            if not ref.pictures:  # an earlier source's pictures are never replaced
                ref.pictures = kept
                given += 1
            facts = next((by_image[p.image].facts for p in kept if p.image in by_image and by_image[p.image].facts),
                         None)
            if facts is not None and _add_facts(ref, facts):
                linked += 1
        report[source.name] = {"queries": len(asked), **status, "records": len(finds), "matched": matched,
                               "pictures_for": given, "linked": linked, "rejected": rejected}
    return report


def _search(source, queries: list[str]) -> tuple[list, dict]:
    """The queries in parallel; each record once (by its picture link), in the order found. And what the source
    said: raw hits over all queries, the errors' kinds, how many answers came from its cache."""
    with ThreadPoolExecutor(max_workers=min(len(queries), pictures.PARALLEL)) as pool:
        results = list(pool.map(source.search, queries))
    seen, merged = set(), []
    for found in results:
        for find in found:
            if find.picture.image not in seen:
                seen.add(find.picture.image)
                merged.append(find)
    states = [source.status(q) for q in queries] if hasattr(source, "status") else []
    status: dict = {"hits": sum(s.get("hits", 0) for s in states)} if states else {}
    errors = [s["error"] for s in states if s.get("error")]
    if errors:
        status["errors"] = errors
    if any(s.get("cached") for s in states):
        status["cached"] = sum(1 for s in states if s.get("cached"))
    return merged, status


def _add_facts(ref: ResultRef, facts: OpenSourceFact) -> bool:
    """One record per museum (its link, the item's page there). The first record keeps all its facts; a later one
    (Europeana after Smithsonian) keeps its link and only the facts none of the earlier records has, never
    overwriting them. False: that museum's record is already there."""
    if any(f.source == facts.source for f in ref.open_sources):
        return False
    known = {name for f in ref.open_sources for name in OpenSourceFact.FIELDS if getattr(f, name)}
    ref.open_sources.append(facts.model_copy(update={name: "" for name in known}))
    return True


def _claim(ref: ResultRef) -> ItemDetails:
    """Our model's claim about an AI suggestion, in the shape the file-name matcher reads (our own data only)."""
    known = ref.identification
    return ItemDetails(id=ref.id, kind=ref.kind, title=known.title, country=known.country, years=known.years() or "",
                       catalog_ids=CatalogIds(pick=known.pick, krause=known.km), denomination=known.denomination or "",
                       currency=known.currency or "", short_description="", obverse="", reverse="")
