"""Replies that show catalog items: what is saved, and what the customer sees.

A result list or an item card is saved as an AIMessage whose text holds only our own data (list numbers, our LLM
identification, the N# and its link): that is what the database saves. The references are in
`additional_kwargs["catalog_view"]`. When the reply goes to the browser, `for_customer` adds the Numista data from
the chat's short-term memory, with the attribution Numista's terms require ("Source: Numista · N#...").
An external model never gets the N# or the record link (D27): `for_model` gives it list numbers and our own names.
"""

from __future__ import annotations

import uuid
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

from app.agent import replies
from app.agent.memory import ShortTermMemory
from app.agent.schemas import ItemDetails, ItemKind, ResultRef

VIEW_KEY = "catalog_view"
HISTORY_KEY = "history"  # a history message: {"number", "name", "text"} (our model's text, no catalog data)
# Offers the customer asked for: {"number", "ref_id", "run"}. The offers themselves are the chat's kept shop search
# (state "shop"), shown with the message (app/agent/goal_agent.offers_view): no second copy is stored.
OFFERS_KEY = "offers"
MODEL_TEXT_KEY = "model_text"  # a reply that names a catalog record: the same reply without its N# (for the model)


def say(text: str, model_text: str | None = None) -> dict:
    """One reply. model_text: the same reply without a catalog record's N# (what an external model may see)."""
    extra = {MODEL_TEXT_KEY: model_text} if model_text is not None else {}
    return {"messages": [AIMessage(text, id=str(uuid.uuid4()), additional_kwargs=extra)]}


AI_SOURCE = "Source: our AI's suggestion, not verified in the catalog"


def source(ref: ResultRef) -> str:
    """Attribution line: required for every Numista result. An AI suggestion without a catalog match has no N# and
    no link: it says where it comes from instead (never an invented catalog reference)."""
    if not ref.numista_id:
        return AI_SOURCE
    label = f"Numista · {ref.numista_id}"
    return f"Source: [{label}]({ref.url})" if ref.url else f"Source: {label}"


def own_label(ref: ResultRef) -> str:
    """Our name for a listed record. Several records sharing ONE hypothesis do not all get its precise title: each
    is a possible catalog entry for it (a neutral label with its own N#)."""
    known = ref.identification
    if known is None:
        return "Catalog item"
    if ref.shared_hypothesis > 1:
        return f"Possible catalog entry for **{known.title}**"
    return f"**{known.title}**" + (f", {known.years()}" if known.years() else "")


def status_label(ref: ResultRef) -> str:
    """What was checked, in a few words (our own coarse statuses; no catalog text)."""
    parts = []
    if ref.source == "ai":
        parts.append({"": "AI suggestion · not verified in the catalog",
                      "not_found": "AI suggestion · not found in the catalog (one lookup)",
                      "matched": "AI suggestion · matched in the catalog by your check"}[ref.catalog_check])
        if ref.ai_only:
            if ref.pictures:
                parts.append("picture found by its file name, not compared with a catalog picture")
            return " · ".join(parts + _claims(ref))
    if ref.verification == "verified":
        parts.append("fits what you described")
    elif ref.verification == "partially_verified":
        parts.append("partly matches")
    elif ref.verification == "contradicted":
        parts.append("something you described does not fit")
    elif ref.verification == "unverified":
        parts.append("not verified")
    theme = {"verified": "theme named or described in the catalog",
             "reference": "theme from our sourced notes, not checked in the catalog",
             "hypothesis": "theme not verified (our AI's assumption)",
             "unverified": "theme not verified", "not_found": "theme not mentioned in the catalog description"}
    if ref.theme_status in theme:
        parts.append(theme[ref.theme_status])
    return " · ".join(parts + _claims(ref) + _ranked(ref))


def _ranked(ref: ResultRef) -> list[str]:
    """The ranking step's reasons (codes the server checked against the tools' results)."""
    from app.agent.ranking_agent import REASONS

    said = [REASONS[code] for code in ref.ai_reasons if code in REASONS]
    return [f"AI ranking: {', '.join(said)}"] if said else []


def _claims(ref: ResultRef) -> list[str]:
    """Which attributes the catalog record confirms or contradicts (a match never confirms everything)."""
    return ([f"catalog confirms: {', '.join(ref.checked)}"] if ref.checked else []) + \
        ([f"does not fit: {', '.join(ref.conflicts)}"] if ref.conflicts else [])


def own_line(ref: ResultRef, numbered: bool = True) -> str:
    """One item in our own words only."""
    return f"{f'{ref.number}. ' if numbered else ''}{own_label(ref)} · {source(ref)}"


def own_name(ref: ResultRef, catalog_id: bool = True) -> str:
    """"number 3, **100 Karbovantsiv 1992**": our LLM's name, or the N# if we have none (catalog_id False: for the
    model, which never gets the N#)."""
    known = ref.identification
    if known:
        name = f"number {ref.number}, **{known.title}**"
    else:
        name = f"number {ref.number} (Numista · {ref.numista_id})" if catalog_id else f"number {ref.number}"
    return name + (" (AI suggestion, not verified)" if ref.ai_only else "")


def results_message(refs: list[ResultRef], kind: ItemKind, intro: str | None = None,
                    footer: str | None = None, mine_buttons: bool = True, revision: int = 0,
                    more_search: bool = False, mine_label: str | None = None,
                    model_intro: str | None = None) -> AIMessage:
    """The list: every item with its details folded. mine_buttons: "Confirm match" under each item (not for a
    currency overview: the customer asked about the whole collection)."""
    if intro is None:
        intro = (replies.RESULTS_INTRO_ONE if len(refs) == 1 else replies.RESULTS_INTRO).format(count=len(refs),
                                                                                                  kind=kind)
    # One result of an identification: saved as the answer without a confirmation; only "Not this one" under it.
    not_mine = mine_buttons and mine_label is None and len(refs) == 1
    footer = footer or (replies.RESULTS_FOOTER_ONE if not_mine else replies.RESULTS_FOOTER)
    text = "\n".join([intro, *(own_line(r) for r in refs), "", footer])
    return _message(text, "results", refs, intro, footer, mine_buttons=mine_buttons and not not_mine,
                    not_mine_button=not_mine, revision=revision,
                    more_search=more_search, mine_label=mine_label or replies.MINE_LABEL,
                    **({"model_intro": model_intro} if model_intro else {}))


def _mine_label(label: str | None) -> str:
    """Lists saved before 21 Dec 2026 say "This is mine": shown with today's label."""
    return replies.MINE_LABEL if not label or label == "This is mine" else label


def _message(text: str, view: str, refs: list[ResultRef], intro: str, footer: str, **extra) -> AIMessage:
    payload = {"type": view, "intro": intro, "footer": footer, "refs": [r.model_dump() for r in refs], **extra}
    return AIMessage(text, id=str(uuid.uuid4()), additional_kwargs={VIEW_KEY: payload})


def for_model(message: BaseMessage) -> BaseMessage:
    """One of our replies as an external model may see it in the conversation: a list or a card as list numbers and
    our own names, a reply naming a catalog record as its model text; no N#, no record link, no view data (D27).
    The customer's own messages are passed as they are."""
    if not isinstance(message, AIMessage):
        return message
    view = message.additional_kwargs.get(VIEW_KEY)
    if view:
        numbered = view["type"] == "results" or len(view["refs"]) > 1
        lines = [f"{f'{r.number}. ' if numbered else ''}{own_label(r)}" for r in map(ResultRef.model_validate,
                                                                                        view["refs"])]
        text = "\n".join([view.get("model_intro") or view["intro"], *lines, "", view["footer"]])
    else:
        text = message.additional_kwargs.get(MODEL_TEXT_KEY, str(message.content))
    return AIMessage(text, id=message.id)


def for_customer(message: BaseMessage, memory: ShortTermMemory, chat_id: str) -> str:
    """The text shown in the chat: with the Numista data while the chat's short-term memory still has it."""
    view = message.additional_kwargs.get(VIEW_KEY)
    if not view:
        return str(message.content)
    refs = [ResultRef(**r) for r in view["refs"]]
    items = {ref.id: catalog_item(memory, chat_id, ref) for ref in refs}
    if view["type"] == "results":
        lines = [view["intro"], *(_result_line(r, items[r.id]) for r in refs), "", view["footer"]]
        text = "\n".join(lines)
    else:
        numbered = len(refs) > 1
        text = "\n\n".join([*(_card(r, items[r.id], numbered) for r in refs), view["footer"]])
    if any(items[r.id] is None for r in refs if r.catalog_key):
        text += f"\n\n{replies.EXPIRED}"
    return text


def catalog_item(memory: ShortTermMemory, chat_id: str, ref: ResultRef) -> ItemDetails | None:
    """The catalog record behind a result while short-term memory has it (None for an AI suggestion)."""
    return memory.get(chat_id, ref.catalog_key) if ref.catalog_key else None


def _result_line(ref: ResultRef, item: ItemDetails | None) -> str:
    if item is None:
        return own_line(ref)
    ids = ", ".join(v for v in (item.catalog_ids.pick, item.catalog_ids.krause) if v)
    line = f"{ref.number}. **{item.title}**, {item.years}" + (f" ({ids})" if ids else "")
    if item.match.side_mismatch:
        line += " — note: a feature you described is on the other side"
    return f"{line}\n   {source(ref)}"


def _card(ref: ResultRef, item: ItemDetails | None, numbered: bool) -> str:
    if item is None:  # the catalog data has expired: our LLM's description, if there is one
        known = ref.identification
        about = f"\n{known.description}" if known and known.description else ""
        return own_line(ref, numbered) + about
    ids = item.catalog_ids
    catalog = ", ".join(v for v in (ids.numista, ids.pick, ids.krause, *ids.others) if v)
    lines = [
        f"{f'{ref.number}. ' if numbered else ''}**{item.title}**",
        f"- Country: {item.country}",
        f"- Year(s): {item.years}",
        f"- Catalog numbers: {catalog or 'unknown'}",
        f"- Obverse (front): {item.obverse}",
        f"- Reverse (back): {item.reverse}",
    ]
    if item.mintage:  # asked on the card ("Printing figures") only
        lines.insert(3, f"- {'Printed' if item.kind == 'banknote' else 'Minted'}: {item.mintage}")
    if item.match.side_mismatch:
        lines.append("\nNote: a feature you described is on the other side.")
    lines.append(source(ref))
    return "\n".join(lines)


def result_items(message: BaseMessage, memory: ShortTermMemory, chat_id: str) -> dict | None:
    """A result list for the browser: intro, footer and one entry per item (pictures, title, country, years,
    catalog numbers; its "More details" are asked when opened, `details`), with the Numista data while the
    short-term memory has it, otherwise our own data. Built when shown only: never saved."""
    view = message.additional_kwargs.get(VIEW_KEY)
    if not view or view["type"] != "results":
        return None
    items = []
    for ref in (ResultRef(**r) for r in view["refs"]):
        item = catalog_item(memory, chat_id, ref)
        entry: dict[str, Any] = {"number": ref.number, "numista_id": ref.numista_id, "url": ref.url, "images": [], "ids": "",
                 "note": "A feature you described is on the other side."
                 if item is not None and item.match.side_mismatch else "", "status": status_label(ref),
                 "source": source(ref), "ai": ref.source == "ai",
                 "checkable": ref.ai_only and ref.catalog_check == "",  # "Check in catalog"
                 # our own identification: History and Where to buy can work with it (no catalog data)
                 "buyable": ref.identification is not None, "history_available": ref.identification is not None}
        if item is not None:
            entry |= {"title": item.title, "country": item.country, "years": item.years,
                      "images": item.image_urls[:2],  # Numista's, while the memory has them (replaced below)
                      "ids": ", ".join(v for v in (item.catalog_ids.pick, item.catalog_ids.krause) if v)}
        else:
            entry |= _own(ref)
        catalog_pictures = list(entry.get("images") or [])
        entry |= _commons(ref, has_catalog_pictures=bool(catalog_pictures)) | museum_links(ref)
        if entry.get("images") != catalog_pictures:  # Commons shown: the catalog's pictures if a file fails to load
            entry["fallbacks"] = catalog_pictures
        items.append(entry)
    return {"intro": view["intro"], "footer": view["footer"] + _expired_note(view, memory, chat_id), "items": items,
            "mine_buttons": bool(view.get("mine_buttons")), "revision": view.get("revision", 0),
            "mine_label": _mine_label(view.get("mine_label")),
            "saving": view.get("mine_label") == replies.SAVE_LABEL,  # a thematic list: "Save to Found"
            "not_mine_button": bool(view.get("not_mine_button")), "not_mine_label": replies.NOT_MINE_LABEL,
            "more_search": bool(view.get("more_search"))}


def details(ref: ResultRef, item: ItemDetails | None) -> dict:
    """An item's "More details": all of Numista's data we have (shown only), the printing figures only on a click
    (None: not asked yet; "": asked, none known); our LLM's description once the catalog data has expired. An AI
    suggestion without a catalog record: what our model says about it, marked as such (no catalog numbers)."""
    if item is None and ref.ai_only and ref.identification is not None:
        known = ref.identification
        rows = [("Face value (our AI)", known.denomination), ("Currency (our AI)", known.currency),
                ("Obverse (our AI)", known.obverse), ("Reverse (our AI)", known.reverse)]
        return {"more": [[label, value] for label, value in rows if value], "about": known.description or "",
                "expired": False, "ai": True}
    if item is None:
        own = ref.identification
        return {"more": [], "about": own.description if own and own.description else "", "expired": True}
    ids = item.catalog_ids
    catalog = ", ".join(v for v in (ids.pick, ids.krause, *ids.others) if v)
    more = item.more or [[label, value] for label, value in (
        ("Material", item.material), ("Size", item.dimensions), ("Obverse", item.obverse),
        ("Reverse", item.reverse)) if value and value != "no description"]
    return {"more": ([["Catalog numbers", catalog]] if catalog else []) + more, "about": "", "expired": False,
            "figures": item.mintage, "figures_label": "Printed" if item.kind == "banknote" else "Minted"}


def card_view(message: BaseMessage, memory: ShortTermMemory, chat_id: str) -> dict | None:
    """The cards of the chosen items, for the browser: pictures, the details as label / value rows, the source.
    Numista data while the short-term memory has it, otherwise our own data. Built when shown only: never saved."""
    view = message.additional_kwargs.get(VIEW_KEY)
    if not view or view["type"] != "cards":
        return None
    cards = []
    for ref in (ResultRef(**r) for r in view["refs"]):
        item = catalog_item(memory, chat_id, ref)
        card = {"number": ref.number, "numista_id": ref.numista_id, "url": ref.url, "images": [], "rows": [],
                "about": "", "note": "A feature you described is on the other side."
                if item is not None and item.match.side_mismatch else ""}
        if item is not None:
            ids = item.catalog_ids
            catalog = ", ".join(v for v in (ids.pick, ids.krause, *ids.others) if v)
            rows = [("Country", item.country), ("Years", item.years), ("Catalog numbers", catalog)]
            # "More details" (folded): the rest of the item; the printing figures only on a click (one request).
            more = item.more or [[label, value] for label, value in (
                ("Material", item.material), ("Size", item.dimensions), ("Obverse", item.obverse),
                ("Reverse", item.reverse)) if value and value != "no description"]
            card |= {"title": item.title, "images": item.image_urls[:2],
                     "rows": [[label, value] for label, value in rows if value], "more": more,
                     "figures": item.mintage,  # None: not asked yet; "": asked, none known
                     "figures_label": "Printed" if item.kind == "banknote" else "Minted"}
        else:  # expired: our own data
            own = _own(ref)
            known = ref.identification
            card |= {"title": own["title"], "rows": [[label, value] for label, value in
                                                     (("Country", own["country"]), ("Years", own["years"])) if value],
                     "about": known.description if known else ""}
        card |= _commons(ref) | museum_links(ref)
        cards.append(card)
    return {"cards": cards, "footer": view["footer"] + _expired_note(view, memory, chat_id)}


def _own(ref: ResultRef) -> dict:
    known = ref.identification
    if known is None:
        return {"title": "Catalog item", "country": "", "years": ""}
    return {"title": known.title, "country": known.country, "years": known.years() or ""}


def _commons(ref: ResultRef, has_catalog_pictures: bool = False) -> dict:
    """Open-licence pictures (Wikimedia Commons or a fallback source; found for the item, saved with it) come first:
    shown even after the short-term memory has expired, with their source, author and licence. Without them:
    Numista's, while the memory has them. A picture that could not be compared with the catalog's ("unverified")
    never replaces a catalog picture."""
    if not ref.pictures:
        return {}
    if has_catalog_pictures and any(p.check == "unverified" for p in ref.pictures):
        return {}
    return {"images": [p.image for p in ref.pictures], "links": [p.page for p in ref.pictures],
            "credits": [{"page": p.page, "author": p.author, "licence": p.licence, "source": p.source_name}
                        for p in ref.pictures]}


commons_pictures = _commons  # for the lazy enrichment (app/agent/service.py)


def museum_links(ref: ResultRef) -> dict:
    """The item's pages in the museum collections (Smithsonian; Europeana in older records), shown next to its Numista link."""
    links = [{"source": f.source, "url": f.url} for f in ref.open_sources if f.url]
    return {"museum": links} if links else {}


def _expired_note(view: dict, memory: ShortTermMemory, chat_id: str) -> str:
    expired = any(catalog_item(memory, chat_id, ref) is None for ref in (ResultRef(**r) for r in view["refs"])
                  if ref.catalog_key)
    return f"\n\n{replies.EXPIRED}" if expired else ""
