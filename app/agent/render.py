"""Replies that show catalog items: what is saved, and what the customer sees.

A result list or an item card is saved as an AIMessage whose text holds only our own data (list numbers, our LLM
identification, the N# and its link): that is what the LLM, the database and the traces see. The references are in
`additional_kwargs["catalog_view"]`. When the reply goes to the browser, `for_customer` adds the Numista data from
the chat's short-term memory, with the attribution Numista's terms require ("Source: Numista · N#...").
"""

from __future__ import annotations

import uuid

from langchain_core.messages import AIMessage, BaseMessage

from app.agent import prompts
from app.agent.memory import ShortTermMemory
from app.agent.schemas import ItemDetails, ItemKind, ResultRef

VIEW_KEY = "catalog_view"


def source(ref: ResultRef) -> str:
    """Attribution line: required for every Numista result."""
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
    if ref.verification == "verified":
        parts.append("matches what you described")
    elif ref.verification == "partially_verified":
        parts.append("partly matches")
    elif ref.verification == "contradicted":
        parts.append("something you described does not fit")
    elif ref.verification == "unverified":
        parts.append("not verified")
    theme = {"verified": "theme shown in the catalog description",
             "reference": "theme from our sourced notes, not checked in the catalog",
             "hypothesis": "theme not verified (our AI's assumption)",
             "unverified": "theme not verified", "not_found": "theme not mentioned in the catalog description"}
    if ref.theme_status in theme:
        parts.append(theme[ref.theme_status])
    return " · ".join(parts)


def own_line(ref: ResultRef, numbered: bool = True) -> str:
    """One item in our own words only."""
    return f"{f'{ref.number}. ' if numbered else ''}{own_label(ref)} · {source(ref)}"


def own_name(ref: ResultRef) -> str:
    """"number 3, **100 Karbovantsiv 1992**": our LLM's name, or the N# if we have none."""
    known = ref.identification
    return f"number {ref.number}, **{known.title}**" if known else f"number {ref.number} (Numista · {ref.numista_id})"


def results_message(refs: list[ResultRef], kind: ItemKind, intro: str | None = None,
                    footer: str | None = None, mine_buttons: bool = True, revision: int = 0,
                    more_search: bool = False, mine_label: str | None = None) -> AIMessage:
    """The list: every item with its details folded. mine_buttons: "This is mine" under each item (not for a
    currency overview: the customer asked about the whole collection)."""
    if intro is None:
        intro = (prompts.RESULTS_INTRO_ONE if len(refs) == 1 else prompts.RESULTS_INTRO).format(count=len(refs),
                                                                                                  kind=kind)
    footer = footer or prompts.RESULTS_FOOTER
    text = "\n".join([intro, *(own_line(r) for r in refs), "", footer])
    return _message(text, "results", refs, intro, footer, mine_buttons=mine_buttons, revision=revision,
                    more_search=more_search, mine_label=mine_label or "This is mine")


def _message(text: str, view: str, refs: list[ResultRef], intro: str, footer: str, **extra) -> AIMessage:
    payload = {"type": view, "intro": intro, "footer": footer, "refs": [r.model_dump() for r in refs], **extra}
    return AIMessage(text, id=str(uuid.uuid4()), additional_kwargs={VIEW_KEY: payload})


def for_customer(message: BaseMessage, memory: ShortTermMemory, chat_id: str) -> str:
    """The text shown in the chat: with the Numista data while the chat's short-term memory still has it."""
    view = message.additional_kwargs.get(VIEW_KEY)
    if not view:
        return str(message.content)
    refs = [ResultRef(**r) for r in view["refs"]]
    items = {ref.id: memory.get(chat_id, ref.id) for ref in refs}
    if view["type"] == "results":
        lines = [view["intro"], *(_result_line(r, items[r.id]) for r in refs), "", view["footer"]]
        text = "\n".join(lines)
    else:
        numbered = len(refs) > 1
        text = "\n\n".join([*(_card(r, items[r.id], numbered) for r in refs), view["footer"]])
    if any(item is None for item in items.values()):
        text += f"\n\n{prompts.EXPIRED}"
    return text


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
        item = memory.get(chat_id, ref.id)
        entry = {"number": ref.number, "numista_id": ref.numista_id, "url": ref.url, "images": [], "ids": "",
                 "note": "A feature you described is on the other side."
                 if item is not None and item.match.side_mismatch else "", "status": status_label(ref)}
        if item is not None:
            entry |= {"title": item.title, "country": item.country, "years": item.years,
                      "images": item.image_urls[:2],  # Numista's, while the memory has them (replaced below)
                      "ids": ", ".join(v for v in (item.catalog_ids.pick, item.catalog_ids.krause) if v)}
        else:
            entry |= _own(ref)
        catalog_pictures = list(entry.get("images") or [])
        entry |= _commons(ref, has_catalog_pictures=bool(catalog_pictures))
        if entry.get("images") != catalog_pictures:  # Commons shown: the catalog's pictures if a file fails to load
            entry["fallbacks"] = catalog_pictures
        items.append(entry)
    return {"intro": view["intro"], "footer": view["footer"] + _expired_note(view, memory, chat_id), "items": items,
            "mine_buttons": bool(view.get("mine_buttons")), "revision": view.get("revision", 0),
            "mine_label": view.get("mine_label") or "This is mine",
            "more_search": bool(view.get("more_search"))}


def details(ref: ResultRef, item: ItemDetails | None) -> dict:
    """An item's "More details": all of Numista's data we have (shown only), the printing figures only on a click
    (None: not asked yet; "": asked, none known); our LLM's description once the catalog data has expired."""
    if item is None:
        known = ref.identification
        return {"more": [], "about": known.description if known and known.description else "", "expired": True}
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
        item = memory.get(chat_id, ref.id)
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
        card |= _commons(ref)
        cards.append(card)
    return {"cards": cards, "footer": view["footer"] + _expired_note(view, memory, chat_id)}


def _own(ref: ResultRef) -> dict:
    known = ref.identification
    if known is None:
        return {"title": "Catalog item", "country": "", "years": ""}
    return {"title": known.title, "country": known.country, "years": known.years() or ""}


def _commons(ref: ResultRef, has_catalog_pictures: bool = False) -> dict:
    """Wikimedia Commons pictures (found for the item, saved with it) come first: shown even after the short-term
    memory has expired, with their author and licence. Without them: Numista's, while the memory has them. A Commons
    picture that could not be compared with the catalog's ("unverified") never replaces a catalog picture."""
    if not ref.pictures:
        return {}
    if has_catalog_pictures and any(p.check == "unverified" for p in ref.pictures):
        return {}
    return {"images": [p.image for p in ref.pictures], "links": [p.page for p in ref.pictures],
            "credits": [{"page": p.page, "author": p.author, "licence": p.licence} for p in ref.pictures]}


commons_pictures = _commons  # for the lazy enrichment (app/agent/service.py)


def _expired_note(view: dict, memory: ShortTermMemory, chat_id: str) -> str:
    expired = any(memory.get(chat_id, ref["id"]) is None for ref in view["refs"])
    return f"\n\n{prompts.EXPIRED}" if expired else ""
