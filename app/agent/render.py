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


def own_line(ref: ResultRef, numbered: bool = True) -> str:
    """One item in our own words only."""
    known = ref.identification
    name = f"**{known.title}**" + (f", {known.years()}" if known and known.years() else "") if known else "Catalog item"
    return f"{f'{ref.number}. ' if numbered else ''}{name} · {source(ref)}"


def results_message(refs: list[ResultRef], kind: ItemKind, intro: str | None = None,
                    footer: str | None = None) -> AIMessage:
    intro = intro or prompts.RESULTS_INTRO.format(count=len(refs), kind=kind)
    footer = footer or prompts.RESULTS_FOOTER
    text = "\n".join([intro, *(own_line(r) for r in refs), "", footer])
    return _message(text, "results", refs, intro, footer)


def cards_message(refs: list[ResultRef], kind: ItemKind, ask: bool = True) -> AIMessage:
    """ask: the customer did not choose it (the search found exactly one item): is it theirs?"""
    footer = (prompts.CARD_FOOTER if ask else prompts.CARD_FOOTER_CHOSEN).format(kind=kind)
    numbered = len(refs) > 1
    text = "\n\n".join([*(own_line(r, numbered) for r in refs), footer])
    return _message(text, "cards", refs, "", footer)


def _message(text: str, view: str, refs: list[ResultRef], intro: str, footer: str) -> AIMessage:
    payload = {"type": view, "intro": intro, "footer": footer, "refs": [r.model_dump() for r in refs]}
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
    if ref.side_mismatch:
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
        f"- {'Printed' if item.kind == 'banknote' else 'Minted'}: {item.mintage or 'unknown'}",
        f"- Catalog numbers: {catalog or 'unknown'}",
        f"- Obverse (front): {item.obverse}",
        f"- Reverse (back): {item.reverse}",
    ]
    if ref.side_mismatch:
        lines.append("\nNote: a feature you described is on the other side.")
    lines.append(source(ref))
    return "\n".join(lines)


def result_items(message: BaseMessage, memory: ShortTermMemory, chat_id: str) -> dict | None:
    """A result list for the picker in the browser (tick and "Choose"): intro, footer and one entry per item, with
    the Numista data (title, country, years, catalog numbers, pictures) while the short-term memory has it,
    otherwise our own data. Built when shown only: never saved."""
    view = message.additional_kwargs.get(VIEW_KEY)
    if not view or view["type"] != "results":
        return None
    items = []
    for ref in (ResultRef(**r) for r in view["refs"]):
        item = memory.get(chat_id, ref.id)
        entry = {"number": ref.number, "numista_id": ref.numista_id, "url": ref.url, "images": [], "ids": "",
                 "note": "A feature you described is on the other side." if ref.side_mismatch else ""}
        if item is not None:
            entry |= {"title": item.title, "country": item.country, "years": item.years,
                      "images": item.image_urls[:2],
                      "ids": ", ".join(v for v in (item.catalog_ids.pick, item.catalog_ids.krause) if v)}
        else:
            entry |= _own(ref)
        items.append(entry)
    return {"intro": view["intro"], "footer": view["footer"] + _expired_note(view, memory, chat_id), "items": items}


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
                "about": "", "note": "A feature you described is on the other side." if ref.side_mismatch else ""}
        if item is not None:
            ids = item.catalog_ids
            catalog = ", ".join(v for v in (ids.pick, ids.krause, *ids.others) if v)
            rows = [("Country", item.country), ("Years", item.years),
                    ("Printed" if item.kind == "banknote" else "Minted", item.mintage),
                    ("Material", item.material), ("Size", item.dimensions), ("Catalog numbers", catalog),
                    ("Obverse (front)", item.obverse), ("Reverse (back)", item.reverse)]
            card |= {"title": item.title, "images": item.image_urls[:2],
                     "rows": [[label, value] for label, value in rows if value and value != "no description"]}
        else:  # expired: our own data
            own = _own(ref)
            known = ref.identification
            card |= {"title": own["title"], "rows": [[label, value] for label, value in
                                                     (("Country", own["country"]), ("Years", own["years"])) if value],
                     "about": known.description if known else ""}
        cards.append(card)
    return {"cards": cards, "footer": view["footer"] + _expired_note(view, memory, chat_id)}


def _own(ref: ResultRef) -> dict:
    known = ref.identification
    if known is None:
        return {"title": "Catalog item", "country": "", "years": ""}
    return {"title": known.title, "country": known.country, "years": known.years() or ""}


def _expired_note(view: dict, memory: ShortTermMemory, chat_id: str) -> str:
    expired = any(memory.get(chat_id, ref["id"]) is None for ref in view["refs"])
    return f"\n\n{prompts.EXPIRED}" if expired else ""
