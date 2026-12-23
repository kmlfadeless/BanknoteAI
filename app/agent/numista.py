"""Catalog backed by the Numista API v3 (https://en.numista.com/api/doc/): banknotes and coins, with catalogue
references (Pick, KM, ...), side descriptions, pictures and mintages. Needs a free API key (header Numista-API-Key).

Every request goes through the metered transport (app/integrations/numista_transport.py): charged to the turn's
budget and reserved against the monthly allowance before it is sent; no retries, no redirects.

Lookups (app/agent/catalog.py): by catalogue number (Pick / KM) in one country, by country and years, or by the
customer's description. Each method sends at most ONE /types request (no hidden second query, no base-number retry,
no second issuer: those are offered to the customer as an explicit extra search). Lookups give SUMMARIES (title,
issuer, years, a face value parsed conservatively from the title; no sides, no verified catalogue numbers); the full
record (1 request) only when the customer opens "More details"; the issues (1 request) only on "Show printing
figures".

Terms of use: nothing from Numista is cached here beyond short-term memory (the issuer and object type lists, for
an hour), and nothing is logged except our own parameters (our country codes, years): never Numista's issuer codes,
titles or responses. Items are kept per chat in app/agent/memory.py.
"""

from __future__ import annotations

import html
import logging
import re
import threading
import time
from typing import Any

import requests

from app.agent import countries
from app.agent.catalog import best_matches, catalog_number, is_zero_euro, match_item
from app.agent.periods import search_years
from app.agent.schemas import CatalogIds, ItemDetails, ItemKind, SearchCriteria
from app.domain.denomination import face_value
from app.integrations.numista_transport import MeteredTransport
from app.services.budget import DETAILS, FIGURES, METADATA, SEARCH
from app.services.quota import InMemoryQuota, Quota

log = logging.getLogger(__name__)

API = "https://api.numista.com/v3"
ID_PREFIX = "numista-"
SEARCH_PAGE_SIZE = 50
# Numista ids of the reference catalogues: Pick (Standard Catalog of World Paper Money) and KM (Standard Catalog of
# World Coins). Fixed: Numista's list of 3 000+ catalogues takes half a minute to load.
CATALOGUES = {"banknote": 931, "coin": 3}
MINTAGE_YEARS_SHOWN = 8
COMMENTS_LENGTH = 800  # characters of Numista's comments shown under "More details"
MAX_ISSUERS_PER_SEARCH = 3  # issuers considered (ranked); one is searched per request, the others are offered
LISTS_TTL_SECONDS = 60 * 60  # issuer and object type lists: short-term memory only
# Top-level object types of Numista; resolved by name from /object_types (147 = Coins per the API documentation).
OBJECT_TYPE_NAMES = {"coin": "coins", "banknote": "banknotes"}
# Zero euro souvenir notes are no "Banknotes" for Numista: they are exonumia, filed under the country they are about, as
# "Souvenir banknotes > Zero-euro banknotes". That type is resolved by name too (`_zero_euro_scope`).
ZERO_EURO_CODE = countries.ZERO_EURO
ZERO_EURO_QUERY = "0 euro"  # how their titles begin: the text search when the type cannot be resolved
EXONUMIA = "exonumia"  # the (deprecated) category that holds them


_ZERO_EURO_TITLE = re.compile(r"\s*0\s*euro", re.IGNORECASE)  # "0 Euro - ...", not "Medal - 0 Euro anniversary"


def _is_zero_euro_type(name: str) -> bool:
    """"Zero-euro banknotes": by the words of the name, so a small change of its spelling does not lose it."""
    words = set(re.findall(r"[a-z0-9]+", name.lower()))
    return "euro" in words and bool(words & {"zero", "0"})


class NumistaCatalog:
    def __init__(self, api_key: str, session: requests.Session | None = None, timeout: float = 15,
                 quota: Quota | None = None, transport: MeteredTransport | None = None) -> None:
        self._transport = transport or MeteredTransport(api_key, quota or InMemoryQuota(), session, timeout)
        self._lock = threading.Lock()
        self._lists: dict[str, tuple[float, Any]] = {}  # short-term: issuers by country code, object types

    # --- Catalog interface -------------------------------------------------------------------------------------
    def find_by_number(self, kind: ItemKind, codes: list[str], country_name: str, number: str,
                       trace: list[dict], year_from: int | None = None, year_to: int | None = None) -> list[ItemDetails]:
        """ONE request for exactly this number (suffixes kept: "222a" is not "222"). The hits are what Numista
        returned for the query: the number is NOT copied onto them as a fact (`requested_number` says what was
        asked); a verified catalogue number only comes from the full record."""
        wanted = catalog_number(number)
        if not wanted:
            return []
        zero_euro = ZERO_EURO_CODE in codes
        if zero_euro:
            kind_scope, _ = self._zero_euro_scope()
            codes = [c for c in codes if c != ZERO_EURO_CODE]
            country_name = ""
        else:
            kind_scope = self._base_params(kind)
        issuer = next(iter(self._issuer_codes(codes, country_name, year_from, year_to)), None)
        scope = kind_scope | {"catalogue": CATALOGUES[kind]} | ({"issuer": issuer} if issuer else {})
        found = self._search_types(scope | {"number": wanted}, trace, [ZERO_EURO_CODE, *codes] if zero_euro else codes)
        if not issuer and codes:  # the country is not one of Numista's issuers by name: filtered locally
            found = [h for h in found if countries.identify_issuer(self._issuer_name(h)) in codes]
        return [self._from_search_hit(h, kind).model_copy(update={"requested_number": wanted}) for h in found]

    def browse(self, kind: ItemKind, codes: list[str], country_name: str, year_from: int | None,
               year_to: int | None, trace: list[dict], value: str | None = None,
               words: str = "") -> list[ItemDetails]:
        if ZERO_EURO_CODE in codes:
            return self._zero_euro_notes(codes, year_from, year_to, trace, words)
        issuer = next(iter(self._issuer_codes(codes, country_name, year_from, year_to)), None)
        if issuer is None:
            trace.append({"skipped": "browse", "reason": "no catalog issuer for the place"})
            return []  # all countries of a period: too broad for one page
        params = self._base_params(kind) | {"issuer": issuer} | self._date(year_from, year_to)
        if value:  # the face value as a word of the title ("10" finds "10 Hryven", not "100 Hryven")
            params |= {"q": value}
        return [self._from_search_hit(h, kind) for h in self._search_types(params, trace, codes)]

    def _zero_euro_notes(self, codes: list[str], year_from: int | None, year_to: int | None, trace: list[dict],
                         words: str = "") -> list[ItemDetails]:
        """ONE request for zero euro souvenir notes, among the souvenirs (never the banknotes in circulation, which do
        not include them): of the country named with them, by words of their titles. Without the exact type in
        Numista's list the souvenirs are searched by the face value in the title, and only what has it is kept."""
        scope, exact = self._zero_euro_scope()
        issuer = next(iter(self._issuer_codes([c for c in codes if c != ZERO_EURO_CODE], None, year_from, year_to)),
                      None)
        query = words if exact else " ".join(w for w in (ZERO_EURO_QUERY, words) if w)
        params = scope | self._date(year_from, year_to) | ({"issuer": issuer} if issuer else {}) \
            | ({"q": query, "order": "relevance"} if query else {})
        found = [self._from_search_hit(h, "banknote") for h in self._search_types(params, trace, codes)]
        kept = found if exact else [i for i in found if is_zero_euro(i) and _ZERO_EURO_TITLE.match(i.title)]
        if len(kept) < len(found):
            trace.append({"zero_euro_filter": len(found) - len(kept)})
        return kept

    def search(self, kind: ItemKind, criteria: SearchCriteria, limit: int = 10,
               trace: list[dict] | None = None, words: str = "") -> list[ItemDetails]:
        """ONE request: the best-ranked issuer and the period (matched locally), or, without a known issuer, the
        face value and currency as text. Further issuers are reported in the trace, not searched."""
        trace = trace if trace is not None else []
        year_from, year_to = search_years(criteria.year_from, criteria.year_to, criteria.era)
        codes = [*criteria.countries, *criteria.related_countries]
        if ZERO_EURO_CODE in codes:
            return self._scored(self._zero_euro_notes(codes, year_from, year_to, trace, words), criteria, limit)
        params = self._base_params(kind) | self._date(year_from, year_to)
        query = " ".join(v for v in (criteria.denomination, criteria.currency) if v)
        if words:  # an agent's distinctive words from our evidence (lookup.title_words): the title search
            query = words
        issuers = self._issuer_codes(codes, criteria.place_text, year_from, year_to)
        if issuers:
            scoped = params | {"issuer": issuers[0]} | ({"q": words} if words else {})
            if len(issuers) > 1:
                trace.append({"deferred_issuers": len(issuers) - 1})
        else:
            if criteria.place_text and query and not words:  # a place that is no issuer we know: its words narrow
                query = " ".join([query, *criteria.place_text.split()[:3]])  # the title search
            scoped = params | ({"q": query, "order": "relevance"} if query else {})
        hits = {hit["id"]: hit for hit in self._search_types(scoped, trace, codes[:1])}
        if criteria.regions and not criteria.countries:  # "somewhere in Europe": filtered locally, one page only
            hits = {i: h for i, h in hits.items()
                    if countries.in_regions(countries.identify_issuer(self._issuer_name(h)) or "", criteria.regions)}
            trace.append({"region_filter": criteria.regions, "hits_left": len(hits), "coverage": "one page"})
        return self._scored([self._from_search_hit(h, kind) for h in hits.values()], criteria, limit)

    @staticmethod
    def _scored(items: list[ItemDetails], criteria: SearchCriteria, limit: int) -> list[ItemDetails]:
        """By the summaries only (title, issuer, years): no details are fetched, to save requests."""
        scored = [item.model_copy(update={"match": match_item(item, criteria)}) for item in items]
        return best_matches([s for s in scored if s.match.score > 0] or scored, limit)

    def get(self, item_id: str) -> ItemDetails | None:
        if not item_id.startswith(ID_PREFIX) or not item_id[len(ID_PREFIX):].isdigit():
            return None
        type_id = item_id[len(ID_PREFIX):]
        data = self._get(f"/types/{type_id}", {"lang": "en"}, DETAILS)
        if data is None:
            return None
        # One request: the issues (only for the printed / minted numbers) would cost a second one.
        return self._to_details(data, [])

    def figures(self, item_id: str) -> str | None:
        """The issues (printed / minted per year): one request, only when the customer asks for them."""
        if not item_id.startswith(ID_PREFIX) or not item_id[len(ID_PREFIX):].isdigit():
            return None
        return self._mintage(self._get(f"/types/{item_id[len(ID_PREFIX):]}/issues", {"lang": "en"}, FIGURES) or [])

    # --- Numista requests --------------------------------------------------------------------------------------
    def _get(self, path: str, params: dict | None, family: str) -> Any:
        """One metered attempt (raises CatalogError = CatalogUnavailable with a reason)."""
        return self._transport.get(path, params, family)

    def purge(self) -> None:
        """Scheduled (ShortTermMemory.start_janitor): finished answers leave the transport too."""
        self._transport.purge()

    def _search_types(self, params: dict, trace: list[dict], codes: list[str] | None = None) -> list[dict]:
        # The trace (developer log, saved with the chat) gets OUR parameters only: our country codes instead of
        # Numista's issuer code, no object type id, no catalog text.
        ours = {k: v for k, v in params.items() if k in ("date", "number", "q", "count")}
        if "issuer" in params:
            ours["countries"] = list(codes or [])
        body = self._get("/types", params, SEARCH) or {}
        found = body.get("types", []) if isinstance(body, dict) else []
        total = body.get("count") if isinstance(body, dict) else None
        # Coverage from Numista's own total when it sends one; a full page alone does not prove there are more.
        coverage = ("complete" if isinstance(total, int) and total <= len(found)
                    else "partial" if isinstance(total, int) else "unknown")
        trace.append({"query": ours, "hits": len(found), "coverage": coverage,
                      **({"total": total} if isinstance(total, int) else {})})
        return found

    def _short_term(self, name: str, load):
        with self._lock:
            cached = self._lists.get(name)
            if cached and time.monotonic() - cached[0] < LISTS_TTL_SECONDS:
                return cached[1]
        value = load()
        with self._lock:
            self._lists[name] = (time.monotonic(), value)
        return value

    def _object_types(self) -> list[tuple[str, int, bool]]:
        """(name in lower case, id, is it a top-level type) of every Numista object type: one cached metadata request."""
        def load():
            listing = self._get("/object_types", {"lang": "en"}, METADATA) or {}
            types = listing.get("object_types", listing) if isinstance(listing, dict) else listing
            return [(t["name"].lower(), t["id"], not t.get("parent")) for t in types if isinstance(t, dict)]
        return self._short_term("object_types", load)

    def _kind_filter(self, kind: ItemKind) -> dict:
        object_type = next((id_ for name, id_, top in self._object_types() if top and name == OBJECT_TYPE_NAMES[kind]),
                           None)
        # The deprecated `category` filter still works if the object type cannot be resolved.
        return {"object_type": object_type} if object_type else {"category": kind}

    def _zero_euro_scope(self) -> tuple[dict[str, Any], bool]:
        """(the request's scope for zero euro souvenir notes, whether it holds nothing else): their own object type,
        or else the whole exonumia category."""
        own = next((id_ for name, id_, _ in self._object_types() if _is_zero_euro_type(name)), None)
        scope = {"object_type": own} if own else {"category": EXONUMIA}
        return {"lang": "en", "count": SEARCH_PAGE_SIZE} | scope, own is not None

    def _base_params(self, kind: ItemKind) -> dict[str, Any]:
        return {"lang": "en", "count": SEARCH_PAGE_SIZE} | self._kind_filter(kind)

    @staticmethod
    def _date(year_from: int | None, year_to: int | None) -> dict:
        if not (year_from or year_to):
            return {}
        low, high = year_from or year_to, year_to or year_from
        return {"date": str(low) if low == high else f"{low}-{high}"}

    def _issuer_codes(self, codes: list[str], place_text: str | None = None, year_from: int | None = None,
                      year_to: int | None = None) -> list[str]:
        """Numista issuer codes for our country codes (named ones first, then related ones), ranked by the SEARCH
        period (not by when the country existed), at most MAX_ISSUERS_PER_SEARCH. A place that is not one of our
        countries is matched by name."""
        if not (codes or place_text):
            return []
        exact, loose = self._short_term("issuers", self._load_issuers)
        wanted = list(codes)
        if not wanted and place_text:  # not one of our countries: the customer's words as a name
            text = place_text.lower()
            wanted = [c for c in exact if countries.name_of(c).lower() in text]
        codes = [code for c in wanted if (code := self._issuer_of(c, exact, loose, year_from, year_to))]
        return list(dict.fromkeys(codes))[:MAX_ISSUERS_PER_SEARCH]

    def _load_issuers(self) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
        """Numista's issuer list matched to our country codes by local code: exact name matches and loose ones."""
        listing = self._get("/issuers", {"lang": "en"}, METADATA) or {}
        issuers = listing.get("issuers", []) if isinstance(listing, dict) else listing
        exact: dict[str, list[dict]] = {}
        loose: dict[str, list[dict]] = {}
        for issuer in issuers:
            code, is_exact = countries.match_issuer(issuer.get("name", ""))
            if code:
                entry = {"code": issuer["code"], "level": issuer.get("level", 0),
                         "years": countries.years_in_name(issuer.get("name", "")),
                         "named": countries.is_main_name(code, issuer.get("name", ""))}
                (exact if is_exact else loose).setdefault(code, []).append(entry)
        return exact, loose

    @staticmethod
    def _issuer_of(code: str, exact: dict, loose: dict, year_from: int | None = None,
                   year_to: int | None = None) -> str | None:
        """The best Numista issuer for one of our countries, for the search period:
        1. an exact name match whose years fit the period (the most specific: a parent issuer includes its children);
        2. the exact match of other years when our country data says the country existed in the period;
        3. an exact match of a related country whose years fit, e.g. Weimar Republic -> "Germany (1871-1948)";
        4. the country's own exact match of other years, else a loose match ("... within the Russian Empire").
        Without a period, the issuer's years are compared with the country's own existence."""
        entry = countries.country(code)

        def fit(issuer: dict) -> int:  # 0: years known and overlapping, 1: no years, 2: other years
            if issuer["years"] is None:
                return 1
            low, high = issuer["years"]
            if year_from or year_to:
                p_low, p_high = year_from or year_to, year_to or year_from
                return 0 if low <= p_high and (high or 9999) >= p_low else 2
            if entry is None:
                return 1
            return 0 if entry.active_in(low, high or 9999) else 2

        def best(issuers):  # years fit, named like our country ("United Kingdom", not "England"), most specific
            return sorted(issuers, key=lambda i: (fit(i), not i["named"], -i["level"]))

        own = best(exact.get(code, []))
        if own and fit(own[0]) < 2:
            return own[0]["code"]
        # The catalog's name gives other years, but our country data says the country existed in the period: its
        # own issuer still, not a related one ("Russian Socialist Federative Soviet Republic (1917-1922)" for a 1923
        # note of the RSFSR, which existed until 1923; the related Soviet Union's page does not list it). Years
        # outside our data's still go to the related issuer.
        if own and entry is not None and (year_from or year_to) and entry.active_in(year_from, year_to):
            return own[0]["code"]
        related = [i for other in (entry.related if entry else ()) for i in exact.get(other, [])]
        for wanted_fit in (0, 1):
            fitting = best(i for i in related if fit(i) == wanted_fit)
            if fitting:
                return fitting[0]["code"]
        if own:
            return own[0]["code"]
        candidates = sorted(loose.get(code, []), key=lambda i: (fit(i), i["level"]))
        return candidates[0]["code"] if candidates else None

    @staticmethod
    def _issuer_name(hit: dict) -> str:
        return (hit.get("issuer") or {}).get("name", "")

    # --- Mapping -----------------------------------------------------------------------------------------------
    @staticmethod
    def _years(data: dict) -> str:
        low, high = data.get("min_year"), data.get("max_year")
        if low and high and low != high:
            return f"{low}-{high}"
        return str(low or high or "unknown")

    @staticmethod
    def _kind_of(data: dict, fallback: ItemKind) -> ItemKind:
        text = f"{data.get('category', '')} {(data.get('object_type') or {}).get('name', '')} {data.get('type', '')}"
        return "banknote" if "banknote" in text.lower() else "coin" if "coin" in text.lower() else fallback

    def _from_search_hit(self, hit: dict, kind: ItemKind) -> ItemDetails:
        """An item known from a lookup: a SUMMARY. The face value is parsed from the title conservatively (empty if
        unreadable), sides are unknown (never a visual match), no catalogue numbers are verified."""
        issuer = _display_issuer(hit)
        value = face_value(hit["title"], countries.long_scale(issuer))
        zero_euro = _is_zero_euro_type((hit.get("object_type") or {}).get("name", ""))
        if zero_euro and value is None:  # the title names only the place: the type says the value
            value = 0
        return ItemDetails(
            id=f"{ID_PREFIX}{hit['id']}", kind=self._kind_of(hit, kind), title=hit["title"],
            country=issuer, years=self._years(hit), catalog_ids=CatalogIds(numista=f"N#{hit['id']}"),
            denomination=_value_text(value), currency="Euro" if zero_euro else "", short_description="", obverse="",
            reverse="",
            image_urls=[url for url in (hit.get("obverse_thumbnail"), hit.get("reverse_thumbnail")) if url],
            record="summary",
        )

    def _to_details(self, data: dict, issues: list[dict]) -> ItemDetails:
        issuer = _display_issuer(data)
        value = data.get("value") or {}
        ids = CatalogIds(numista=f"N#{data['id']}")
        for ref in data.get("references") or []:
            code, number = (ref.get("catalogue") or {}).get("code", ""), ref.get("number", "")
            if code == "KM" and not ids.krause:
                ids.krause = f"KM#{number}"
            elif re.fullmatch(r"P|Pick", code) and not ids.pick:
                ids.pick = f"P#{number}"
            else:
                ids.others.append(f"{code} {number}".strip())
        size = f"{data['size']} mm" if data.get("size") else None
        weight = f"{data['weight']} g" if data.get("weight") else None
        about = [data.get("type"), (data.get("composition") or {}).get("text"), data.get("shape")]
        if (data.get("demonetization") or {}).get("is_demonetized"):
            about.append("demonetized")
        pictures = [(data.get(side) or {}).get("picture") for side in ("obverse", "reverse")]
        return ItemDetails(
            id=f"{ID_PREFIX}{data['id']}", kind=self._kind_of(data, "coin"), title=data["title"],
            country=issuer, years=self._years(data), catalog_ids=ids,
            denomination=value.get("text") or data["title"], currency=(value.get("currency") or {}).get("name", ""),
            mintage=self._mintage(issues), short_description=", ".join(a for a in about if a) or data["title"],
            obverse=self._side(data.get("obverse")), reverse=self._side(data.get("reverse")),
            material=(data.get("composition") or {}).get("text"),
            dimensions=", ".join(d for d in (size, weight) if d) or None,
            image_urls=[p for p in pictures if p], source_url=data.get("url"), more=self._more(data),
            record="full",
        )

    @staticmethod
    def _more(data: dict) -> list[list[str]]:
        """The rest of the item, for "More details" on the card (shown only, short-term memory)."""
        def text(value) -> str:
            return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(value or "")))).strip()

        def names(entries) -> str:
            return ", ".join(text(e.get("name")) for e in entries or [] if isinstance(e, dict) and e.get("name"))

        size = " × ".join(f"{s}" for s in (data.get("size"), data.get("size2")) if s)
        demonetized = data.get("demonetization") or {}
        rows = [
            ("Type", text(data.get("type"))), ("Series", text(data.get("series"))),
            ("Issued by", text((data.get("issuing_entity") or {}).get("name"))), ("Ruler", names(data.get("ruler"))),
            ("Material", text((data.get("composition") or {}).get("text"))),
            ("Size", f"{size} mm" if size else ""), ("Weight", f"{data['weight']} g" if data.get("weight") else ""),
            ("Shape", text(data.get("shape"))), ("Technique", text((data.get("technique") or {}).get("text"))),
            ("Printer" if data.get("printers") else "Mint", names(data.get("printers") or data.get("mints"))),
        ]
        for name, side in (("Obverse", data.get("obverse")), ("Reverse", data.get("reverse"))):
            side = side or {}
            rows += [(name, text(side.get("description"))), (f"{name} lettering", text(side.get("lettering"))),
                     (f"{name} lettering (translation)", text(side.get("lettering_translation")))]
        rows += [("Watermark", text((data.get("watermark") or {}).get("description"))),
                 ("Demonetized", text(demonetized.get("demonetization_date")) or "yes"
                  if demonetized.get("is_demonetized") else ""),
                 ("Comments", text(data.get("comments"))[:COMMENTS_LENGTH])]
        return [[label, value] for label, value in rows if value]

    @staticmethod
    def _side(side: dict | None) -> str:
        if not side:
            return "no description"
        parts = [side.get("description"), f"Lettering: {side['lettering']}" if side.get("lettering") else None]
        return " ".join(re.sub(r"\s+", " ", p).strip() for p in parts if p) or "no description"

    @staticmethod
    def _mintage(issues: list[dict]) -> str | None:
        """Per year; several printings in one year (series, signatures) are added up and counted."""
        known = [i for i in issues if i.get("mintage")]
        if not known:
            return None
        years: dict[str, list[int]] = {}
        for issue in known:
            year = f"{issue.get('year') or issue.get('gregorian_year') or '?'}"
            year += f" {issue['mint_letter']}" if issue.get("mint_letter") else ""
            years.setdefault(year, []).append(issue["mintage"])

        def number(value: int) -> str:
            return f"{value:,}".replace(",", " ")

        parts = [f"{year}: {number(sum(counts))}" + (f" ({len(counts)} printings)" if len(counts) > 1 else "")
                 for year, counts in list(years.items())[:MINTAGE_YEARS_SHOWN]]
        if len(years) > MINTAGE_YEARS_SHOWN:
            parts.append(f"… {len(years) - MINTAGE_YEARS_SHOWN} more years")
        if len(known) == len(issues) and len(years) > 1:
            parts.append(f"total {number(sum(i['mintage'] for i in known))}")
        return "; ".join(parts)


def _value_text(value: float | None) -> str:
    if value is None:
        return ""
    return str(int(value)) if value == int(value) else str(value)


def _display_issuer(data: dict) -> str:
    """The issuer without the years Numista adds to it ("Zimbabwe (1980-...)" is the country's period, not the
    item's: shown next to an item's name it reads like the item's years)."""
    name = (data.get("issuer") or {}).get("name", "")
    return re.sub(r"\s*\([^()]*\d{4}[^()]*\)", "", name).strip() or name
