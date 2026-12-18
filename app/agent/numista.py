"""Catalog backed by the Numista API v3 (https://en.numista.com/api/doc/): banknotes and coins, with catalogue
references (Pick, KM, ...), side descriptions, pictures and mintages. Needs a free API key (header Numista-API-Key).

Lookups (app/agent/catalog.py): by catalogue number (Pick / KM) in one country, by country and years, or by the
customer's description. Each is one request to /types: Numista takes one issuer per request and has no way to fetch
several items at once. The issuers come from the local country finder (app/agent/countries.py): Numista's issuer
list is matched to our country codes by local code. Lookups give summaries (title, issuer, years); the full details
of an item (2 requests: the type and its issues) are fetched only for a card the customer opens.

Terms of use: nothing from Numista is cached here beyond short-term memory (the issuer and object type lists, for
an hour), and nothing is logged except our own search parameters. Items are kept per chat in app/agent/memory.py.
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
from app.agent.catalog import CatalogError, base_number, best_matches, catalog_number, match_item
from app.agent.periods import search_years
from app.agent.schemas import CatalogIds, ItemDetails, ItemKind, SearchCriteria

log = logging.getLogger(__name__)

API = "https://api.numista.com/v3"
ID_PREFIX = "numista-"
SEARCH_PAGE_SIZE = 50
# Numista ids of the reference catalogues: Pick (Standard Catalog of World Paper Money) and KM (Standard Catalog of
# World Coins). Fixed: Numista's list of 3 000+ catalogues takes half a minute to load.
CATALOGUES = {"banknote": 931, "coin": 3}
MINTAGE_YEARS_SHOWN = 8
COMMENTS_LENGTH = 800  # characters of Numista's comments shown under "More details"
MAX_ISSUERS_PER_SEARCH = 3  # "Soviet or Russian": one search per country, the named ones first
LISTS_TTL_SECONDS = 60 * 60  # issuer and object type lists: short-term memory only
# Top-level object types of Numista; resolved by name from /object_types (147 = Coins per the API documentation).
OBJECT_TYPE_NAMES = {"coin": "coins", "banknote": "banknotes"}


class NumistaCatalog:
    def __init__(self, api_key: str, session: requests.Session | None = None, timeout: float = 15) -> None:
        self._session = session or requests.Session()
        self._session.headers.update({"Numista-API-Key": api_key})
        self._timeout = timeout
        self._lock = threading.Lock()
        self._lists: dict[str, tuple[float, Any]] = {}  # short-term: issuers by country code, object types

    # --- Catalog interface -------------------------------------------------------------------------------------
    def find_by_number(self, kind: ItemKind, codes: list[str], country_name: str, number: str,
                       trace: list[dict]) -> list[ItemDetails]:
        wanted = catalog_number(number)
        if not wanted:
            return []
        issuer = next(iter(self._issuer_codes(codes, country_name)), None)
        scope = self._base_params(kind) | {"catalogue": CATALOGUES[kind]} | ({"issuer": issuer} if issuer else {})
        found = self._search_types(scope | {"number": wanted}, trace)
        if not found and base_number(wanted) != wanted:  # "222a": the variant may be part of type 222
            found = self._search_types(scope | {"number": base_number(wanted)}, trace)
        if not issuer and codes:  # the country is not one of Numista's issuers by name: filtered locally
            found = [h for h in found if countries.identify_issuer(self._issuer_name(h)) in codes]
        ids = {"pick": f"P#{wanted}"} if kind == "banknote" else {"krause": f"KM#{wanted}"}
        return [self._from_search_hit(h, kind, **ids) for h in found]

    def browse(self, kind: ItemKind, codes: list[str], country_name: str, year_from: int | None,
               year_to: int | None, trace: list[dict]) -> list[ItemDetails]:
        issuer = next(iter(self._issuer_codes(codes, country_name)), None)
        if issuer is None:
            return []  # all countries of a period: too broad for one page
        params = self._base_params(kind) | {"issuer": issuer} | self._date(year_from, year_to)
        return [self._from_search_hit(h, kind) for h in self._search_types(params, trace)]

    def search(self, kind: ItemKind, criteria: SearchCriteria, limit: int = 10,
               trace: list[dict] | None = None) -> list[ItemDetails]:
        trace = trace if trace is not None else []
        params = self._base_params(kind) | self._date(*search_years(criteria.year_from, criteria.year_to,
                                                                    criteria.era))
        query = " ".join(v for v in (criteria.denomination, criteria.currency) if v)
        hits: dict[int, dict] = {}
        issuers = self._issuer_codes([*criteria.countries, *criteria.related_countries], criteria.place_text)
        for issuer in issuers or [None]:
            scoped = params | ({"issuer": issuer} if issuer else {})
            found = self._search_types(scoped | ({"q": query, "order": "relevance"} if query else {}), trace)
            if not found and query and (issuer or "date" in params):
                found = self._search_types(scoped, trace)  # the text was too narrow: issuer / years only
            for hit in found:
                hits.setdefault(hit["id"], hit)
        if criteria.regions and not criteria.countries:  # "somewhere in Europe": filtered locally
            hits = {i: h for i, h in hits.items()
                    if countries.in_regions(countries.identify_issuer(self._issuer_name(h)) or "", criteria.regions)}
            trace.append({"region_filter": criteria.regions, "hits_left": len(hits)})
        # Scored by the summaries only (title, issuer, years): no details are fetched, to save requests.
        scored = [item.model_copy(update={"match": match_item(item, criteria)})
                  for item in (self._from_search_hit(h, kind) for h in hits.values())]
        return best_matches([s for s in scored if s.match.score > 0] or scored, limit)

    def get(self, item_id: str) -> ItemDetails | None:
        if not item_id.startswith(ID_PREFIX) or not item_id[len(ID_PREFIX):].isdigit():
            return None
        type_id = item_id[len(ID_PREFIX):]
        data = self._get(f"/types/{type_id}", {"lang": "en"})
        if data is None:
            return None
        # One request: the issues (only for the printed / minted numbers) would cost a second one.
        return self._to_details(data, [])

    def figures(self, item_id: str) -> str | None:
        """The issues (printed / minted per year): one request, only when the customer asks for them."""
        if not item_id.startswith(ID_PREFIX) or not item_id[len(ID_PREFIX):].isdigit():
            return None
        return self._mintage(self._get(f"/types/{item_id[len(ID_PREFIX):]}/issues", {"lang": "en"}) or [])

    # --- Numista requests --------------------------------------------------------------------------------------
    def _get(self, path: str, params: dict | None = None) -> Any:
        try:
            response = self._session.get(f"{API}{path}", params=params, timeout=self._timeout)
        except requests.RequestException as error:
            raise CatalogError(f"Numista is not reachable: {error}") from error
        if response.status_code == 404:
            return None
        if response.status_code == 429:
            raise CatalogError("Numista: too many requests or monthly quota reached")
        if response.status_code == 401:
            raise CatalogError("Numista: invalid API key")
        if not response.ok:
            raise CatalogError(f"Numista answered HTTP {response.status_code}")
        return response.json()

    def _search_types(self, params: dict, trace: list[dict]) -> list[dict]:
        ours = {k: v for k, v in params.items() if k != "lang"}  # our parameters only
        log.info("numista search %s", ours)
        found = (self._get("/types", params) or {}).get("types", [])
        trace.append({"query": ours, "hits": len(found)})  # issuer / object type: Numista ids, like the N#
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

    def _kind_filter(self, kind: ItemKind) -> dict:
        def load():
            listing = self._get("/object_types", {"lang": "en"}) or {}
            types = listing.get("object_types", listing) if isinstance(listing, dict) else listing
            return {t["name"].lower(): t["id"] for t in types if isinstance(t, dict) and not t.get("parent")}

        object_type = self._short_term("object_types", load).get(OBJECT_TYPE_NAMES[kind])
        # The deprecated `category` filter still works if the object type cannot be resolved.
        return {"object_type": object_type} if object_type else {"category": kind}

    def _base_params(self, kind: ItemKind) -> dict[str, Any]:
        return {"lang": "en", "count": SEARCH_PAGE_SIZE} | self._kind_filter(kind)

    @staticmethod
    def _date(year_from: int | None, year_to: int | None) -> dict:
        if not (year_from or year_to):
            return {}
        low, high = year_from or year_to, year_to or year_from
        return {"date": str(low) if low == high else f"{low}-{high}"}

    def _issuer_codes(self, codes: list[str], place_text: str | None = None) -> list[str]:
        """Numista issuer codes for our country codes (in that order: named ones first, then related ones), at most
        MAX_ISSUERS_PER_SEARCH. A place that is not one of our countries is matched by name."""
        if not (codes or place_text):
            return []
        exact, loose = self._short_term("issuers", self._load_issuers)
        wanted = list(codes)
        if not wanted and place_text:  # not one of our countries: the customer's words as a name
            text = place_text.lower()
            wanted = [c for c in exact if countries.name_of(c).lower() in text]
        codes = [code for c in wanted if (code := self._issuer_of(c, exact, loose))]
        return list(dict.fromkeys(codes))[:MAX_ISSUERS_PER_SEARCH]

    def _load_issuers(self) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
        """Numista's issuer list matched to our country codes by local code: exact name matches and loose ones."""
        listing = self._get("/issuers", {"lang": "en"}) or {}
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
    def _issuer_of(code: str, exact: dict, loose: dict) -> str | None:
        """The best Numista issuer for one of our countries:
        1. an exact name match whose years fit (the most specific: a parent issuer includes its children);
        2. an exact match of a related country whose years fit, e.g. Weimar Republic -> "Germany (1871-1948)";
        3. a loose match ("... within the Russian Empire")."""
        entry = countries.country(code)

        def fit(issuer: dict) -> int:  # 0: years known and overlapping, 1: no years, 2: other years
            if issuer["years"] is None or entry is None:
                return 1
            low, high = issuer["years"]
            return 0 if entry.active_in(low, high or 9999) else 2

        def best(issuers):  # years fit, named like our country ("United Kingdom", not "England"), most specific
            return sorted(issuers, key=lambda i: (fit(i), not i["named"], -i["level"]))

        own = best(exact.get(code, []))
        if own and fit(own[0]) < 2:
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

    def _from_search_hit(self, hit: dict, kind: ItemKind, **ids: str) -> ItemDetails:
        """An item known from a lookup (summary): its details are fetched only for its card, to save requests.
        `ids`: the catalogue number it was looked up by."""
        issuer = _display_issuer(hit)
        return ItemDetails(
            id=f"{ID_PREFIX}{hit['id']}", kind=self._kind_of(hit, kind), title=hit["title"],
            country=issuer, years=self._years(hit), catalog_ids=CatalogIds(numista=f"N#{hit['id']}", **ids),
            denomination=hit["title"], currency="", short_description="", obverse="", reverse="",
            image_urls=[url for url in (hit.get("obverse_thumbnail"), hit.get("reverse_thumbnail")) if url],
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


def _display_issuer(data: dict) -> str:
    """The issuer without the years Numista adds to it ("Zimbabwe (1980-...)" is the country's period, not the
    item's: shown next to an item's name it reads like the item's years)."""
    name = (data.get("issuer") or {}).get("name", "")
    return re.sub(r"\s*\([^()]*\d{4}[^()]*\)", "", name).strip() or name
