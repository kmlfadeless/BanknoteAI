"""The four manually found cases, shared by tests/test_manual_regressions.py (offline, scripted readings) and
tests/live/test_manual_cases.py (live model, on demand): the customers' exact words and synthetic catalogs that
reproduce the conditions seen against Numista. Every title and design here is invented; none is catalog data.

- zero euro notes: Numista has no issuer of that name, so they are found by a text search ("0 euro"); a country
  named with them ("about Ukraine") has an issuer of its own, whose page is NOT the zero euro notes;
- Belarus before the 2016 redenomination: the country's page whose titles do not use our model's word for the
  currency, and an uncertain single year whose exact year lists nothing;
- a Soviet 1 kopek coin of 1991 on a page of 1 ruble commemorative coins of the same year;
- Transnistria's plastic tokens next to its ordinary coins.
"""

from app.agent.numista import NumistaCatalog
from app.agent.schemas import CatalogIds, ItemDetails
from tests.test_behaviour import SyntheticCatalog
from tests.test_numista import FakeResponse, FakeSession

ZERO_EURO_GATE = "0 euro banknote with Brandenburger Tor (Brandenburger Gates)"
ZERO_EURO_UKRAINE = "Zero euro banknote about Ukraine"
BELARUS_BEFORE = "Official currency of Belarus before denomination (approximately before 2016)"
BELARUS_AROUND = "Official banknote of Belarus before denomination (approximately 2015)"
KOPEIKA = "1 kopeika, USSR, 1991"
TOKENS = "Transnistria, plastic tokens which served as coins"


# --- Zero euro notes through the real Numista adapter (a fake HTTP session: no network) -----------------------------
def zero_euro_hit(type_id: int, landmark: str, year: int = 2018) -> dict:
    return {"id": type_id, "title": f"0 Euro - {landmark}", "min_year": year, "max_year": year,
            "category": "banknote", "issuer": {"code": "zero-euro-souvenir", "name": "Zero euro souvenir notes"}}


ZERO_EURO_PAGE = [zero_euro_hit(3001, "Brandenburger Tor Berlin"), zero_euro_hit(3002, "Eiffel Tower Paris"),
                  zero_euro_hit(3003, "Kyiv Pechersk Lavra Ukraine", 2019), zero_euro_hit(3004, "Colosseum Rome")]
UKRAINE_PAGE = [{"id": 4001, "title": "100 Hryven", "min_year": 2014, "max_year": 2014, "category": "banknote",
                 "issuer": {"code": "ukraine", "name": "Ukraine"}}]


class NumistaWithoutZeroEuro(FakeSession):
    """Numista as seen in the logs: issuers for Ukraine and Germany, none for zero euro notes; /types answers a text
    search for "0 euro" with the souvenir notes (or nothing, `empty`) and an issuer page with that issuer's notes."""

    def __init__(self, empty: bool = False):
        super().__init__(search_results=[])
        self.empty = empty

    def get(self, url, params=None, timeout=None, allow_redirects=True):
        path, params = url.removeprefix("https://api.numista.com/v3"), dict(params or {})
        if path == "/issuers":
            self.calls.append((path, params))
            return FakeResponse(200, {"issuers": [{"code": "ukraine", "name": "Ukraine", "level": 1},
                                                  {"code": "germany", "name": "Germany", "level": 1}]})
        if path == "/types":
            self.calls.append((path, params))
            if "0 euro" in params.get("q", "").lower():
                found = [] if self.empty else ZERO_EURO_PAGE
            else:
                found = UKRAINE_PAGE if params.get("issuer") == "ukraine" else []
            return FakeResponse(200, {"count": len(found), "types": found})
        return super().get(url, params, timeout, allow_redirects)

    def types_queries(self) -> list[dict]:
        return [p for path, p in self.calls if path == "/types"]


def zero_euro_numista(empty: bool = False) -> tuple[NumistaCatalog, NumistaWithoutZeroEuro]:
    session = NumistaWithoutZeroEuro(empty)
    return NumistaCatalog("test-key", session=session), session


# --- The other three on a synthetic catalog ---------------------------------------------------------------------
def item(id_, kind, country, value, currency, years, title, material="paper", obverse="", reverse="") -> ItemDetails:
    return ItemDetails(id=id_, kind=kind, title=title, country=country, years=years, denomination=value,
                       currency=currency, catalog_ids=CatalogIds(numista=f"N#{id_}"), obverse=obverse,
                       reverse=reverse, short_description="synthetic", material=material, dimensions="")


# Belarus before the redenomination: titles say "Rubles" (the catalog's word), our model may call it "Rubel".
BELARUS_OLD = [item(f"bo-{v}-{y}", "banknote", "Belarus", str(v), "Rubles", str(y), f"{v} Rubles {y}")
               for v, y in ((50, 2000), (100, 2000), (1000, 2000), (5000, 2011), (10000, 2011), (200000, 2012))]
# The Soviet Union, 1991: one 1 kopek coin among fourteen 1 ruble commemoratives of the same year.
USSR_1991 = [item("su-1k", "coin", "Soviet Union", "1", "Kopek", "1991", "1 Kopek", material="brass"),
             *[item(f"su-1r-{n}", "coin", "Soviet Union", "1", "Ruble", "1991", f"1 Ruble - commemorative {n}",
                    material="copper-nickel") for n in range(1, 15)]]
# Transnistria: its plastic tokens (used as coins in 2014) next to ordinary coins.
TRANSNISTRIA = [item(f"pmr-t{v}", "coin", "Transnistria", str(v), "Rubles", "2014", f"{v} Rubles (plastic token)",
                     material="plastic") for v in (1, 3, 5, 10)] + \
               [item(f"pmr-c{v}", "coin", "Transnistria", str(v), "Kopecks", "2000-2005", f"{v} Kopecks",
                     material="aluminium") for v in (1, 5, 10, 25, 50)]


def manual_catalog() -> SyntheticCatalog:
    """Belarus, the Soviet Union and Transnistria; no zero euro notes at all."""
    return SyntheticCatalog(BELARUS_OLD + USSR_1991 + TRANSNISTRIA)
