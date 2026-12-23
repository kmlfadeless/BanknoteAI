"""The four manually found cases, shared by tests/test_manual_regressions.py (offline, scripted readings) and
tests/live/test_manual_cases.py (live model, on demand): the customers' exact words and synthetic catalogs that
reproduce the conditions seen against Numista. Every title and design here is invented; none is catalog data.

- zero euro notes: Numista files them under the country they are about, as exonumia of the type "Zero-euro
  banknotes": the banknotes of that country, or of the whole catalog, do not include them;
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
BANKNOTES, SOUVENIRS, ZERO_EUROS, EXONUMIA = 12, 31, 32, 13  # invented ids: the adapter finds the types by name
OBJECT_TYPES = [{"id": 11, "name": "Coins"}, {"id": BANKNOTES, "name": "Banknotes"}, {"id": EXONUMIA, "name": "Exonumia"},
                {"id": SOUVENIRS, "name": "Souvenir banknotes", "parent": {"id": EXONUMIA}},
                {"id": ZERO_EUROS, "name": "Zero-euro banknotes", "parent": {"id": SOUVENIRS}}]


def zero_euro_hit(type_id: int, landmark: str, country: str, year: int = 2018) -> dict:
    """As Numista files them: exonumia of a type of their own, the issuer is the country the note is about."""
    return {"id": type_id, "title": f"0 Euro - {landmark}", "min_year": year, "max_year": year, "category": "exonumia",
            "object_type": {"id": ZERO_EUROS, "name": "Zero-euro banknotes"},
            "issuer": {"code": country.lower(), "name": country}}


ZERO_EURO_PAGE = [zero_euro_hit(3001, "Brandenburger Tor Berlin", "Germany"),
                  zero_euro_hit(3002, "Eiffel Tower Paris", "France"),
                  zero_euro_hit(3003, "Kyiv Pechersk Lavra", "Ukraine", 2019), zero_euro_hit(3004, "Colosseum Rome", "Italy"),
                  zero_euro_hit(3005, "Marienplatz", "Germany", 2020)]
UKRAINE_PAGE = [{"id": 4001, "title": "100 Hryven", "min_year": 2014, "max_year": 2014, "category": "banknote",
                 "issuer": {"code": "ukraine", "name": "Ukraine"}}]
# What the same words find outside the souvenir notes: another note with the gate, a medal, a token.
GATE_NOTE = {"id": 4002, "title": "5 Mark - Brandenburger Tor", "min_year": 1948, "max_year": 1948, "category": "banknote",
             "issuer": {"code": "germany", "name": "Germany"}}
OTHER_EXONUMIA = [{"id": 4003, "title": "Medal - 0 Euro anniversary", "min_year": 2015, "max_year": 2015,
                   "category": "exonumia", "issuer": {"code": "germany", "name": "Germany"}}]


class NumistaWithZeroEuro(FakeSession):
    """Numista as seen in the live evaluation: the banknotes hold no zero euro note at all; /types filters by object
    type (or category), issuer and title words (all of them). empty: it has no such note; typed False: its list of
    object types does not name them."""

    def __init__(self, empty: bool = False, typed: bool = True):
        super().__init__(search_results=[])
        self.empty, self.typed = empty, typed

    def get(self, url, params=None, timeout=None, allow_redirects=True):
        path, params = url.removeprefix("https://api.numista.com/v3"), dict(params or {})
        self.calls.append((path, params))
        if path == "/object_types":
            return FakeResponse(200, {"object_types": OBJECT_TYPES if self.typed else OBJECT_TYPES[:3]})
        if path == "/issuers":
            return FakeResponse(200, {"issuers": [{"code": name.lower(), "name": name, "level": 1}
                                                  for name in ("Ukraine", "Germany", "France", "Italy")]})
        if path == "/types":
            zero = [] if self.empty else ZERO_EURO_PAGE
            page = zero if params.get("object_type") == ZERO_EUROS \
                else [*zero, *OTHER_EXONUMIA] if params.get("category") == "exonumia" else [*UKRAINE_PAGE, GATE_NOTE]
            wanted = set(params.get("q", "").lower().split())
            found = [h for h in page if params.get("issuer") in (None, h["issuer"]["code"])
                     and wanted <= set(h["title"].lower().replace("-", " ").split())]
            return FakeResponse(200, {"count": len(found), "types": found})
        record = next(h for h in ZERO_EURO_PAGE if path == f"/types/{h['id']}")
        return FakeResponse(200, record | {"value": {"text": "0 Euro"}, "obverse": {"description": record["title"]}})

    def types_queries(self) -> list[dict]:
        return [p for path, p in self.calls if path == "/types"]


def zero_euro_numista(empty: bool = False, typed: bool = True) -> tuple[NumistaCatalog, NumistaWithZeroEuro]:
    session = NumistaWithZeroEuro(empty, typed)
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
