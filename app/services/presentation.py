"""What the customer sees after a lookup (plain code; no Flask, LangChain or HTTP).

Four sets are kept apart:
1. raw hits: everything the one catalog request returned (short-term memory only);
2. considered: hits ranked locally but not shown (no link to the customer's description or a hypothesis);
3. presented: a small, bounded list of candidates with honest statuses;
4. Found: what is saved for the customer (identification lists; thematic candidates only when the customer saves
   them), and separately what the customer confirmed ("This is mine").
A page of a country's notes is never presented as "matching" only because the country fits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.domain.objective import SearchMode
from app.domain.ranking import Code, Ranked

THEMATIC_MAX = 5  # a broad search shows a few ranked examples; "show the others" lists the rest
SUPPORT = (Code.VALUE_MATCH, Code.NUMBER_VERIFIED, Code.SIDE_FEATURE_MATCH, Code.THEME_VERIFIED)
EXCLUDING = (Code.COUNTRY_EXCLUDED, Code.THEME_EXCLUDED)


@dataclass
class Selection:
    presented: list[Ranked] = field(default_factory=list)
    considered: list[Ranked] = field(default_factory=list)  # may be shown on "show the others"
    ruled_out: int = 0  # excluded by the customer (a theme or country they ruled out): never shown
    contradicted: int = 0  # moved to considered: they contradict the customer's facts beside a clear match
    shared: dict[int, int] = field(default_factory=dict)  # hypothesis index -> how many presented records share it
    code: str = ""

    def to_dict(self) -> dict:
        return {"code": self.code, "presented": len(self.presented), "considered": len(self.considered),
                "ruled_out": self.ruled_out, **({"contradicted": self.contradicted} if self.contradicted else {}),
                "shared_hypotheses": {str(k): v for k, v in self.shared.items() if v > 1}}


def select(ranked: list[Ranked], links: dict[str, int | None], mode: SearchMode,
           own_number: set[str] | frozenset[str] = frozenset(), limit: int = 24,
           own_query: set[str] | frozenset[str] = frozenset()) -> Selection:
    """links: item id -> the hypothesis it was linked to when found (or None). own_number: the records a lookup
    of the customer's own catalogue number returned (always relevant). own_query: records the catalog returned for
    the customer's OWN words (a text search): relevant when identifying one item, not proof of a theme."""
    selection = Selection()
    # A text hit that contradicts the customer's facts (a 1 ruble coin for "1 kopeika") is a near miss: shown only
    # when no record fits without a contradiction, never next to one that does.
    clean = any(r.conflicts == 0 and not any(c in r.evidence for c in EXCLUDING) for r in ranked)
    for r in ranked:
        linked = links.get(r.item_id)
        if linked is None and r.hypothesis is not None and mode != SearchMode.THEMATIC_SEARCH:
            linked = r.hypothesis
        excluded = any(c in r.evidence for c in EXCLUDING)
        supported = any(c in r.evidence for c in SUPPORT)
        if mode == SearchMode.THEMATIC_SEARCH:
            show = not excluded and r.conflicts == 0 and (linked is not None or Code.THEME_VERIFIED in r.evidence)
        else:
            # A text hit for the customer's words is relevant, unless the defining feature they asked about (a
            # required theme) is not visible in it: then it is considered, not presented as a possible match.
            theme_ok = r.theme_status in ("not_required", "verified")
            show = not excluded and (r.item_id in own_number or linked is not None or supported
                                     or (r.item_id in own_query and theme_ok and (r.conflicts == 0 or not clean)))
        if excluded:
            selection.ruled_out += 1
            continue
        (selection.presented if show else selection.considered).append(r)
        if show:
            links[r.item_id] = linked
    if mode == SearchMode.IDENTIFICATION:
        _beside_a_clear_match(selection, links, own_number)
    if mode == SearchMode.THEMATIC_SEARCH:
        # Evidence decided what may be shown; among those, the hypothesis model's order (relevance, notability,
        # variety) decides which examples come first, before the cap. Items no hypothesis named come after them.
        # Never the face value: it says nothing about relevance here.
        selection.presented.sort(key=lambda r: links[r.item_id] if links.get(r.item_id) is not None else float("inf"))
    cap = THEMATIC_MAX if mode == SearchMode.THEMATIC_SEARCH else limit
    selection.considered += selection.presented[cap:]
    selection.presented = selection.presented[:cap]
    for r in selection.presented:
        index = links.get(r.item_id)
        if index is not None:
            selection.shared[index] = selection.shared.get(index, 0) + 1
    if not selection.presented:
        selection.code = "nothing_linked" if ranked else "empty"
    elif any(v > 1 for v in selection.shared.values()):
        selection.code = "shared_hypothesis"
    else:
        selection.code = "presented"
    return selection



def clear_match(r: Ranked) -> bool:
    """Every fact the customer gave fits, and our evidence verifies it (`ranking.rank`: strong and verified)."""
    return r.conflicts == 0 and r.confidence == "strong" and r.verification == "verified"


def _beside_a_clear_match(selection: Selection, links: dict[str, int | None],
                          own_number: set[str] | frozenset[str]) -> None:
    """One item identified: a record that contradicts one of the customer's facts is not presented next to a clear
    match for the same hypothesis (e.g. the 2013 issue the back showed is not listed with four issues of other
    years, all saved in Found). They stay considered ("Show the others"). Per hypothesis, so two items
    on two photos are judged apart; without a clear match nothing moves: near misses and several equally good
    records are honest alternatives. What the customer's own catalogue number returned (own_number) always stays."""
    clear = {links.get(r.item_id) for r in selection.presented if clear_match(r)}
    if not clear:
        return
    moved = [r for r in selection.presented if r.conflicts > 0 and links.get(r.item_id) in clear
             and r.item_id not in own_number]
    if moved:
        selection.presented = [r for r in selection.presented if r not in moved]
        selection.considered = moved + selection.considered
        selection.contradicted = len(moved)


def theme_line(statuses: list[str], themes: list[str]) -> str:
    """One honest sentence about the required theme(s), from the presented records' statuses."""
    if not themes:
        return ""
    what = " and ".join(themes)
    if statuses and all(s == "verified" for s in statuses):
        return f"The catalog descriptions show the {what}."
    if any(s == "reference" for s in statuses):
        return (f"Our sourced reference notes say this design shows the {what}; the catalog summaries have no design "
                f"descriptions, so I could not check it there. Open **More details** to see the catalog's own text.")
    if any(s == "hypothesis" for s in statuses):
        return (f"That these show the {what} is our AI's assumption: the catalog summaries have no design "
                f"descriptions, so it is **not verified**. Open **More details** to check the catalog's own text.")
    return (f"I could not verify the {what}: the catalog summaries have no design descriptions. Open **More details** "
            f"to check.")
