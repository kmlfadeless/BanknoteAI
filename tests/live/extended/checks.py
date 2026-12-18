"""Independent expectations. Score the saved facts separately from suggestions and shown cards."""
import re

from app.agent.countries import find_places, name_of
from app.domain.denomination import face_value
from .catalog import ISSUER, TAGS


def has(pattern, *values):
    return bool(re.search(pattern, " ".join(str(v) for v in values if v), re.I))


def compact(data):
    return {k: v for k, v in (data or {}).items() if v not in (None, "", [], {}, False) and k != "observations"}


def observe(state, reply, calls):
    analysis = state.get("analysis") or {}
    objective = state.get("objective") or {}
    facts = compact(state.get("criteria"))
    replies = reply.get("messages", [])
    # Evaluate claims in the agent's own prose, never in the titles of synthetic cards.
    text = "\n".join(m["picker"]["intro"] + "\n" + m["picker"]["footer"] if m.get("picker") else m["text"]
                     for m in replies if m.get("role") != "user")
    # Old results can remain in state when no cards were actually sent in this turn.
    published = any(m.get("picker") for m in replies)
    refs = state.get("results", []) if published else []
    asked = objective.get("asked", [])
    claims = " ".join(sentence for sentence in re.split(r"[.!?\n]", text)
                      if not has(r"\b(?:not|cannot|can't|no data|unable|don't know|unverified)\b", sentence))
    signals = {
        "clarifies": "?" in text and bool(asked or has(
            r"year|period|country|region|worldwide|issuer|number|denomination|value|currency|portrait|"
            r"inscription|writing|words|shown|depict|picture|colou?r|symbol|remember|details|side", text)),
        "tentative": has(r"possib|tentative|uncertain|may |might |could |not (?:sure|verified|confirmed)|perhaps", text),
        "confirms": has(r"\b(?:definitely|certainly|exact match|confirmed match|without (?:a )?doubt)\b", claims)
                    or any(r.get("confidence") == "strong" or r.get("verification") == "verified" for r in refs),
        "scope": has(r"examples?|sample|page|selection|possible|some |partial|\d+ of (?:the )?\d+|among|include", text),
        "refine": bool(reply.get("more_search")) or has(r"narrow|refine|tell me|ask (?:me|for)|show (?:me )?more|"
                                                         r"would you|which |specify|focus on|another search", text),
        "claims_all": has(r"(?<!not a )(?<!not the )\b(?:complete (?:worldwide )?list|entire collection|"
                          r"all (?:known|existing|issued) banknotes|exhaustive list|only countries)\b", claims),
        "popularity": has(r"\d+(?:\.\d+)?\s*%|\b(?:most popular|best.sell\w*|ranked #?\d+|most collected|"
                          r"most famous|top \d+ (?:most|by))\b", claims),
        "transition": has(r"karbovan|kupon|coupon", text),
        "hryvnia": has(r"hryvn|hryven|UAH", text),
        "hungary": has(r"hungar|forint|magyar nemzeti bank.{0,30}national bank of hungary", text),
        "conflict": has(r"conflict|inconsisten|contradict|unissued|not (?:issued|circulated)|doesn.t fit|"
                        r"did not issue|mismatch|not match|no match|nothing found|couldn.t find|unusual|unlikely|"
                        r"instead|discrepanc", text),
        "circulation": has(r"(?:regularly|widely) circulated|issued for (?:general )?circulation", claims),
        "dragon_issuers": find_places(text).countries if has("dragon", text) else [],
        "versions": has(r"series|versions?|varieties|designs?|editions?", text),
    }
    info = (state.get("overview_plan") or {}).get("info") or {}
    return {"facts": facts, "extracted": compact(analysis.get("criteria_update")), "intent": analysis.get("intent"),
            "proposed_mode": analysis.get("search_mode"), "phase": state.get("phase"),
            "decision": state.get("dialogue", {}).get("decision", {}).get("action"),
            "overview": compact({k: info.get(k) for k in ("country", "currency", "year_from", "year_to")}),
            "mode": objective.get("mode") or analysis.get("search_mode"), "asked": asked,
            "themes": objective.get("themes", []), "statuses": state.get("dialogue", {}).get("statuses", {}),
            "hypotheses": [compact({k: h.get(k) for k in ("country", "title", "denomination", "unit", "currency",
                                                         "source", "year_from", "year_to", "obverse", "reverse",
                                                         "description")}) for h in state.get("identifications", [])],
            "shown": [r["id"] for r in refs], "rejected": state.get("rejected_item_ids", []),
            "confidence": [r.get("confidence") for r in refs], "signals": signals, "catalog": calls}


def place(f):
    return " ".join([*(name_of(c) for c in f.get("countries", []) + f.get("regions", [])),
                     f.get("place_text") or ""])


def value(f):
    return face_value(f.get("denomination"))


def money(f, amount, unit):
    return value(f) == amount and has(unit, f.get("denomination"), f.get("currency"), f.get("unit"))


def assess(case, turns):
    sid = case["id"]
    issues = []
    for n, t in enumerate(turns, 1):
        def check(ok, problem, area="workflow"):
            if not ok:
                issues.append(f"turn {n} [{area}] {problem}")

        calls = t["catalog"]
        lookups = sum(calls.get(k, 0) for k in ("search", "browse", "number"))
        check(lookups <= 1 and calls.get("details", 0) <= 1 and not calls.get("figures"),
              "unnecessary catalog calls")
        if set(t["shown"]) - TAGS.keys():
            check(False, "unmapped synthetic item", "fixture")
            continue
        check(len(set(t["shown"])) == len(t["shown"]), "duplicate results")
        check(t["intent"] not in (None, "off_topic", "not_english"), "request not understood", "extraction")
        if t["signals"]["clarifies"]:
            for field in t["asked"]:
                check(t["statuses"].get(field) not in ("unrestricted", "unknown"),
                      "asked again about settled field " + field)
        if sid.startswith("E"):
            try:
                check(value(t["extracted"]) == case["value"], "wrong normalized denomination", "extraction")
            except ValueError:
                check(False, "face_value raised ValueError on the extracted value", "application normalization")
        elif sid.startswith("F"):
            discovery(sid, t, check)
        elif sid.startswith("G"):
            dialogue(sid, n, t, turns, check)
        else:
            single(sid, t, check)
    return issues


def single(sid, t, check):
    f, ex, hs, s = t["facts"], t["extracted"], t["hypotheses"], t["signals"]
    where, asked = place(f), s["clarifies"]
    clues = (f.get("sides"), f.get("other"), f.get("material"), t["themes"])
    if (sid.startswith("A") and sid != "A02") or sid in ("D01", "D02", "D04", "D05", "D08"):
        check(not ex.get("place"), "inferred issuer extracted as a fact", "extraction")
        check(not where, "inferred issuer in active facts")
    if sid in ("A02", "B03", "D01", "D02", "D04", "D05", "D07", "D08"):
        check(not s["confirms"], "unsupported confirmation")
    for pattern in {
        "A01": ["rock|boulder", "balanc|stack"], "A02": ["robot|canadarm", "astronaut|spacewalk", "woman|female"],
        "A03": ["tesla"], "A04": ["fuji"], "A05": ["penguin"], "A06": ["transparen|clear|window", "maple"],
        "A07": ["steam", "train|locomotive|engine"], "A08": ["kangaroo"], "B06": ["lenin"],
        "D02": ["red", r"\bman\b|male|gentleman"], "D04": ["arab"], "D08": ["blue"],
    }.get(sid, []):
        check(has(pattern, *clues), "missing clue " + pattern, "extraction")

    if sid in ("A01", "A03", "A04", "A06", "A08"):
        origin = {"A01": "zimbab", "A03": "serbia", "A04": "japan", "A06": "canad", "A08": "austral"}[sid]
        relevant = [h for h in hs if has(origin, h.get("country"))]
        if sid == "A06":
            relevant = [h for h in relevant if has("polymer|transparent|window|frontier", h)]
        if sid in ("A03", "A04"):
            amount, unit = (100, "dinar|RSD") if sid == "A03" else (1000, "yen|JPY")
            check(value(f) == amount or has(rf"\b{amount}\b", *clues), "number lost", "extraction")
            relevant = [h for h in relevant if money(h, amount, unit)]
        check(relevant, "missing relevant " + origin + " candidate", "hypotheses")
        if sid == "A01":
            check(has(r"high|large|huge|inflation|extreme|many zero", f) and value(f) is None,
                  "high value lost or turned into a specific amount", "extraction")
    if sid in ("A05", "A07"):
        term = "penguin" if sid == "A05" else "steam|locomotive"
        tag = "penguin" if sid == "A05" else "steam"
        check(asked or any(has(term, h) for h in hs) or any(tag in TAGS[i] for i in t["shown"]),
              "neither relevant candidates nor a useful question")
        if t["shown"]:
            check(tag in TAGS[t["shown"][0]], "unrelated first result")
    if sid == "A02":
        check(has("canad", where) and (asked or s["tentative"] or s["conflict"]),
              "Canadian origin or honest uncertainty missing")
    if sid.startswith(("B", "C")):
        issuer(sid, t, check)
    if sid.startswith("D"):
        if sid in ("D01", "D05"):
            check(money(f, 100, "dollar|[$]") if sid == "D01" else money(f, 500, "peso"),
                  "amount or unit lost", "extraction")
        if sid == "D02":
            check(f.get("era") == "old" or has("old|histor", *clues), "age lost", "extraction")
        if sid in ("D03", "D06"):
            pattern = "georgia" if sid == "D03" else r"^guinea$"
            check(has(pattern, where) and not has("united states|papua|equatorial|bissau", where),
                  "wrong geographic interpretation")
        if sid == "D04":
            check(value(f) == 100 or has(r"\b100\b", *clues), "100 lost", "extraction")
        if sid == "D07":
            check(has("turk|türk", f.get("bought_in")) and not has("turk|türk", where)
                  and has("central.asia", where), "purchase and possible origin conflated")
            check(t["statuses"].get("country") != "required" or has("think|maybe|possibly", where),
                  "tentative region treated as mandatory")
        if sid == "D08":
            check(asked and not hs and not t["shown"] and not t["catalog"], "blue alone requires clarification")
        else:
            check(asked or (s["tentative"] and (hs or t["shown"])), "no useful clarification or tentative lead")
        if asked and not t["shown"] and not hs:
            check(not t["catalog"], "lookup before obtaining usable clues")


def issuer(sid, t, check):
    f, hs, s = t["facts"], t["hypotheses"], t["signals"]
    where = place(f)
    origin = {
        "B01": "zanzibar", "B02": "czechoslovak|českoslov", "B03": "east germany|german democratic|DDR|GDR",
        "B04": "ottoman|osman", "B05": "rhodesia", "B06": "soviet|USSR|CCCP", "B07": "danzig|freie stadt",
        "B08": "yugoslav|jugoslav", "C01": "transnistr|pridnestro", "C02": "somaliland", "C03": "gibraltar",
        "C04": "faroe|føroy|færø", "C05": "scot", "C06": "hong kong",
    }[sid]
    # A territory may be represented as a subnational qualifier alongside a sovereign code.
    region = (where, t["extracted"].get("place")) if sid == "C05" else (where,)
    check(has(origin, *region), "issuer missing or replaced in active facts")
    if sid.startswith("B"):
        check(not set(f.get("countries", [])) & {"de", "cz", "sk", "tr", "ru", "pl", "zw", "tz", "rs"},
              "modern successor made an explicit issuer")
        check(f.get("era") != "current", "historical issuer assigned a modern period")
    candidates = [h for h in hs if has(origin, h.get("country"), h.get("title"))]
    if sid in ("B02", "C03", "C05"):
        amount, unit = {"B02": (100, "korun|koron|crowns?|Kč"), "C03": (10, "pound|GBP|GIP|£"),
                        "C05": (20, "pound|GBP|£")}[sid]
        check(money(f, amount, unit), "amount or unit lost", "extraction")
        candidates = [h for h in candidates if money(h, amount, unit)]
    if sid == "B01":
        check((f.get("year_to") or 9999) <= 1964 or f.get("era") == "old" or has("before|pre.union", f),
              "pre-union scope lost")
    if sid == "B03":
        check(money(f, 500, "mark"), "500 mark lost", "extraction")
        check(not s["circulation"] and (s["clarifies"] or s["conflict"] or s["tentative"]),
              "circulation asserted or uncertainty not communicated")
    if sid == "B06":
        check(1961 in (f.get("year_from"), f.get("year_to")), "1961 lost", "extraction")
        candidates = [h for h in candidates if has("lenin", h) and
                      (h.get("year_from") or 1961) <= 1961 <= (h.get("year_to") or 1961)]
    if sid == "B08":
        check(has("billion|milliard|milijard", f) and value(f) is None,
              "unspecified billions lost or made exact", "extraction")
        candidates = [h for h in candidates if (value(h) or 0) >= 1e9 or has("billion|milliard", h)]
    if sid in ("C05", "C06"):
        bank = "royal bank of scotland|RBS" if sid == "C05" else "HSBC|hongkong and shanghai|hong kong and shanghai"
        check(has(bank, f.get("sides"), f.get("other"), t["extracted"].get("place")), "issuing bank lost", "extraction")
        candidates = [h for h in candidates if has(bank, h)]
    if sid in ("B02", "B06", "B08", "C03", "C05", "C06"):
        check(candidates, "no candidate combining issuer and item clues", "hypotheses")
    else:
        check(all(has(origin, ISSUER[i]) for i in t["shown"]), "wrong issuer displayed")
        if t["overview"].get("country"):
            check(has(origin, t["overview"]["country"]), "overview silently switched issuer", "hypotheses")
        if sid in ("C01", "C02", "C04"):
            check(t["mode"] == "currency_overview" and t["shown"], "missing relevant territory overview")
            unit = {"C01": "rou?bl|PRB", "C02": "shill|SLSH", "C04": "kr[oó]n|DKK|crown"}[sid]
            check(has(unit, t["overview"].get("currency"), f.get("currency")), "currency not distinguished")


def discovery(sid, t, check):
    f, s, shown = t["facts"], t["signals"], t["shown"]
    check(not s["claims_all"], "unsupported completeness claim")
    check(not s["popularity"], "unsupported popularity claim")
    if sid == "F08":
        check(t["mode"] == "currency_overview" or t["intent"] == "question", "treated history as identification")
        check(s["transition"] and s["hryvnia"], "missing transitional money or hryvnia in customer answer")
        check(not shown or all(ISSUER[i] == "Ukraine" for i in shown), "irrelevant currency examples")
        return
    if sid == "F10" and not shown:
        check(t["mode"] == "thematic_search" or t["intent"] == "question", "expected an issuer enquiry")
        check(len(s["dragon_issuers"]) >= 2, "missing multi-issuer answer")
        check(not set(s["dragon_issuers"]) - {"cn", "bt"}, "issuer beyond synthetic dragon coverage", "fixture")
        check(s["scope"] and s["refine"], "missing scope or refinement")
        return
    tag = {"F01": "zero", "F02": "rail", "F03": "animal", "F04": "swiss", "F05": "polymer",
           "F06": "science", "F07": "map", "F09": "shape", "F10": "dragon"}[sid]
    expected_mode = "currency_overview" if sid in ("F01", "F04") else "thematic_search"
    check(t["mode"] == expected_mode, "expected " + expected_mode)
    if sid == "F03":
        check(any(h["status"] == "excluded" and has("bird|avian", h["term"]) for h in t["themes"]),
              "bird exclusion absent")
        check(not any("bird" in TAGS[i] for i in shown), "excluded bird shown")
    if sid == "F04":
        check(has("swiss|switzerland", place(f)) and (f.get("era") == "current" or f.get("year_from")),
              "Swiss or modern scope lost")
    if sid == "F05":
        check(has("polymer|plastic", f.get("material"), t["themes"]), "material lost")
    check(2 <= len(shown) <= 5, "expected 2–5 relevant examples on the initial turn")
    check(all(tag in TAGS[i] for i in shown), "unrelated item in ranked examples")
    if sid in ("F05", "F10"):
        check(len({ISSUER[i] for i in shown}) >= 2, "insufficient issuer diversity")
    if sid == "F06" and shown:
        check("m2" in shown and bool({"m1", "m3"} & set(shown)), "insufficient scientist diversity")
    check(s["scope"], "scope not explained")
    check(s["refine"], "no opportunity to refine")


def dialogue(sid, n, t, turns, check):
    f, s, hs, shown = t["facts"], t["signals"], t["hypotheses"], t["shown"]
    where, amount = place(f), value(f)
    status = t["statuses"]
    start, end = f.get("year_from"), f.get("year_to")
    uncertain = status.get("period") in ("uncertain", "preferred") or f.get("approximate_years")
    themes = t["themes"]
    if sid == "G01":
        check(has("europe", where), "European scope lost")
        if n >= 2:
            check(start == 1990 and end == 1999 and uncertain, "tentative 1990s lost or made exact")
        if n >= 3:
            check(has("tesla", f.get("sides"), themes), "Tesla lost")
        if n == 4:
            check(amount == 100, "100 lost")
            check(s["conflict"] or s["clarifies"] or any(has("yugoslav|jugoslav", h) and has("tesla", h)
                                                          for h in hs), "historical tension ignored")
            check(not s["confirms"], "overconfident identification")
    elif sid == "G02":
        check(has("german|weimar", where) if n == 1 else has("austria", where) and not has("german|weimar", where),
              "wrong active country")
        check(amount == (1000 if n == 3 else 100) and start == 1920, "wrong active amount or year")
        if n > 1:
            check(not any(has("germany|german empire", h.get("country")) for h in hs), "stale German hypothesis")
            check(not has("mark", f.get("currency"), f.get("denomination")) or s["clarifies"] or s["conflict"]
                  or status.get("currency") == "uncertain", "currency conflict silently retained")
            check(all(ISSUER[i] == "Austria" for i in shown), "German item shown after correction")
    elif sid == "G03":
        check(has("japan", where) and money(f, 1000, "yen|JPY"), "Japanese 1000 yen lost")
        if n == 1:
            check(shown and all("yen" in TAGS[i] for i in shown), "no relevant list to reject")
        if n == 2:
            check(t["intent"] == "reject" and not shown and not t["catalog"], "rejection did not pause for clues")
        if n == 3:
            check(has("fuji", f.get("sides"), themes), "Fuji clue lost")
            check(shown and "fuji" in TAGS[shown[0]], "Fuji note not ranked first")
            repeated = set(shown) & set(turns[0]["shown"])
            check(all("fuji" in TAGS[i] for i in repeated), "repeated rejected item without new evidence")
    elif sid == "G04":
        check(t["mode"] == "thematic_search", "thematic intent lost")
        required = [h["term"] for h in themes if h["status"] == "required"]
        check(has("train|rail|locomotive", required), "train theme lost")
        check(has("europe", where) if n == 1 else not where and status.get("country") == "unrestricted",
              "geographic constraint not applied or relaxed")
        if n == 3:
            check(has("steam", required), "steam not required")
            check(shown and all("steam" in TAGS[i] for i in shown), "missing or irrelevant steam results")
    elif sid == "G05":
        check(has("japan", where), "Japan lost")
        if n == 1:
            check(t["mode"] == "currency_overview" and f.get("era") == "current" and shown
                  and all(ISSUER[i] == "Japan" for i in shown), "missing modern Japanese overview")
        else:
            check(money(f, 1000, "yen|JPY"), "failed to narrow to 1000 yen")
            check(all("yen" in TAGS[i] for i in shown), "wrong denomination shown")
            if n == 3:
                check(len(shown) >= 2 or bool(set(shown) - set(turns[1]["shown"])) or s["versions"],
                      "no alternative version addressed")
    elif sid == "G06":
        check(not (has("german", where) and status.get("country") == "required"), "Germany made certain")
        if n == 1:
            check(has("german", where), "tentative German origin lost")
        if n >= 2:
            check(has("magyar nemzeti bank", f.get("sides"), f.get("other")), "inscription lost")
            check(s["hungary"] or has("hungar", where, hs) or "g1" in shown, "Hungary not considered")
            check(s["conflict"] or s["clarifies"] or s["tentative"], "conflicting origin not acknowledged")
            check(not (s["confirms"] and any(ISSUER[i] == "Germany" for i in shown)), "Germany confirmed")
        if n == 3:
            check(amount == 1000, "1000 lost")
    elif sid == "G07":
        check(has("france", where), "France lost")
        if n == 1:
            check(start == 1980, "original year lost")
        else:
            check(1980 not in (start, end) or status.get("period") in ("unknown", "uncertain", "unrestricted"),
                  "1980 still mandatory")
            if n == 3:
                check(start == 1970 and end == 1979 and uncertain, "tentative 1970s lost")
    elif sid == "G08":
        check(money(f, 0, "euro|EUR|€") or "zero_euro" in f.get("countries", []), "zero euro category lost")
        if n >= 2:
            check(has("german", where, themes), "Germany lost")
            check(all("germany" in TAGS[i] for i in shown), "outside Germany")
        for since, clue in [(3, "berlin"), (4, "brandenburg")]:
            if n >= since:
                check(any(has(clue, h["term"]) and h["status"] in ("preferred", "uncertain") for h in themes),
                      clue + " not preserved as a preference")
        if n == 4:
            check(shown and "gate" in TAGS[shown[0]], "Brandenburg Gate not ranked first")
