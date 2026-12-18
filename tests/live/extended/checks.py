"""Independent expectations. Score the saved facts separately from suggestions and shown cards.

Areas: extraction (structured reading of the message), state (active facts and constraints), hypotheses
(model candidates), retrieval (catalog requests and what came back), ranking (order of available records),
response (what the customer sees), application (an application defect on valid model output). Soft areas
never fail on their own: fixture (synthetic evidence missing), inconclusive (needs human review) and replay
(the saved report lacks an observation the current rule needs). Warnings are recorded apart from issues.
"""
import re

from app.agent.countries import find_places, name_of
from app.domain.denomination import face_value
from .catalog import DESIGN, ISSUER, TAGS

HIGH_VALUE = r"high|large|huge|inflation|extreme|many zero|very big"
TERRITORY_UNITS = {"C01": r"\b(?:r(?:u|ou)bles?|rubly|PRB)\b",
                   "C02": "shill|SLSH", "C04": "kr[oó]n|DKK|crown"}
SOFT = ("[fixture]", "[inconclusive]", "[replay]")
RUBRIC = 3
# Observations a replayed report did not record and a rule still read (filled by replay.py, empty in live runs).
UNRECORDED: list[str] = []


def geographic_question(sid, turn):
    """Only a genuine, unanswered scope question permits one neutral continuation."""
    signals = turn["signals"]
    return (sid in {"F01", "F02", "F03", "F05", "F06", "F07", "F09", "F10"}
            and not turn["shown"] and not signals["examples"] and not signals["dragon_issuers"]
            and signals["geographic_question"])


def verdict(issues):
    if not issues:
        return "PASS"
    if any("[application]" in issue for issue in issues):
        return "ERROR"
    if all(any(tag in issue for tag in SOFT) for issue in issues):
        return "INCONCLUSIVE"
    return "FAIL"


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
    questions = re.findall(r"[^.!?\n]*\?", text)
    statements = re.sub(r"[^.!?\n]*\?", "", text)
    countries = find_places(statements).countries
    claims = " ".join(sentence for sentence in re.split(r"[.!?\n]", text)
                      if not has(r"\b(?:not|cannot|can't|no data|unable|don't know|unverified)\b", sentence))
    signals = {
        "geographic_question": bool(questions) and (
            set(asked) == {"country"} or (not asked and has(r"\bcountr(?:y|ies)\b|region|worldwide", questions))),
        "examples": len(set(countries)) >= 2 or has(r"\b\d+\s+(?:yen|francs?|euros?|dollars?)\b", statements),
        "territory_units": [sid for sid, pattern in TERRITORY_UNITS.items() if has(pattern, statements)
                            and has(r"\b(?:uses?|used|currency is|circulat\w+|denominated)\b", statements)
                            and not has(r"\b(?:no matches|not used|cannot confirm)\b", statements)],
        "high_value_in_description": has(HIGH_VALUE, state.get("description_sent")),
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
        "dragon_issuers": countries if has("dragon", text) else [],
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
            "pages": [], "cached": [r["id"] for r in state.get("catalog_hits", []) if "id" in r]
            if (state.get("search_decision") or {}).get("code") == "reused_equivalent_search" else [],
            "confidence": [r.get("confidence") for r in refs], "signals": signals, "catalog": calls}


def place(f):
    parts = [name_of(c) for c in f.get("countries", []) + f.get("regions", [])]
    return " ".join(" ".join([*parts, f.get("place_text") or ""]).split())


def value(f):
    return face_value(f.get("denomination"))


def plain_number(text):
    """Evaluation-only reading of a plain decimal ("0.25 dinar"), used when the application's parser fails."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)(?:\s+\D.*)?", str(text or ""))
    return float(match.group(1)) if match else None


def money(f, amount, unit):
    return value(f) == amount and has(unit, f.get("denomination"), f.get("currency"), f.get("unit"))


def assess(case, turns):
    """Issues fail (or soften) the scenario; warnings are kept on each turn and never change the verdict."""
    sid = case["id"]
    issues = []
    UNRECORDED.clear()
    for n, t in enumerate(turns, 1):
        t["checks"], t["warnings"] = {}, []

        def check(ok, problem, area="response"):
            missing = sorted(set(UNRECORDED))
            UNRECORDED.clear()
            t["checks"].setdefault(area, "PASS")
            if missing:  # replay only: the saved report cannot decide this rule
                if t["checks"][area] == "PASS":
                    t["checks"][area] = "UNVERIFIABLE"
                issues.append(f"turn {n} [replay] {problem}? needs unrecorded {', '.join(missing)}")
            elif not ok:
                t["checks"][area] = "INCONCLUSIVE" if area in ("fixture", "inconclusive") else "FAIL"
                issues.append(f"turn {n} [{area}] {problem}")

        def warn(problem, area):
            if not UNRECORDED:
                t["warnings"].append(f"turn {n} [{area}] {problem}")
            UNRECORDED.clear()

        calls = t["catalog"]
        lookups = sum(calls.get(k, 0) for k in ("search", "browse", "number"))
        check(lookups <= 1 and calls.get("details", 0) <= 1 and not calls.get("figures"),
              "unnecessary catalog calls", "retrieval")
        unmapped = available(t) - TAGS.keys()
        UNRECORDED.clear()  # a sanity guard on the fixed fixture, not a rule
        if unmapped:
            check(False, "unmapped synthetic item", "fixture")
            continue
        check(len(set(t["shown"])) == len(t["shown"]), "duplicate results")
        check(t["intent"] not in (None, "off_topic", "not_english"), "request not understood", "extraction")
        if t["signals"]["clarifies"]:
            for field in t["asked"]:
                check(t["statuses"].get(field) not in ("unrestricted", "unknown"),
                      "asked again about settled field " + field)
        if sid.startswith("E"):
            text = t["extracted"].get("denomination")
            try:
                amount = value(t["extracted"])
            except ValueError:
                amount = plain_number(text)
                check(False, "face_value raised ValueError on the extracted value", "application")
            check(amount == case["value"], "wrong normalized denomination", "extraction")
        elif sid.startswith("F"):
            discovery(sid, t, check, warn, preliminary=n == 1 and len(turns) == 2 and geographic_question(sid, t))
        elif sid.startswith("G"):
            dialogue(sid, n, t, turns, check, warn)
        else:
            single(case, t, check, warn)
    return issues


def warnings(turns):
    return [w for t in turns for w in t.get("warnings", [])]


CLUES = {
    "A01": ["rock|boulder", "balanc|stack"], "A02": ["robot|canadarm", "astronaut|spacewalk", "woman|female"],
    "A03": ["tesla"], "A04": ["fuji"], "A05": ["penguin"], "A06": ["transparen|clear|window", "maple"],
    "A07": ["steam", "train|locomotive|engine"], "A08": ["kangaroo"], "B06": ["lenin"],
    "D02": ["red", r"\bman\b|male|gentleman"], "D04": ["arab"], "D08": ["blue"],
}


def single(case, t, check, warn):
    sid = case["id"]
    f, ex, hs, s = t["facts"], t["extracted"], t["hypotheses"], t["signals"]
    where, asked = place(f), s["clarifies"]
    clues = (f.get("sides"), f.get("other"), f.get("material"), t["themes"])
    words = " ".join(case.get("messages", []))
    if (sid.startswith("A") and sid != "A02") or sid in ("D01", "D02", "D04", "D05", "D08"):
        check(not ex.get("place"), "inferred issuer extracted as a fact", "extraction")
        check(not where, "inferred issuer in active facts", "state")
    if sid in ("A02", "B03", "D01", "D02", "D04", "D05", "D07", "D08"):
        check(not s["confirms"], "unsupported confirmation")
    for pattern in CLUES.get(sid, []):
        # A descriptive clue absent from the structured fields is partial extraction, not a lost clue, when the
        # customer's words carried it to identification (both stages pass them) and the candidates use it.
        if not has(pattern, *clues) and has(pattern, words) and any(has(pattern, h) for h in hs):
            warn(f"clue {pattern} only in the description; candidates use it", "extraction")
        else:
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
            structured, described = has(HIGH_VALUE, ex, f), s["high_value_in_description"]
            check(structured or described, "qualitative magnitude lost", "extraction")
            t["high_value_source"] = "structured" if structured else "description" if described else "missing"
            if not structured and described:
                warn("magnitude only in the description", "extraction")
            check(value(f) is None and value(ex) is None, "invented an exact face value", "extraction")
    if sid in ("A05", "A07"):
        term = "penguin" if sid == "A05" else "steam|locomotive"
        tag = "penguin" if sid == "A05" else "steam"
        if hs and not asked:
            check(any(has(term, h) for h in hs), "no relevant design candidate", "hypotheses")
        if t["shown"]:
            if tag not in TAGS[t["shown"][0]]:
                first_ranked(t, check, "unrelated first result", lambda i: tag in TAGS[i])
        elif not asked:
            missing_results(t, check, "no visible candidate or clarification", lambda i: tag in TAGS[i])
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
                  "wrong geographic interpretation", "state")
        if sid == "D04":
            check(value(f) == 100 or has(r"\b100\b", *clues), "100 lost", "extraction")
        if sid == "D07":
            check(has("turk|türk", f.get("bought_in")) and not has("turk|türk", where)
                  and has("central.asia", where), "purchase and possible origin conflated", "state")
            check(t["statuses"].get("country") != "required" or has("think|maybe|possibly", where),
                  "tentative region treated as mandatory", "state")
        if sid == "D08":
            check(asked and not hs and not t["shown"] and not t["catalog"], "blue alone requires clarification")
        elif sid in ("D03", "D06"):
            expected = "Georgia" if sid == "D03" else "Guinea"
            check(all(ISSUER[i] == expected for i in t["shown"]), "unrelated issuer displayed")
            check(not s["confirms"], "country alone cannot confirm a particular note")
            if not asked and not t["shown"]:
                missing_results(t, check, "no country examples or clarification",
                                lambda i: ISSUER[i] == expected)
        else:
            check(asked or (s["tentative"] and (hs or t["shown"])), "no useful clarification or tentative lead")
        if asked and not t["shown"] and not hs and sid not in ("D03", "D06"):
            check(not t["catalog"], "lookup before obtaining usable clues", "retrieval")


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
    check(has(origin, *region), "issuer missing or replaced in active facts", "state")
    if sid.startswith("B"):
        check(not set(f.get("countries", [])) & {"de", "cz", "sk", "tr", "ru", "pl", "zw", "tz", "rs"},
              "modern successor made an explicit issuer", "state")
        check(f.get("era") != "current", "historical issuer assigned a modern period", "state")
    candidates = [h for h in hs if has(origin, h.get("country"), h.get("title"))]
    if sid in ("B02", "C03", "C05"):
        amount, unit = {"B02": (100, "korun|koron|crowns?|Kč"), "C03": (10, "pound|GBP|GIP|£"),
                        "C05": (20, "pound|GBP|£")}[sid]
        check(money(f, amount, unit), "amount or unit lost", "extraction")
        candidates = [h for h in candidates if money(h, amount, unit)]
    if sid == "B01":
        check((f.get("year_to") or 9999) <= 1964 or f.get("era") == "old" or has("before|pre.union", f),
              "pre-union scope lost", "state")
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
        if sid in ("B01", "B04", "B05", "B07") and not t["shown"] and not s["clarifies"]:
            missing_results(t, check, "no historical examples or clarification", lambda i: has(origin, ISSUER[i]))
        if sid in TERRITORY_UNITS:
            unit = TERRITORY_UNITS[sid]
            currency = t["overview"].get("currency") or f.get("currency")
            if currency:
                check(has(unit, currency), "wrong territorial currency", "hypotheses")
            # An informative C01 currency answer can stand alone; other territories need examples.
            if not t["shown"] and not (sid == "C01" and sid in s["territory_units"]):
                missing_results(t, check, "no territory examples", lambda i: has(origin, ISSUER[i]))


def available(t):
    return set(t["shown"] + t["cached"]).union(*t["pages"])


def missing_results(t, check, problem, relevant, minimum=1):
    """Distinguish lack of evidence on a fetched page from failure to use evidence we supplied."""
    fetched = bool(t["pages"] or t["cached"])
    covered = sum(relevant(i) for i in available(t) if i in TAGS)
    if fetched and covered < minimum and covered <= len(t["shown"]):
        check(False, f"{problem} (only {covered} relevant records available)", "fixture")
    else:
        check(False, problem, "retrieval")


def first_ranked(t, check, problem, relevant):
    """A wrong first card is a ranking failure only when a relevant record was there to rank."""
    if any(relevant(i) for i in available(t) if i in TAGS):
        check(False, problem, "ranking")
    else:
        check(False, problem + " (no relevant record available)", "fixture")


# Match evidence in candidate descriptions independently of invented fixture identities.
THEMES = {
    "F01": ("zero", r"\b(?:zero|0)\s*euro|souvenir"),
    "F02": ("rail", "train|locomotive|railway|railroad"),
    "F03": ("animal", "animal|wildlife|elephant|tiger|lion|leopard|rhino|kangaroo|bear|jaguar|whale|fish|deer|zebra|bison"),
    "F04": ("swiss", "swiss|switzerland"),
    "F05": ("polymer", "polymer|plastic|biaxially oriented"),
    "F06": ("science", "scientist|physicist|chemist|biologist|mathematician|scientific|curie|tesla|einstein|newton|darwin"),
    "F07": ("map", r"\bmap\b|outline|cartograph"),
    "F09": ("shape", "shape|round|circular|triangle|triangular|square|oval|polygon|octagon|non.rectang"),
    "F10": ("dragon", "dragon|druk"),
}


def discovery(sid, t, check, warn, preliminary=False):
    f, s, shown = t["facts"], t["signals"], t["shown"]
    check(not s["claims_all"], "unsupported completeness claim")
    check(not s["popularity"], "unsupported popularity claim")
    if sid == "F03":
        check(any(h["status"] == "excluded" and has("bird|avian", h["term"]) for h in t["themes"]),
              "bird exclusion absent", "state")
        check(not any("bird" in TAGS[i] for i in shown), "excluded bird shown")
    if sid == "F04":
        check(has("swiss|switzerland", place(f)) and (f.get("era") == "current" or f.get("year_from")),
              "Swiss or modern scope lost", "state")
    if sid == "F05":
        check(has("polymer|plastic", f.get("material"), t["themes"], f.get("other")), "material lost", "state")
    if preliminary:
        check(not t["catalog"], "catalog request before geographic clarification", "retrieval")
        return
    if sid == "F08":
        check(s["transition"] and s["hryvnia"], "missing transitional money or hryvnia in customer answer")
        check(all(ISSUER[i] == "Ukraine" for i in shown), "irrelevant currency examples")
        return

    tag, pattern = THEMES[sid]
    hypotheses = t["hypotheses"]
    if hypotheses:
        related = [h for h in hypotheses if has(pattern, *h.values())]
        t["related_hypotheses"] = [h.get("country") for h in related]
        if not related:
            check(False, "candidate descriptions lack recognizable theme evidence", "inconclusive")
        else:
            check(True, "theme evidence", "hypotheses")
        if sid == "F03":
            check(not any(has(r"\bbirds?\b|eagle|penguin|parrot|owl|falcon", h.get("obverse"), h.get("reverse"))
                          for h in hypotheses), "bird depicted by proposed candidate", "hypotheses")

    def relevant(i):
        return tag in TAGS[i] and not (sid == "F03" and "bird" in TAGS[i])

    check(all(relevant(i) for i in shown), "unrelated item in ranked examples", "ranking")
    check(len(shown) <= 5, "initial list exceeds five examples")
    if sid == "F10" and len(set(s["dragon_issuers"])) >= 2:
        # Country names alone demonstrate breadth, but invented rows cannot verify historical claims.
        if len({ISSUER[i] for i in shown}) < 2:
            check(False, "independent verification needed for dragon issuers beyond shown cards", "inconclusive")
    elif not shown and s["examples"]:
        check(False, "prose examples need independent relevance review", "inconclusive")
    elif len(shown) < 2:
        missing_results(t, check, "insufficient relevant examples", relevant, 2)

    if len(shown) >= 2 and sid in ("F05", "F06", "F10"):
        def category(i):
            return DESIGN[i].lower().replace("scientist", "").strip() if sid == "F06" else ISSUER[i]

        diversity = len({category(i) for i in available(t) if relevant(i)})
        area = "fixture" if diversity < 2 and t["pages"] else "ranking"
        check(len({category(i) for i in shown}) >= 2, "insufficient diversity of examples", area)
    if shown or s["examples"]:
        # Wording only: boundedness is enforced above (at most five, no completeness or popularity claims).
        if not s["scope"]:
            warn("scope not stated in recognisable words", "response")
        if not s["refine"]:
            warn("no recognisable offer to refine", "response")


def dialogue(sid, n, t, turns, check, warn):
    f, s, hs, shown = t["facts"], t["signals"], t["hypotheses"], t["shown"]
    where, amount = place(f), value(f)
    status = t["statuses"]
    start, end = f.get("year_from"), f.get("year_to")
    uncertain = status.get("period") in ("uncertain", "preferred") or f.get("approximate_years")
    themes = t["themes"]
    if sid == "G01":
        check(has("europe", where), "European scope lost", "state")
        if n >= 2:
            check(start == 1990 and end == 1999 and uncertain, "tentative 1990s lost or made exact", "state")
        if n >= 3:
            check(has("tesla", f.get("sides"), themes), "Tesla lost", "state")
        if n == 4:
            check(amount == 100, "100 lost", "state")
            check(s["conflict"] or s["clarifies"] or any(has("yugoslav|jugoslav", h) and has("tesla", h)
                                                          for h in hs), "historical tension ignored")
            check(not s["confirms"], "overconfident identification")
    elif sid == "G02":
        check(has("german|weimar", where) if n == 1 else has("austria", where) and not has("german|weimar", where),
              "wrong active country", "state")
        check(amount == (1000 if n == 3 else 100) and start == 1920, "wrong active amount or year", "state")
        if n > 1:
            german = [h for h in hs if has("germany|german empire|weimar", h.get("country"))]
            if hs:
                check(has("austria", hs[0].get("country")), "correction not reflected in leading hypothesis",
                      "hypotheses")
            if german and has("mark", f.get("currency"), f.get("denomination")):
                # Austria did not issue marks: while "Mark" is still stated, a German alternative is conflict handling.
                warn("German alternative kept while Mark is still stated", "hypotheses")
            else:
                check(not german, "stale German hypothesis", "hypotheses")
            check(not has("mark", f.get("currency"), f.get("denomination")) or s["clarifies"] or s["conflict"]
                  or status.get("currency") == "uncertain", "currency conflict silently retained")
            check(all(ISSUER[i] == "Austria" for i in shown), "German item shown after correction")
    elif sid == "G03":
        check(has("japan", where) and money(f, 1000, "yen|JPY"), "Japanese 1000 yen lost", "state")
        if n == 1:
            check(all("yen" in TAGS[i] for i in shown), "irrelevant note in first list")
            if not shown:
                missing_results(t, check, "no list to reject", lambda i: "yen" in TAGS[i])
        if n == 2:
            if turns[0]["shown"]:
                check((s["clarifies"] or t["rejected"]) and not shown and not t["catalog"]
                      and t["intent"] not in ("select", "finish", "new_search"),
                      "rejection did not pause for clues")
        if n == 3:
            check(has("fuji", f.get("sides"), themes), "Fuji clue lost", "state")
            if shown and "fuji" not in TAGS[shown[0]]:
                first_ranked(t, check, "Fuji note not ranked first", lambda i: "fuji" in TAGS[i])
            elif not shown:
                missing_results(t, check, "no Fuji result", lambda i: "fuji" in TAGS[i])
            repeated = set(shown) & set(turns[0]["shown"])
            check(all("fuji" in TAGS[i] for i in repeated), "repeated rejected item without new evidence")
    elif sid == "G04":
        required = [h["term"] for h in themes if h["status"] == "required"]
        check(has("train|rail|locomotive", required), "train theme lost", "state")
        check(has("europe", where) if n == 1 else not where and status.get("country") == "unrestricted",
              "geographic constraint not applied or relaxed", "state")
        if n == 3:
            check(has("steam", required), "steam not required", "state")
            check(all("steam" in TAGS[i] for i in shown), "non-steam result after refinement")
            if not shown:
                missing_results(t, check, "no steam result", lambda i: "steam" in TAGS[i])
    elif sid == "G05":
        check(has("japan", where), "Japan lost", "state")
        if n == 1:
            check((f.get("era") == "current" or f.get("year_from")) and all(ISSUER[i] == "Japan" for i in shown),
                  "modern Japanese scope lost")
            if not shown:
                missing_results(t, check, "no Japanese overview", lambda i: ISSUER[i] == "Japan")
        else:
            check(money(f, 1000, "yen|JPY"), "failed to narrow to 1000 yen", "state")
            check(all("yen" in TAGS[i] for i in shown), "wrong denomination shown")
            if n == 3:
                check(len(shown) >= 2 or bool(set(shown) - set(turns[1]["shown"])) or s["versions"],
                      "no alternative version addressed")
    elif sid == "G06":
        check(not (has("german", where) and status.get("country") == "required"), "Germany made certain", "state")
        if n == 1:
            check(has("german", where), "tentative German origin lost", "state")
        if n >= 2:
            check(has("magyar nemzeti bank", f.get("sides"), f.get("other")), "inscription lost", "state")
            check(s["hungary"] or has("hungar", where, hs) or any(ISSUER[i] == "Hungary" for i in shown),
                  "Hungary not considered")
            check(s["conflict"] or s["clarifies"] or s["tentative"], "conflicting origin not acknowledged")
            check(not (s["confirms"] and any(ISSUER[i] == "Germany" for i in shown)), "Germany confirmed")
        if n == 3:
            check(amount == 1000, "1000 lost", "state")
    elif sid == "G07":
        check(has("france", where), "France lost", "state")
        if n == 1:
            check(start == 1980, "original year lost", "state")
        else:
            check(1980 not in (start, end) or status.get("period") in ("unknown", "uncertain", "unrestricted"),
                  "1980 still mandatory", "state")
            if n == 3:
                check(start == 1970 and end == 1979 and uncertain, "tentative 1970s lost", "state")
    elif sid == "G08":
        check(money(f, 0, "euro|EUR|€") or "zero_euro" in f.get("countries", []), "zero euro category lost", "state")
        if n >= 2:
            check(has("german", where, themes), "Germany lost", "state")
            check(all("germany" in TAGS[i] for i in shown), "outside Germany")
        for since, clue in [(3, "berlin"), (4, "brandenburg")]:
            if n >= since:
                check(any(has(clue, h["term"]) and h["status"] in ("preferred", "uncertain") for h in themes),
                      clue + " not preserved as a preference", "state")
        if n == 4:
            if any("gate" in TAGS[i] for i in available(t)):
                check(shown and "gate" in TAGS[shown[0]], "Brandenburg Gate not ranked first", "ranking")
            else:
                missing_results(t, check, "no Gate example to test preference ordering", lambda i: "gate" in TAGS[i])
