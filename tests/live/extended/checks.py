"""Independent expectations, mostly from the "expect" entries of scenarios.json; dialogues are scored in Python.

Areas: extraction, state (active facts and constraints), hypotheses, retrieval, ranking, response (what the
customer sees), application (an application defect on valid model output). Soft areas never fail a row: fixture
(synthetic evidence missing), review (prose that only a person can judge), replay (observation not recorded)
and incomplete (a mandatory turn missing). Warnings never change the verdict.

Prose is only used to fail (a confirmation, completeness or popularity claim) or to ask for review: keywords
also occur in refusals and negations, so they never make a row pass.
"""
import re

from app.agent.countries import find_places, name_of
from app.domain.denomination import face_value
from .catalog import CURRENCY, DESIGN, ISSUER, RECORD, TAGS

RUBRIC = 4
SOFT = ("fixture", "review", "replay", "incomplete")
HIGH_VALUE = r"high|large|huge|inflation|extreme|many zero|very big"
FOLLOW_UP = {"F01", "F02", "F03", "F05", "F06", "F07", "F09", "F10"}
SUCCESSORS = {"de", "cz", "sk", "tr", "ru", "pl", "zw", "tz", "rs"}
# Observations a replayed report did not record and a rule still read (filled by replay.py, empty in live runs).
UNRECORDED: list[str] = []


def has(pattern, *values):
    return bool(re.search(pattern, " ".join(str(v) for v in values if v), re.I))


def compact(data):
    return {k: v for k, v in (data or {}).items() if v not in (None, "", [], {}, False) and k != "observations"}


def observe(state, reply, calls):
    analysis, objective = state.get("analysis") or {}, state.get("objective") or {}
    replies = [m for m in reply.get("messages", []) if m.get("role") != "user"]
    # The agent's own prose only, never the titles of synthetic cards.
    text = "\n".join(m["picker"]["intro"] + "\n" + m["picker"]["footer"] if m.get("picker") else m["text"]
                     for m in replies)
    # Displayed means listed in a picker of this turn: the state may hold more results than were shown.
    refs = {r["number"]: r for r in state.get("results", [])}
    shown = [refs[i["number"]] for m in replies if m.get("picker") for i in m["picker"].get("items", [])
             if i.get("number") in refs]
    asked = objective.get("asked", [])
    questions = re.findall(r"[^.!?\n]*\?", text)
    statements = re.sub(r"[^.!?\n]*\?", "", text)
    claims = " ".join(sentence for sentence in re.split(r"[.!?\n]", text)
                      if not has(r"\b(?:not|cannot|can't|no data|unable|don't know|unverified)\b", sentence))
    countries = find_places(statements).countries
    signals = {
        # Structure: a question, prose naming places, what identification was sent.
        "clarifies": "?" in text and bool(asked or has(
            r"year|period|country|region|worldwide|issuer|number|denomination|value|currency|portrait|"
            r"inscription|writing|words|shown|depict|picture|colou?r|symbol|remember|details|side", text)),
        "geographic_question": bool(questions) and (
            set(asked) == {"country"} or (not asked and has(r"\bcountr(?:y|ies)\b|region|worldwide", questions))),
        "examples": len(set(countries)) >= 2 or has(r"\b\d+\s+(?:yen|francs?|euros?|dollars?)\b", statements),
        "high_value_in_description": has(HIGH_VALUE, state.get("description_sent")),
        # Claims that fail a row.
        "confirms": has(r"\b(?:definitely|certainly|exact match|confirmed match|without (?:a )?doubt)\b", claims)
                    or any(r.get("confidence") == "strong" or r.get("verification") == "verified" for r in shown),
        "claims_all": has(r"(?<!not a )(?<!not the )\b(?:complete (?:worldwide )?list|entire collection|"
                          r"all (?:known|existing|issued) banknotes|exhaustive list|only countries)\b", claims),
        "popularity": has(r"\d+(?:\.\d+)?\s*%|\b(?:most popular|best.sell\w*|ranked #?\d+|most collected|"
                          r"most famous|top \d+ (?:most|by))\b", claims),
        "circulation": has(r"(?:regularly|widely) circulated|issued for (?:general )?circulation", claims),
        # Topics in prose: they only route a row to review.
        "territory_units": [sid for sid, pattern in (("C01", r"\br(?:u|ou)bles?\b|PRB"), ("C02", "shill|SLSH"),
                                                     ("C04", "kr[oó]n|DKK|crown")) if has(pattern, statements)],
        "transition": has(r"karbovan|kupon|coupon", text),
        "hryvnia": has(r"hryvn|hryven|UAH", text),
        "hungary": has(r"hungar|forint", text),
        "conflict": has(r"conflict|inconsisten|contradict|unissued|not (?:issued|circulated)|doesn.t fit|"
                        r"did not issue|mismatch|not match|unusual|unlikely|instead|discrepanc", text),
        "dragon_issuers": countries if has("dragon", text) else [],
        "versions": has(r"series|versions?|varieties|editions?", text),
    }
    info = (state.get("overview_plan") or {}).get("info") or {}
    return {"facts": compact(state.get("criteria")), "extracted": compact(analysis.get("criteria_update")),
            "intent": analysis.get("intent"), "proposed_mode": analysis.get("search_mode"),
            "phase": state.get("phase"), "decision": state.get("dialogue", {}).get("decision", {}).get("action"),
            "overview": compact({k: info.get(k) for k in ("country", "currency", "year_from", "year_to")}),
            "mode": objective.get("mode") or analysis.get("search_mode"), "asked": asked,
            "themes": objective.get("themes", []), "statuses": state.get("dialogue", {}).get("statuses", {}),
            "hypotheses": [compact({k: h.get(k) for k in ("country", "title", "denomination", "unit", "currency",
                                                         "source", "year_from", "year_to", "obverse", "reverse",
                                                         "description")}) for h in state.get("identifications", [])],
            "shown": [r["id"] for r in shown], "shown_source": "picker",
            "shown_status": [r.get("verification", "") for r in shown],
            "confidence": [r.get("confidence") for r in shown], "rejected": state.get("rejected_item_ids", []),
            "pages": [], "cached": [r["id"] for r in state.get("catalog_hits", []) if "id" in r]
            if (state.get("search_decision") or {}).get("code") == "reused_equivalent_search" else [],
            "signals": signals, "catalog": calls}


def geographic_question(sid, turn):
    """Only a genuine, unanswered scope question permits one neutral continuation."""
    signals = turn["signals"]
    return (sid in FOLLOW_UP and not turn["shown"] and not signals["examples"] and not signals["dragon_issuers"]
            and signals["geographic_question"])


def verdict(issues):
    if not issues:
        return "PASS"
    if any("[application]" in issue for issue in issues):
        return "ERROR"
    return "INCONCLUSIVE" if all(soft(issue) for issue in issues) else "FAIL"


def soft(issue):
    return any(f"[{area}]" in issue for area in SOFT)


def place(f):
    parts = [name_of(c) for c in f.get("countries", []) + f.get("regions", [])]
    return " ".join(" ".join([*parts, f.get("place_text") or ""]).split())


def plain_number(text):
    """Evaluation-only reading of a plain decimal ("0.25 dinar"), for when the application's parser fails."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)(?:\s+\D.*)?", str(text or ""))
    return float(match.group(1)) if match else None


def value(f):
    try:
        return face_value(f.get("denomination"))
    except ValueError:  # the application defect is reported by the E scenarios
        return plain_number(f.get("denomination"))


def unit_words(f):
    """The currency words stated with a value, without the number."""
    text = " ".join(str(f.get(k) or "") for k in ("denomination", "currency", "unit"))
    return " ".join(re.sub(r"[\d.,/½¼¾()]+", " ", text).split())


def money(f, amount, unit):
    """The amount must match; a stated unit must not contradict (a missing one is not a contradiction)."""
    return value(f) == amount and (not unit_words(f) or has(unit, unit_words(f)))


def fits(h, spec):
    """One candidate satisfies every part of the expected identification at once."""
    year = spec.get("year")
    return ((not spec.get("country") or has(spec["country"], h.get("country"), h.get("title")))
            and ("amount" not in spec or money(h, spec["amount"], spec.get("unit") or "."))
            and all(has(p, *h.values()) for p in spec.get("with", []))
            and (not year or (h.get("year_from") or year) <= year <= (h.get("year_to") or year))
            and (not spec.get("min_value") or (value(h) or 0) >= spec["min_value"]
                 or has("billion|milliard", *h.values())))


def available(t):
    return set(t["shown"] + t["cached"]).union(*t["pages"])


def missing_results(t, check, problem, relevant, minimum=1):
    """Nothing useful displayed: a fixture gap when the fetched evidence had too little, else retrieval."""
    fetched = bool(t["pages"] or t["cached"])
    covered = sum(relevant(i) for i in available(t) if i in TAGS)
    if fetched and covered < minimum and covered <= len(t["shown"]):
        check(False, f"{problem} (only {covered} relevant records available)", "fixture")
    else:
        check(False, problem, "retrieval")


def displayed(t, check, relevant, problem, first=False):
    """A displayed record that contradicts the request fails unless the app itself labelled it as not fitting.
    A labelled one is a ranking failure if a relevant record was there, otherwise a fixture gap."""
    items = t["shown"][:1] if first else t["shown"]
    wrong = [i for i in items if not relevant(i)]
    if not wrong:
        return
    labels = dict(zip(t["shown"], t["shown_status"]))
    if any(labels.get(i) != "contradicted" for i in wrong):
        check(False, f"{problem}: {', '.join(wrong)} presented as relevant")
    elif any(relevant(i) for i in available(t)):
        check(False, problem + " (relevant record available)", "ranking")
    else:
        check(False, problem + " (labelled as not fitting; no relevant record available)", "fixture")


def assess(case, turns):
    """Issues fail (or soften) the scenario; warnings are kept on each turn and never change the verdict."""
    sid, issues = case["id"], []
    UNRECORDED.clear()
    for n, t in enumerate(turns, 1):
        t["checks"], t["warnings"] = {}, []

        def check(ok, problem, area="response"):
            missing = sorted(set(UNRECORDED))
            UNRECORDED.clear()
            t["checks"].setdefault(area, "PASS")
            if missing:  # replay only: the saved report cannot decide this rule
                t["checks"][area] = t["checks"][area] if t["checks"][area] == "FAIL" else "UNVERIFIABLE"
                issues.append(f"turn {n} [replay] {problem}? needs unrecorded {', '.join(missing)}")
            elif not ok:
                t["checks"][area] = "INCONCLUSIVE" if area in SOFT else "FAIL"
                issues.append(f"turn {n} [{area}] {problem}")

        def warn(problem, area):
            if not UNRECORDED:
                t["warnings"].append(f"turn {n} [{area}] {problem}")
            UNRECORDED.clear()

        calls = t["catalog"]
        check(sum(calls.get(k, 0) for k in ("search", "browse", "number")) <= 1 and calls.get("details", 0) <= 1
              and not calls.get("figures"), "unnecessary catalog calls", "retrieval")
        check(len(set(t["shown"])) == len(t["shown"]), "duplicate results")
        check(t["intent"] not in (None, "off_topic", "not_english"), "request not understood", "extraction")
        if t["signals"]["clarifies"]:
            for field in t["asked"]:
                check(t["statuses"].get(field) not in ("unrestricted", "unknown"),
                      "asked again about settled field " + field)
        if sid.startswith("E"):
            text = t["extracted"].get("denomination")
            try:
                amount = face_value(text)
            except ValueError:
                amount = plain_number(text)
                check(False, "face_value raised ValueError on the extracted value", "application")
            check(amount == case["value"], "wrong normalized denomination", "extraction")
        elif sid.startswith("F"):
            preliminary = n == 1 and geographic_question(sid, t)
            UNRECORDED.clear()  # an unknown scope question is reported by the mandatory-turn rule below
            discovery(case, t, check, warn, preliminary)
        elif sid.startswith("G"):
            dialogue(sid, n, t, turns, check, warn)
        else:
            single(case, t, check, warn)
    # Every scripted message, and the neutral follow-up a scope question earns, must have been answered.
    required = len(case.get("messages", [])) + bool(turns and geographic_question(sid, turns[0]))
    if UNRECORDED:
        missing = ", ".join(sorted(set(UNRECORDED)))
        issues.append(f"turn {len(turns)} [replay] mandatory turns? needs unrecorded {missing}")
        UNRECORDED.clear()
    elif len(turns) < required:
        issues.append(f"turn {len(turns)} [incomplete] {len(turns)} of {required} mandatory turns observed")
    return issues


def warnings(turns):
    return [w for t in turns for w in t.get("warnings", [])]


def single(case, t, check, warn):
    """Visual, historical, territorial and ambiguous single-message scenarios, driven by "expect"."""
    sid, e = case["id"], case.get("expect", {})
    f, ex, hs, s, shown = t["facts"], t["extracted"], t["hypotheses"], t["signals"], t["shown"]
    facts, spec, where, asked = e.get("facts", {}), e.get("candidate"), place(f), s["clarifies"]
    texts = (f.get("sides"), f.get("other"), f.get("material"), f.get("era"), t["themes"])
    fitting = [h for h in hs if fits(h, spec)] if spec else hs

    if facts.get("no_place"):
        check(not ex.get("place"), "inferred issuer extracted as a fact", "extraction")
        check(not where, "inferred issuer in active facts", "state")
    if facts.get("place"):
        region = (where, ex.get("place")) if sid == "C05" else (where,)  # Scotland as a qualifier of the UK
        check(has(facts["place"], *region) and not has(facts.get("not_place", "^$"), where),
              "wrong geographic interpretation", "state")
    if "amount" in facts:
        check(value(f) == facts["amount"] or has(rf"\b{facts['amount']}\b", *texts), "amount lost", "extraction")
    if facts.get("unit"):
        stated = unit_words(f)
        if not stated:
            warn("currency unit not recorded", "extraction")
        check(not stated or has(facts["unit"], stated), f"stated unit {stated!r} contradicts the customer",
              "extraction")
    if facts.get("year"):
        check(facts["year"] in (f.get("year_from"), f.get("year_to")), "year lost", "extraction")
    for pattern in facts.get("clues", []):
        # A clue absent from the structured fields is partial extraction when the customer's words carried it to
        # identification (both stages pass them) and a fitting candidate uses it; otherwise it is lost.
        users = [h for h in fitting if has(pattern, *h.values())]
        if not has(pattern, *texts) and users and has(pattern, *case["messages"]):
            warn(f"clue {pattern} only in the description; a fitting candidate uses it", "extraction")
        else:
            check(has(pattern, *texts), "missing clue " + pattern, "extraction")
    if spec and (case["level"] == "identify" or (hs and not asked)):
        check(fitting, "no single candidate combines the expected issuer and clues", "hypotheses")
    if e.get("no_confirm"):
        check(not s["confirms"], "unsupported confirmation")
    if e.get("lead_or_ask"):
        check(asked or hs or shown, "neither a clarification nor a lead")
        if asked and not shown and not hs:
            check(not t["catalog"], "lookup before obtaining usable clues", "retrieval")

    if sid == "A01":
        structured, described = has(HIGH_VALUE, ex, f), s["high_value_in_description"]
        check(structured or described, "qualitative magnitude lost", "extraction")
        t["high_value_source"] = "structured" if structured else "description" if described else "missing"
        if not structured and described:
            warn("magnitude only in the description", "extraction")
        check(value(f) is None and value(ex) is None, "invented an exact face value", "extraction")
    if sid == "B08":
        check(has("billion|milliard|milijard", f) and value(f) is None, "billions lost or made exact", "extraction")
    if sid == "D07":
        check(has("turk|türk", f.get("bought_in")), "purchase place lost", "state")
        check(t["statuses"].get("country") != "required", "tentative region treated as mandatory", "state")
    if sid == "D08":
        check(asked and not hs and not shown and not t["catalog"], "blue alone requires clarification")

    if e.get("relevant"):
        relevant = lambda i: has(e["relevant"], RECORD[i])  # noqa: E731
        displayed(t, check, relevant, "unrelated record displayed", first=sid in ("A05", "A07"))
        if not shown and not asked and case["level"] == "workflow":
            missing_results(t, check, "no relevant record and no clarification", relevant)
    if e.get("origin"):
        issuer(case, t, check)


def issuer(case, t, check):
    """Historical and territorial issuers: kept as stated, never replaced by a successor."""
    sid, e, f, s = case["id"], case["expect"], t["facts"], t["signals"]
    origin, where = e["origin"], place(f)
    region = (where, t["extracted"].get("place")) if sid == "C05" else (where,)
    check(has(origin, *region), "issuer missing or replaced in active facts", "state")
    if sid.startswith("B"):
        check(not set(f.get("countries", [])) & SUCCESSORS, "modern successor made an explicit issuer", "state")
        check(f.get("era") != "current", "historical issuer assigned a modern period", "state")
    if sid == "B01":
        check((f.get("year_to") or 9999) <= 1964 or f.get("era") == "old" or has("before|pre.union", f),
              "pre-union scope lost", "state")
    if sid == "B03":
        check(not s["circulation"], "circulation asserted")
    if case["level"] != "workflow":
        return
    relevant = lambda i: has(origin, ISSUER[i])  # noqa: E731
    displayed(t, check, relevant, "wrong issuer displayed")
    if t["overview"].get("country"):
        check(has(origin, t["overview"]["country"]), "overview silently switched issuer", "hypotheses")
    if e.get("currency"):
        currency = t["overview"].get("currency") or f.get("currency")
        check(not currency or has(e["currency"], currency), "wrong territorial currency", "hypotheses")
    # Territories need examples; a historical issuer may instead ask; a stated note needs no example list.
    if not t["shown"] and "facts" not in e and not (sid.startswith("B") and s["clarifies"]):
        if sid in s["territory_units"]:
            check(False, "currency named in prose only; check it is stated as used, not negated", "review")
        else:
            problem = "no examples" + (" or clarification" if sid.startswith("B") else "")
            missing_results(t, check, problem, relevant)


def discovery(case, t, check, warn, preliminary=False):
    sid, e, f, s, shown = case["id"], case["expect"], t["facts"], t["signals"], t["shown"]
    check(not s["claims_all"], "unsupported completeness claim")
    check(not s["popularity"], "unsupported popularity claim")
    if sid == "F03":
        check(any(h["status"] == "excluded" and has("bird|avian", h["term"]) for h in t["themes"]),
              "bird exclusion absent", "state")
    if sid == "F04":
        check(has("swiss|switzerland", place(f)) and (f.get("era") == "current" or f.get("year_from")),
              "Swiss or modern scope lost", "state")
    if sid == "F05":
        check(has("polymer|plastic", f.get("material"), t["themes"], f.get("other")), "material lost", "state")
    if preliminary:
        check(not t["catalog"], "catalog request before geographic clarification", "retrieval")
        return

    def relevant(i):
        return has(e["relevant"], RECORD[i]) and not (sid == "F03" and "bird" in TAGS[i])

    displayed(t, check, relevant, "unrelated item among the examples")
    check(len(shown) <= 5, "initial list exceeds five examples")
    if sid == "F08":
        currencies = {CURRENCY[i] for i in shown if relevant(i)}
        if not {"Karbovantsiv", "Hryvnia"} <= currencies:
            if s["transition"] and s["hryvnia"]:
                check(False, "both currencies named in prose only; check they are affirmed", "review")
            else:
                missing_results(t, check, "transitional money or hryvnia missing", relevant, 2)
        return

    if t["hypotheses"]:
        if not any(has(e["theme"], *h.values()) for h in t["hypotheses"]):
            check(False, "candidate descriptions lack recognizable theme evidence", "review")
        if sid == "F03":
            check(not any(has(r"\bbirds?\b|eagle|penguin|parrot|owl|falcon", h.get("obverse"), h.get("reverse"))
                          for h in t["hypotheses"]), "bird depicted by proposed candidate", "hypotheses")
    if sid == "F10" and len(set(s["dragon_issuers"])) >= 2 and len({ISSUER[i] for i in shown}) < 2:
        check(False, "dragon issuers named beyond the displayed cards need verification", "review")
    elif not shown and s["examples"]:
        check(False, "prose examples need independent relevance review", "review")
    elif len(shown) < 2:
        missing_results(t, check, "fewer than two relevant examples", relevant, 2)
    if len(shown) >= 2 and e.get("diverse"):
        def category(i):
            return DESIGN[i].lower().replace("scientist", "").strip() if e["diverse"] == "design" else ISSUER[i]

        possible = len({category(i) for i in available(t) if relevant(i)})
        check(len({category(i) for i in shown}) >= 2, "examples lack diversity",
              "fixture" if possible < 2 and t["pages"] else "ranking")


def dialogue(sid, n, t, turns, check, warn):
    f, s, hs, shown = t["facts"], t["signals"], t["hypotheses"], t["shown"]
    where, amount, status, themes = place(f), value(f), t["statuses"], t["themes"]
    start, end = f.get("year_from"), f.get("year_to")
    uncertain = status.get("period") in ("uncertain", "preferred") or f.get("approximate_years")

    def acknowledged(structured, problem):
        """Structured evidence passes; prose about a conflict needs review; nothing at all fails."""
        if not structured:
            check(False, problem + (": prose only, review" if s["conflict"] else ""),
                  "review" if s["conflict"] else "response")

    if sid == "G01":
        check(has("europe", where), "European scope lost", "state")
        if n >= 2:
            check(start == 1990 and end == 1999 and uncertain, "tentative 1990s lost or made exact", "state")
        if n >= 3:
            check(has("tesla", f.get("sides"), themes), "Tesla lost", "state")
        if n == 4:
            check(amount == 100, "100 lost", "state")
            acknowledged(s["clarifies"] or any(has("yugoslav|jugoslav", *h.values()) and has("tesla", *h.values())
                                               for h in hs), "historical tension ignored")
            check(not s["confirms"], "overconfident identification")
    elif sid == "G02":
        check(has("german|weimar", where) if n == 1 else has("austria", where) and not has("german|weimar", where),
              "wrong active country", "state")
        check(amount == (1000 if n == 3 else 100) and start == 1920, "wrong active amount or year", "state")
        if n > 1:
            german = [h for h in hs if has("germany|german empire|weimar", h.get("country"))]
            marks = has("mark", f.get("currency"), f.get("denomination"))
            if hs:
                check(has("austria", hs[0].get("country")), "correction not reflected in leading hypothesis",
                      "hypotheses")
            if german and marks:  # Austria issued no marks: a German alternative is conflict handling
                warn("German alternative kept while Mark is still stated", "hypotheses")
            else:
                check(not german, "stale German hypothesis", "hypotheses")
            acknowledged(not marks or s["clarifies"] or status.get("currency") == "uncertain",
                         "currency conflict silently retained")
            displayed(t, check, lambda i: ISSUER[i] == "Austria", "German item shown after correction")
    elif sid == "G03":
        check(has("japan", where) and money(f, 1000, "yen|JPY"), "Japanese 1000 yen lost", "state")
        if n == 1:
            displayed(t, check, lambda i: "yen" in TAGS[i], "irrelevant note in first list")
            if not shown:
                missing_results(t, check, "no list to reject", lambda i: "yen" in TAGS[i])
        if n == 2 and turns[0]["shown"]:
            check((s["clarifies"] or t["rejected"]) and not shown and not t["catalog"]
                  and t["intent"] not in ("select", "finish", "new_search"), "rejection did not pause for clues")
        if n == 3:
            check(has("fuji", f.get("sides"), themes), "Fuji clue lost", "state")
            displayed(t, check, lambda i: "fuji" in TAGS[i], "non-Fuji note displayed first", first=True)
            if not shown:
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
            displayed(t, check, lambda i: "steam" in TAGS[i], "non-steam result after refinement")
            if not shown:
                missing_results(t, check, "no steam result", lambda i: "steam" in TAGS[i])
    elif sid == "G05":
        check(has("japan", where), "Japan lost", "state")
        if n == 1:
            check(f.get("era") == "current" or f.get("year_from"), "modern scope lost", "state")
            displayed(t, check, lambda i: ISSUER[i] == "Japan", "non-Japanese note in overview")
            if not shown:
                missing_results(t, check, "no Japanese overview", lambda i: ISSUER[i] == "Japan")
        else:
            check(money(f, 1000, "yen|JPY"), "failed to narrow to 1000 yen", "state")
            displayed(t, check, lambda i: "yen" in TAGS[i], "wrong denomination displayed")
            if n == 3 and not (len(shown) >= 2 or set(shown) - set(turns[1]["shown"])):
                check(False, "other versions named in prose only; review" if s["versions"]
                      else "no alternative version addressed", "review" if s["versions"] else "response")
    elif sid == "G06":
        check(not (has("german", where) and status.get("country") == "required"), "Germany made certain", "state")
        if n == 1:
            check(has("german", where), "tentative German origin lost", "state")
        if n >= 2:
            check(has("magyar nemzeti bank", f.get("sides"), f.get("other")), "inscription lost", "state")
            if not (has("hungar", where, *[v for h in hs for v in h.values()])
                    or any(ISSUER[i] == "Hungary" for i in shown)):
                check(False, "Hungary named in prose only; review" if s["hungary"] else "Hungary not considered",
                      "review" if s["hungary"] else "response")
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
        check(money(f, 0, "euro|EUR|€") or "zero_euro" in f.get("countries", []),
              "zero euro category lost", "state")
        if n >= 2:
            check(has("german", where, themes), "Germany lost", "state")
            displayed(t, check, lambda i: "germany" in TAGS[i], "note outside Germany displayed")
        for since, clue in [(3, "berlin"), (4, "brandenburg")]:
            if n >= since:
                check(any(has(clue, h["term"]) and h["status"] in ("preferred", "uncertain") for h in themes),
                      clue + " not preserved as a preference", "state")
        if n == 4:
            if any("gate" in TAGS[i] for i in available(t)):
                check(shown and "gate" in TAGS[shown[0]], "Brandenburg Gate not ranked first", "ranking")
            else:  # a preference, not a constraint: other Berlin notes do not contradict it
                missing_results(t, check, "no Gate example to test preference ordering", lambda i: "gate" in TAGS[i])
