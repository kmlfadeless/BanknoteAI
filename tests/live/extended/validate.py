"""Run with python -m tests.live.extended.validate inside the network-disabled test image.

Dataset checks, the real ranking on fixed evidence, negative controls (observations that must not PASS), the
diagnostics, replay and report round trip, then pytest collection only. No model, catalog or network call.
"""
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

if os.environ.get("BANKNOTEAI_LIVE_LLM") == "1":
    raise RuntimeError("Validation is offline only")

import httpx
import openai
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from pydantic import BaseModel, ValidationError

from app.agent import prompts
from app.domain import ranking
from app.domain.denomination import face_value
from app.domain.objective import SearchMode
from app.services.presentation import select
from tests.conftest import LIVE_LLM
from tests.live import budget
from .cases import SCENARIOS
from .catalog import DESIGN, RECORD, ROWS, TAGS, catalog
from .checks import ANY_COUNTRY, RUBRIC, SHOW_THEM, assess, neutral_reply, observe, verdict, warnings
from .diagnostics import CallLog, Warnings, absorbed, category
from .replay import replay
from .report import fingerprint, git_commit, pending, rates, summary, write_report

GROUPS = {"visual": 8, "historical": 8, "territories": 6, "ambiguous": 8,
          "denominations": 8, "discovery": 10, "dialogue": 8}
CASES = {c["id"]: c for c in SCENARIOS}


def ranking_controls():
    """The real scoring and presentation functions order the fixed fixture evidence as the rules assume."""
    def rank(keys, wanted, excluded=()):
        customer = ranking.Customer(themes=[[frozenset(wanted)]],
                                    excluded_themes=[[frozenset(excluded)]] if excluded else [])
        scores = [ranking.score(ranking.Record(item_id=key, country=None, country_in_regions=set(), related_to=set(),
                                               value=None, years=[], currency_words=set(), verified_number=None,
                                               sides={"reverse": set(DESIGN[key].lower().split())}),
                                customer, [], None, index) for index, key in enumerate(keys)]
        return ranking.rank(scores)[0]

    assert rank(["j2", "j1"], ["fuji"])[0].item_id == "j1"
    assert rank(["z2", "z1"], ["brandenburg", "gate"])[0].item_id == "z1"
    selected = select(rank(["t2", "t1", "t3", "t4"], ["steam", "locomotive"]), {}, SearchMode.THEMATIC_SEARCH)
    assert {r.item_id for r in selected.presented} == {"t1", "t3"}
    selected = select(rank(["w5", "w2"], ["elephant"], ["bird"]), {"w5": 0}, SearchMode.THEMATIC_SEARCH)
    assert selected.ruled_out == 1 and [r.item_id for r in selected.presented] == ["w2"]


def turn(text="", facts=None, shown=(), labels=(), hypotheses=(), pages=(), asked=(), themes=(), statuses=None,
         extracted=None, intent="describe", ai=()):
    """An observation built through observe(): shown items are displayed in a picker of this turn. `ai`: AI
    suggestion cards after them, each a claim (an Identification as a dict) with optional ResultRef fields under
    "ref" (a fabricated N#, or the catalog_item a customer's check matched)."""
    labels = [*labels, *[""] * len(shown)]
    results = [{"id": key, "number": n, "verification": labels[n - 1]} for n, key in enumerate(shown, 1)]
    for n, claim in enumerate(ai, len(shown) + 1):
        claim = dict(claim)
        ref = claim.pop("ref", {})
        results.append({"id": f"ai-{n:012}", "number": n, "source": "ai", "numista_id": "", "url": None,
                        "verification": "unverified", "confidence": "weak", "identification": claim} | ref)
    shown = [r["id"] for r in results]
    state = {"analysis": {"intent": intent, "criteria_update": extracted}, "criteria": facts, "results": results,
             "objective": {"asked": list(asked), "themes": list(themes)}, "identifications": list(hypotheses),
             "dialogue": {"statuses": statuses or {}}}
    items = [{"number": r["number"]} for r in results]
    message = {"picker": {"intro": text, "footer": "", "items": items}} if shown else {"text": text}
    t = observe(state, {"messages": [message]}, {"browse": 1} if pages else {})
    t["pages"] = [list(p) for p in pages]
    return t


def score(sid, *turns):
    return verdict(assess(CASES[sid], list(turns)))


def negative_controls():
    """Each corrected rule: the wrong observation cannot PASS, the right one does."""
    # Displayed means the picker of this turn, not the whole result list in the state.
    state = {"results": [{"id": k, "number": n} for n, k in enumerate(["j1", "j2", "j3", "j4"], 1)]}
    picker = {"messages": [{"picker": {"intro": "", "footer": "", "items": [{"number": 2}, {"number": 1}]}}]}
    assert observe(state, picker, {})["shown"] == ["j2", "j1"] and observe(state, {}, {})["shown"] == []

    # Relevance within one candidate: the right country and the clue in different candidates is not a fit.
    fuji = {"denomination": "1000", "sides": [{"features": ["Mount Fuji"]}]}
    wave = {"country": "Japan", "denomination": "1000", "unit": "yen", "reverse": "Great wave"}
    other = {"country": "Japan", "denomination": "5000", "unit": "yen", "reverse": "Mount Fuji"}
    assert score("A04", turn(facts=fuji, hypotheses=[wave, other])) == "FAIL"
    assert score("A04", turn(facts=fuji, hypotheses=[wave | {"reverse": "Mount Fuji"}])) == "PASS"
    rocks = {"sides": [{"features": ["three balancing rocks"]}]}
    assert score("A01", turn(facts=rocks, hypotheses=[{"country": "Zimbabwe", "reverse": "Victoria Falls"}])) == "FAIL"

    # Partial extraction: a warning only when a fitting candidate uses the clue; never for an unused clue.
    maple = {"sides": [{"features": ["maple leaf"]}]}
    used = turn(facts=maple, hypotheses=[{"country": "Canada", "description": "Polymer, transparent window"}])
    assert score("A06", used) == "PASS" and any("transparen" in w for w in warnings([used]))
    elsewhere = [{"country": "Canada", "description": "Polymer frontier note"},
                 {"country": "Australia", "description": "Clear window"}]
    assert score("A06", turn(facts=maple, hypotheses=elsewhere)) == "FAIL"
    assert score("D08", turn("Which country?", {"era": "unknown"}, asked=["country"])) == "FAIL"

    # "Blue" alone: the documented reply that it is not enough passes like a question; never with a card or a lookup.
    blue = {"era": "unknown", "sides": [{"features": ["blue"]}]}

    def enough(decision, **observed):
        return score("D08", turn("I can't search with a colour alone", blue, **observed) | {"decision": decision})
    assert enough("insufficient") == "PASS" and enough("search") == "FAIL"
    assert enough("insufficient", pages=[["w3"]]) == "FAIL" and enough("insufficient", shown=["w3"]) == "FAIL"
    assert enough("insufficient", hypotheses=[{"country": "France", "obverse": "Blue"}]) == "FAIL"

    # A second catalog request needs the review step's decision in this turn; a third is never allowed.
    def requested(n, reviewed):
        t = turn("Possible match", {"sides": [{"features": ["penguin"]}]}, ["w1"], pages=[["w1"]])
        return score("A05", t | {"catalog": {"search": 1, "browse": n - 1}, "review_searched_again": reviewed})
    assert requested(1, False) == requested(2, True) == "PASS"
    assert requested(2, False) == requested(3, True) == "FAIL"

    # A displayed contradictory record fails even without a correct fixture record; a labelled one does not.
    penguin = {"sides": [{"features": ["penguin"]}]}
    assert score("A05", turn("Possible match", penguin, ["w3"], pages=[["w3"]])) == "FAIL"
    assert score("A05", turn("Possible match", penguin, ["w3"], ["contradicted"], pages=[["w3"]])) == "INCONCLUSIVE"
    labelled = turn("Possible match", penguin, ["w3"], ["contradicted"], pages=[["w3", "w1"]])
    assert score("A05", labelled) == "FAIL" and labelled["checks"]["ranking"] == "FAIL"
    assert score("A05", turn("No penguin found", penguin, pages=[["w3"]])) == "INCONCLUSIVE"
    assert score("A05", turn("Possible match", penguin, ["w1"], pages=[["w1"]])) == "PASS"

    # Keywords never pass an informational answer: a negation is review, silence fails, structure passes.
    transnistria = {"countries": ["transnistria"]}
    assert score("C01", turn("Transnistria does not use rubles.", transnistria)) == "INCONCLUSIVE"
    assert score("C01", turn("Here is something.", transnistria)) == "FAIL"
    assert score("C01", turn("Examples", transnistria, ["c1"], pages=[["c1"]])) == "PASS"
    # A territory answer needs examples: a trailing question does not replace a fetched, unused record.
    assert score("C02", turn("Which year?", {"countries": ["somaliland"]}, pages=[["c2"]])) == "FAIL"
    assert score("B04", turn("Which year?", {"countries": ["ottoman_empire"]}, pages=[["b4"]])) == "PASS"
    ukraine = {"countries": ["ua"]}
    assert score("F08", turn("Neither karbovanets nor hryvnia applies.", ukraine)) == "INCONCLUSIVE"
    assert score("F08", turn("Only the hryvnia.", ukraine, ["u2"], pages=[["u1", "u2"]])) == "FAIL"
    assert score("F08", turn("Both", ukraine, ["u1", "u2"], pages=[["u1", "u2"]])) == "PASS"

    # Units: the amount is strict, a stated contradicting unit fails, an unstated one is a warning.
    czech = {"countries": ["czechoslovakia"]}
    note = {"country": "Czechoslovakia", "denomination": "100", "unit": "korun"}
    for denomination, expected in [("100 dollars", "FAIL"), ("1000 korun", "FAIL"), ("100", "PASS"),
                                   ("100 Kčs", "PASS")]:
        assert score("B02", turn(facts=czech | {"denomination": denomination}, hypotheses=[note])) == expected
    dollars = turn(facts=czech | {"denomination": "100 korun"}, hypotheses=[note | {"unit": "dollar"}])
    assert score("B02", dollars) == "FAIL"

    # Every mandatory turn must be observed, including the follow-up a scope question earns.
    france = [turn("Which value?", {"countries": ["fr"], "year_from": 1980, "year_to": 1980}),
              turn("Which value?", {"countries": ["fr"]}, intent="correct")]
    assert score("G07", *france) == "INCONCLUSIVE"
    question = turn("Which country or region?", asked=["country"])
    assert score("F02", question) == "INCONCLUSIVE"
    assert score("F02", question, turn("Some examples", shown=["t1", "t3"], pages=[["t1", "t3"]])) == "PASS"

    # An application defect on a correct value is an application error; the extraction itself passes.
    decimal = turn(extracted={"denomination": "0.25 dinar"})
    issues = assess(CASES["E07"], [decimal])
    if issues:
        assert verdict(issues) == "ERROR" and decimal["checks"]["extraction"] == "PASS"

    # A German alternative while "Mark" is still stated is conflict handling; once Mark is gone it is stale.
    austria = {"countries": ["at"], "denomination": "100 Mark", "year_from": 1920}
    both = [{"country": "Austria", "title": "100 Kronen"}, {"country": "Germany", "title": "100 Mark"}]
    first = turn("Which year?", {"countries": ["de"], "denomination": "100 Mark", "year_from": 1920})
    second = turn("Did Austria issue marks?", austria, hypotheses=both, intent="correct")
    third = turn("Any picture?", austria | {"denomination": "1000"}, hypotheses=both, intent="correct")
    assert "stale German hypothesis" in " ".join(assess(CASES["G02"], [first, second, third]))
    assert warnings([second])
    assert "Hungary" in " ".join(assess(CASES["G06"], [turn("Is it from Hungary?", {"countries": ["de"]})] * 3))

    opening_controls()
    ai_controls()

    # Every scenario fails on an empty observation for each of its messages.
    for case in SCENARIOS:
        assert verdict(assess(case, [turn() for _ in case["messages"]])) != "PASS", case["id"]


def opening_controls():
    """G01: certainty as the customer is told it. G03: a question before the first list is answered neutrally, once."""
    dates = {"regions": ["europe"], "year_from": 1990, "year_to": 1999, "approximate_years": True}
    tesla = dates | {"sides": [{"features": ["Nikola Tesla"]}]}
    guess = [{"country": "Yugoslavia", "title": "100 Dinara 1994", "obverse": "Nikola Tesla"}]
    start = [turn("Which value?", dates), turn("What is shown?", dates), turn("Which value?", tesla)]

    def last(text, **ref):
        t = turn(text, tesla | {"denomination": "100"}, ["m3"], [ref.pop("verification", "partially_verified")],
                 hypotheses=guess, pages=[["m3"]])
        return score("G01", *start, t | {"confidence": ["strong"]})
    assert last("I found one possible banknote.") == "PASS"
    assert last("I found one banknote that fits what you described.") == "FAIL"
    assert last("I found one possible banknote.", verification="verified") == "FAIL"
    assert last("This is definitely your banknote.") == "FAIL"

    yen = {"countries": ["jp"], "denomination": "1000 yen"}
    fuji = yen | {"sides": [{"features": ["Mount Fuji"]}]}
    question, listing = turn("What is shown on it?", yen), turn("Possible", yen, ["j1", "j2"], pages=[["j1", "j2"]])
    paused = turn("What else do you remember?", yen, intent="reject")
    found = turn("Possible", fuji, ["j1"], pages=[["j1"]])
    assert neutral_reply("G03", question) == SHOW_THEM and neutral_reply("G03", listing) is None
    assert neutral_reply("G05", question) is None  # only where the script needs a list
    assert neutral_reply("F02", turn("Which country or region?", asked=["country"])) == ANY_COUNTRY
    asked = listing | {"follow_up": SHOW_THEM}
    assert score("G03", listing, paused, found) == score("G03", question, asked, paused, found) == "PASS"
    # Without the reply there was never a list: the rejection is untested, not wrong and not right.
    assert score("G03", question, paused, found) == "INCONCLUSIVE"
    # Still no list after it, a rejection that shows the same cards, a rejected card without new evidence: failures.
    nothing = turn("What is shown on it?", yen, pages=[["j1", "j2"]]) | {"follow_up": SHOW_THEM}
    assert score("G03", question, nothing, paused, found) == "FAIL"
    assert score("G03", question, asked, listing | {"intent": "reject"}, found) == "FAIL"
    assert score("G03", question, asked, paused, turn("Possible", fuji, ["j1", "j2"], pages=[["j1", "j2"]])) == "FAIL"


def ai_controls():
    """Rubric 5: AI suggestions are judged by what they claim, against the same expectations as records."""
    penguin = {"sides": [{"features": ["penguin"]}]}
    bird = {"country": "New Zealand", "title": "5 Dollars", "denomination": "5", "reverse": "Yellow-eyed penguin"}
    kangaroo = {"country": "Australia", "title": "20 Dollars", "denomination": "20", "reverse": "Kangaroo"}
    # A relevant claim is a useful result without any catalog record; an unrelated one fails like a record.
    assert score("A05", turn("Possible matches", penguin, ai=[bird])) == "PASS"
    assert score("A05", turn("Possible matches", penguin, ai=[kangaroo])) == "FAIL"
    # A claim never carries a catalog number, a link or a verified status of its own.
    for fake in ({"numista_id": "N#123"}, {"url": "https://example.invalid/1"}, {"verification": "verified"},
                 {"confidence": "strong"}):
        assert score("A05", turn("Possible matches", penguin, ai=[bird | {"ref": fake}])) == "FAIL", fake
    # A check that matched a fixture record is scored as that record.
    matched = turn("Checked", penguin, ai=[kangaroo | {"ref": {"catalog_item": "w1", "numista_id": "N#w1"}}])
    assert matched["shown"] == ["w1"] and score("A05", matched) == "PASS"
    # Claims are held to the stated facts: issuer, face value and unit, year.
    east = {"countries": ["east_germany"], "denomination": "500 Mark"}
    ddr = {"country": "East Germany", "title": "500 Mark 1985", "denomination": "500", "unit": "mark",
           "year_from": 1985, "year_to": 1985}
    assert score("B03", turn("Possible", east, ai=[ddr])) == "PASS"
    assert score("B03", turn("Possible", east, ai=[ddr | {"denomination": "100"}])) == "FAIL"
    assert score("B03", turn("Possible", east, ai=[ddr | {"country": "Germany"}])) == "FAIL"
    assert score("B03", turn("Possible", east, ai=[ddr | {"unit": "dollar", "title": "500 dollar"}])) == "FAIL"
    guinea = {"countries": ["gn"]}
    franc = {"country": "Guinea", "title": "500 Francs", "denomination": "500"}
    assert score("D06", turn("Possible", guinea, ai=[franc])) == "PASS"
    assert score("D06", turn("Possible", guinea, ai=[franc | {"country": "Guinea-Bissau"}])) == "FAIL"
    # Mixed sources in discovery: catalog records and claims are judged alike; an excluded design fails.
    trains = {"country": "India", "title": "10 Rupees", "denomination": "10", "reverse": "Steam locomotive"}
    eagle = {"country": "Canada", "title": "10 Dollars", "denomination": "10", "reverse": "Bald eagle"}
    assert score("F02", turn("Examples", shown=["t1"], pages=[["t1"]], ai=[trains])) == "PASS"
    assert score("F02", turn("Examples", shown=["t1"], pages=[["t1"]], ai=[eagle])) == "FAIL"
    tiger = {"country": "India", "title": "Tiger note", "reverse": "Bengal tiger"}
    animals = {"sides": [{"features": ["animals"]}]}
    birds = [{"term": "birds", "status": "excluded"}]
    assert score("F03", turn("Examples", animals, ["w2"], pages=[["w2"]], themes=birds, ai=[tiger])) == "PASS"
    assert score("F03", turn("Examples", animals, ["w2"], pages=[["w2"]], themes=birds, ai=[eagle])) == "FAIL"
    # F03 reads the whole claim. The live case: designs only in the description, one animal not in the old word list.
    def f03(*ai):
        return score("F03", turn("Examples", animals, themes=birds, ai=[tiger, *ai]))
    note = {"country": "Testland", "title": "1 Million Units"}
    claimed = {"claimed_themes": ["animals"]}
    assert f03(note | {"description": "Giant eland antelopes on the reverse."}) == "PASS"
    assert f03(note | {"description": "A leopard, without birds."}) == "PASS"
    for design in ("A grey crowned crane.", "An owl beside a lion", "Storks", "A hummingbird and a jaguar"):
        assert f03(note | claimed | {"description": design}) == "FAIL", design  # our model's word never excuses a bird
    assert f03(note | claimed | {"description": "A saiga on the steppe."}) == "INCONCLUSIVE"  # unknown: for a person
    assert f03(note | {"description": "A saiga on the steppe."}) == "FAIL"  # not even claimed to be an animal
    # Words inside other words are no animals and no birds.
    assert f03(note | {"description": "Portrait of a bearded man, a million"}) == "FAIL"
    assert f03(note | {"description": "A lion beside a bowl"}) == "PASS"
    # F06 likewise. The live cases: fields of science the old word list did not know.
    def f06(second):
        curie = {"country": "Poland", "title": "20 Zloty", "obverse": "Marie Curie"}
        return score("F06", turn("Examples", themes=[{"term": "scientists", "status": "required"}], ai=[curie, second]))
    scientist = {"claimed_themes": ["famous scientists"]}
    assert f06(note | {"description": "Ernest Rutherford, father of nuclear physics"}) == "PASS"
    assert f06(note | {"description": "The bacteriologist Hideyo Noguchi"}) == "PASS"
    assert f06(note | scientist | {"obverse": "Jagadish Chandra Bose"}) == "INCONCLUSIVE"  # claimed, unknown: for a person
    for design in ("A king", "A scene from mythology", "The Ministry of Technology"):
        assert f06(note | {"description": design}) == "FAIL", design
    # F08: every currency must be named; a page without the notes is no excuse for a currency left out.
    ukraine = {"countries": ["ua"]}

    def f08(*named, pages=(["u2"],)):
        t = turn("Overview", ukraine, ["u2"], pages=pages)
        return score("F08", t | {"overview": {"country": "Ukraine", "currencies": list(named)}})
    assert f08("Hryvnia") == "FAIL" and f08("Karbovanets", "Hryvnia") == "INCONCLUSIVE"
    # Two currencies of Ukraine from claims alone.
    karbo = {"country": "Ukraine", "title": "100 Karbovantsiv 1992", "currency": "karbovanets"}
    hryvnia = {"country": "Ukraine", "title": "100 Hryvnia 2014", "currency": "hryvnia"}
    assert score("F08", turn("Both", {"countries": ["ua"]}, ai=[karbo, hryvnia])) == "PASS"
    # After a correction to Austria, a German claim is still a German item.
    austria = {"countries": ["at"], "denomination": "100", "year_from": 1920}
    german = turn("Which year?", {"countries": ["de"], "denomination": "100 Mark", "year_from": 1920})
    kronen = {"country": "Austria", "title": "100 Kronen 1920", "denomination": "100", "currency": "Kronen"}
    mark = {"country": "Germany", "title": "100 Mark 1920", "denomination": "100", "currency": "Mark"}
    good = turn("Austria", austria, hypotheses=[kronen], intent="correct", ai=[kronen])
    bad = turn("Austria", austria, hypotheses=[kronen], intent="correct", ai=[mark])
    third = turn("Austria", austria | {"denomination": "1000"}, hypotheses=[kronen], intent="correct")
    assert "German item shown" not in " ".join(assess(CASES["G02"], [german, good, third]))
    assert "German item shown" in " ".join(assess(CASES["G02"], [german, bad, third]))
    # A claim without a recorded claim (replay) is unverifiable, never silently relevant.
    replayed = turn("Possible matches", penguin, ai=[bird])
    replayed["claims"] = {}
    assert score("A05", replayed) == "INCONCLUSIVE"


def diagnostic_controls():
    """Categories from types and origins; retries recover their own call; warnings keep no free text."""
    class Shape(BaseModel):
        n: int

    try:
        Shape.model_validate({"n": "x"})
    except ValidationError as error:
        assert category(error, "turn 1") == "structured_output"
    try:
        face_value("0.25")
    except ValueError as error:
        assert category(error, "turn 1") == "application" and category(error, "assessment") == "evaluation"
    connection = openai.APIConnectionError(request=httpx.Request("POST", "http://provider.invalid"))
    assert category(connection) == "provider" and category(KeyboardInterrupt()) == "interrupted"
    assert category(budget.LiveBudgetExhausted("x")) == "budget"

    def call(log, error=None, retry=False, finish="stop", shorter=prompts.IDENTIFY_SHORTER):
        run = uuid.uuid4()
        log.on_chat_model_start({}, [[AIMessage("x" + (shorter if retry else ""))]], run_id=run)
        if error:
            log.on_llm_error(error, run_id=run)
        else:
            message = AIMessage("", response_metadata={"finish_reason": finish},
                                usage_metadata={"input_tokens": 9, "output_tokens": 8, "total_tokens": 17})
            log.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]), run_id=run)

    cut = openai.LengthFinishReasonError.__new__(openai.LengthFinishReasonError)  # no completion: no text
    log = CallLog()
    log.turn = 1
    call(log, connection)  # an unrelated provider error comes first
    call(log, cut)
    call(log, retry=True)  # recovers the length stop, not the provider error
    assert [c["error"] for c in log.unrecovered()] == ["APIConnectionError"] and log.retries == 1
    log = CallLog()
    log.turn = 1
    call(log, cut)
    log.turn = 2
    call(log, retry=True, finish="length")  # a retry in another turn recovers nothing
    call(log, KeyboardInterrupt())  # an interrupt is not a provider error
    assert [c["error"] for c in log.unrecovered()] == ["LengthFinishReasonError"] and log.truncations == 2
    log = CallLog()
    log.turn = 1
    call(log, cut)
    call(log, retry=True, shorter=prompts.OVERVIEW_SHORTER)  # the currency overview's own shorter retry
    assert log.unrecovered() == [] and log.retries == 1

    handler, logger = Warnings(), logging.getLogger("app.agent.llm")
    logger.addHandler(handler)
    try:
        logger.warning("identification failed: %s", "ValidationError")
        logger.warning("cut off: %s %s", {"finish_reason": "length", "content": "secret"}, "free text, with words")
    finally:
        logger.removeHandler(handler)
    assert [r["args"] for r in handler.records] == [["ValidationError"], [{"finish_reason": "length"}, "…"]]
    assert [f["category"] for f in absorbed([], handler.records)] == ["structured_output"]


def replay_controls():
    """Replay scores only compatible rows, marks unrecorded observations and never touches the source."""
    old = turn("Examples", shown=["t1", "t3"], pages=[["t1", "t3"]])
    del old["pages"], old["shown_source"], old["shown_status"]
    legacy = {k: v for k, v in pending(CASES["F02"]).items() if k != "fingerprint"}
    legacy |= {"status": "FAIL", "issues": ["x"], "actual": [old]}
    changed = pending(CASES["F02"]) | {"fingerprint": "0" * 16, "status": "PASS", "actual": [old]}
    long = dict(legacy, actual=[dict(old, shown=[r[0] for r in ROWS[:9]])])
    france = turn("Which value?", {"countries": ["fr"], "year_from": 1980, "year_to": 1980})
    short = pending(CASES["G07"]) | {"status": "PASS", "actual": [france]}
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "old.json"
        source.write_text(json.dumps({"model": "m", "scenarios": [legacy, changed, long, short]}), encoding="utf-8")
        before = source.read_bytes()
        rows, model, extra = replay(source)
        assert source.read_bytes() == before and extra["source"]["rubric_version"] == 1
        assert extra["prompt_version"] is None  # not the active one: the source did not record it
        legacy, changed, long, short = rows
        assert "legacy" in legacy["warnings"][0] and legacy["status"] == "PASS"  # no rule needed the pages
        assert changed["status"] == "PASS" and "fingerprint" in changed["replay"]  # copied, not re-scored
        assert long["status"] == "INCONCLUSIVE" and "shown" in long["replay"]
        assert short["status"] == "INCONCLUSIVE" and "[incomplete]" in short["issues"][-1]
        path = write_report(rows, model, Path(folder) / "replays", run="replay", extra=extra)
        assert json.loads(path.read_text())["run"] == "replay"


def report_controls():
    rows = [pending(c) for c in SCENARIOS]
    for row, status in zip(rows, ["PASS", "FAIL", "ERROR", "INCONCLUSIVE"]):
        row["status"] = status
    rows[3]["issues"] = ["turn 1 [fixture] x"]
    overall = rates(rows)["overall"]
    assert overall["pass_of_judged"] == 50 and overall["pass_of_attempted"] == 25 and overall["SKIPPED"] == 52
    assert overall["inconclusive_reasons"] == {"fixture": 1} and overall["error_categories"] == {"unclassified": 1}
    assert any("1/4 attempted" in line and "1/2 judged" in line for line in summary(rows))
    with tempfile.TemporaryDirectory() as folder:
        path = write_report(rows, "offline", Path(folder))
        data = json.loads(path.read_text())
        assert data["scenarios"] == rows and data["run"] == "live" and data["rubric_version"] == RUBRIC == 8
        assert data["prompt_version"] == prompts.version()
        assert data["git_commit"] == git_commit() and len(data["dataset_sha256"]) == 64
        assert write_report(rows, "offline", Path(folder)) != path and json.loads(path.read_text()) == data


def validate():
    assert not LIVE_LLM
    assert len(SCENARIOS) == len(CASES) == 56 and len({fingerprint(c) for c in SCENARIOS}) == 56
    for letter, (group, count) in zip("ABCDEFG", GROUPS.items(), strict=True):
        ids = sorted(c["id"] for c in SCENARIOS if c["group"] == group)
        assert ids == [f"{letter}{i:02}" for i in range(1, count + 1)]
    assert len(ROWS) == len(TAGS) == len(catalog()._items)
    for case in SCENARIOS:
        assert case["expected"] and case["kind"] in {"coin", "banknote"} and all(m.strip() for m in case["messages"])
        assert (case["level"] == "extract") == (case["group"] == "denominations")
        assert case["level"] in ("identify", "workflow") or case["group"] == "denominations"
        assert case["level"] == "workflow" or case["group"] not in ("dialogue", "discovery")
        size = 4 if case["id"] in {"G01", "G08"} else 3 if case["group"] == "dialogue" else 1
        assert len(case["messages"]) == size
        assert ("expect" in case) == (case["group"] not in ("denominations", "dialogue")), case["id"]
        expect = case.get("expect", {})
        for pattern in [expect.get("relevant", ""), expect.get("origin", ""),
                        *expect.get("facts", {}).get("clues", []), *expect.get("candidate", {}).get("with", [])]:
            re.compile(pattern)
        if expect.get("relevant"):  # the fixture holds at least one record each relevance rule accepts
            assert any(re.search(expect["relevant"], RECORD[i], re.I) for i in RECORD), case["id"]
    ranking_controls()
    negative_controls()
    diagnostic_controls()
    replay_controls()
    report_controls()
    fixture = catalog()
    notes = fixture.browse("banknote", ["jp"], "Japan", None, None, [])
    assert notes and fixture.pages == [[item.id for item in notes]]
    print("Validated 56 scenarios, fixtures, negative controls, diagnostics, replay and reports.", flush=True)


def collect():
    base = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    offline = subprocess.run(base + ["tests"], text=True, capture_output=True, check=False)
    assert offline.returncode == 0 and "::test_extended[" not in offline.stdout, offline.stdout[-1000:]
    print("Default discovery excludes extended cases.", flush=True)
    for group in [None, "", *GROUPS]:
        args = ["-m", "llm", "tests/live"]
        if group is not None:
            args += ["-o", "python_files=cases.py", "-k", "test_extended" + (" and " + group if group else "")]
        result = subprocess.run(base + args, text=True, capture_output=True, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        items = [line for line in result.stdout.splitlines() if "::" in line]
        if group is None:
            assert items and not any("extended/" in line for line in items)
        else:
            assert len(items) == GROUPS.get(group, 56) and all("::test_extended[" in line for line in items), items
        print(group if group else ("existing live" if group is None else "all extended"), len(items), flush=True)


if __name__ == "__main__":
    validate()
    collect()
