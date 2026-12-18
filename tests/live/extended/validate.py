"""Run with python -m tests.live.extended.validate inside the network-disabled test image."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if os.environ.get("BANKNOTEAI_LIVE_LLM") == "1":
    raise RuntimeError("Validation is offline only")

from tests.conftest import LIVE_LLM
from .cases import SCENARIOS, Finishes
from app.domain import ranking
from app.domain.objective import SearchMode
from app.services.presentation import select
from .catalog import DESIGN, ROWS, TAGS, catalog
from .checks import assess, geographic_question, observe, verdict
from .report import git_commit, pending, rates, summary, write_report

GROUPS = {"visual": 8, "historical": 8, "territories": 6, "ambiguous": 8,
          "denominations": 8, "discovery": 10, "dialogue": 8}


def ranking_controls():
    """Fixed evidence, no identification guesses. Exercise the real scoring and presentation functions."""
    def rank(keys, wanted, excluded=()):
        customer = ranking.Customer(themes=[[frozenset(wanted)]],
                                    excluded_themes=[[frozenset(excluded)]] if excluded else [])
        scores = []
        for index, key in enumerate(keys):
            item = ranking.Record(item_id=key, country=None, country_in_regions=set(), related_to=set(),
                                  value=None, years=[], currency_words=set(), verified_number=None,
                                  sides={"reverse": set(DESIGN[key].lower().split())})
            scores.append(ranking.score(item, customer, [], None, index))
        return ranking.rank(scores)[0]

    assert rank(["j2", "j1"], ["fuji"])[0].item_id == "j1"
    assert rank(["z2", "z1"], ["brandenburg", "gate"])[0].item_id == "z1"
    steam = rank(["t2", "t1", "t3", "t4"], ["steam", "locomotive"])
    selected = select(steam, {}, SearchMode.THEMATIC_SEARCH)
    assert {r.item_id for r in selected.presented} == {"t1", "t3"}
    animals = rank(["w5", "w2"], ["elephant"], ["bird"])
    selected = select(animals, {"w5": 0}, SearchMode.THEMATIC_SEARCH)
    assert selected.ruled_out == 1 and [r.item_id for r in selected.presented] == ["w2"]


def scoring_controls():
    def turn(text="", facts=None, shown=(), asked=(), hypotheses=(), pages=()):
        state = {"analysis": {"intent": "describe"}, "criteria": facts, "objective": {"asked": list(asked)},
                 "results": [{"id": key} for key in shown], "identifications": hypotheses}
        message = {"picker": {"intro": text, "footer": ""}} if shown else {"text": text}
        t = observe(state, {"messages": [message]}, {"browse": 1} if pages else {})
        t["pages"] = list(pages)
        return t

    def score(sid, *turns):
        return verdict(assess({"id": sid}, turns))

    for location in [{"countries": ["gn"]}, {"place_text": "  Guinea \n"}]:
        assert score("D06", turn("Examples", location, ["g4"])) == "PASS"
    assert score("D06", turn("Which year?", {"place_text": "Guinea-Bissau"})) == "FAIL"
    for currency in ["Ruble", "roubles", "Transnistrian Rubles", "PRB"]:
        assert score("C01", turn("Transnistria uses the " + currency, {"countries": ["transnistria"]})) == "PASS"
    territory = turn("", {"countries": ["transnistria"]}, pages=[[]])
    territory["overview"] = {"currency": "Transnistrian Ruble"}
    assert score("C01", territory) == "INCONCLUSIVE"
    territory["pages"] = [["c1"]]
    assert score("C01", territory) == "FAIL"
    territory["overview"]["currency"] = "Dollars"
    territory["shown"] = ["c1"]
    assert score("C01", territory) == "FAIL"

    rocks = turn(facts={"sides": [{"features": ["balancing rocks"]}]}, hypotheses=[{"country": "Zimbabwe"}])
    rocks["signals"]["high_value_in_description"] = True
    assert score("A01", rocks) == "PASS" and rocks["high_value_source"] == "description"
    rocks["facts"]["denomination"] = "500"
    assert score("A01", rocks) == "FAIL" and rocks["checks"]["hypotheses"] == "PASS"
    rocks["hypotheses"] = []
    rocks["facts"].pop("denomination")
    assert score("A01", rocks) == "FAIL" and rocks["checks"]["extraction"] == "PASS"

    question = turn("Which country or region?", asked=["country"])
    answer = turn("Some examples. Tell me more.", shown=["t1", "t3"])
    assert geographic_question("F02", question) and not geographic_question("F04", question)
    assert not geographic_question("F02", turn("What face value?", asked=["denomination"]))
    assert not geographic_question("F02", turn("Which country?", shown=["t3"]))
    assert geographic_question("F02", turn("Any region, for instance Japan or Canada?", asked=["country"]))
    assert score("F02", answer) == score("F02", question, answer) == "PASS"
    assert score("F02", question, question) == "FAIL"
    uncatalogued = turn(hypotheses=[{"country": "Denmark", "reverse": "Steam locomotive"}], pages=[[]])
    assert score("F02", question, uncatalogued) == "INCONCLUSIVE"
    assert uncatalogued["checks"]["hypotheses"] == "PASS"
    uncatalogued["pages"] = [["t1", "t3"]]
    assert score("F02", uncatalogued) == "FAIL"
    uncatalogued["pages"] = [["t1"]]
    assert score("F02", uncatalogued) == "FAIL"  # One usable record was ignored entirely.
    dragons = turn("Examples include dragons in China and Japan. Tell me more.")
    assert score("F10", dragons) == "INCONCLUSIVE"
    scientists = turn("Some examples. Tell me more.", shown=["m1", "m3"], pages=[["m1", "m3"]])
    assert score("F06", scientists) == "INCONCLUSIVE"
    scientists["pages"][0].append("m2")
    assert score("F06", scientists) == "FAIL"
    scientists["shown"] = ["m1", "m2"]
    assert score("F06", scientists) == "PASS"
    incomplete = turn("Some examples. Tell me more.", shown=["t1"], pages=[["t1"]])
    assert score("F02", incomplete) == "INCONCLUSIVE"
    incomplete["catalog"]["browse"] = 2
    assert score("F02", incomplete) == "FAIL"  # Independent violation takes priority.
    mixed = turn("Some examples. Tell me more.", shown=["t1", "s1"], pages=[["t1", "s1"]])
    assert score("F02", mixed) == "FAIL"
    fixture = catalog()
    notes = fixture.browse("banknote", ["jp"], "Japan", None, None, [])
    assert notes and fixture.pages == [[item.id for item in notes]]


def validate():
    assert not LIVE_LLM
    ranking_controls()
    scoring_controls()
    assert len(SCENARIOS) == len({c["id"] for c in SCENARIOS}) == 56
    for letter, (group, count) in zip("ABCDEFG", GROUPS.items(), strict=True):
        ids = sorted(c["id"] for c in SCENARIOS if c["group"] == group)
        assert ids == [f"{letter}{i:02}" for i in range(1, count + 1)]
    assert len(ROWS) == len(TAGS) == len(catalog()._items)
    for tag in "rail steam animal swiss polymer science map shape dragon zero yen".split():
        assert sum(tag in labels for labels in TAGS.values()) >= 2
    for case in SCENARIOS:
        assert case["expected"] and case["kind"] in {"coin", "banknote"}
        assert case["level"] in {"extract", "identify", "workflow"}
        assert all(m.strip() for m in case["messages"])
        assert len(case["messages"]) == (4 if case["id"] in {"G01", "G08"} else
                                         3 if case["group"] == "dialogue" else 1)
        if case["group"] == "denominations":
            assert case["level"] == "extract"
            update = {"denomination": "1/4 dinar" if case["id"] == "E07" else str(case["value"])}
            t = observe({"analysis": {"intent": "describe", "criteria_update": update}}, {}, {})
            assert not assess(case, [t])
            if case["id"] == "E07":
                t["extracted"]["denomination"] = "0.25 dinar"
                issues = assess(case, [t])
                if issues:
                    assert "normalization" in issues[0]
                    print("Decimal control:", issues[0])
        if case["group"] in ("dialogue", "discovery"):
            assert case["level"] == "workflow"
        empty = observe({"analysis": {"intent": "describe"}}, {}, {})
        assert assess(case, [empty] * len(case["messages"])), case["id"]
    # Hand-authored scoring inputs only. No replacement model, no graph or provider calls.
    candidate = {"country": "Serbia", "denomination": "100 dinars"}
    tesla = observe({"analysis": {"intent": "describe"}, "criteria": {"denomination": "100",
                     "sides": [{"features": ["Tesla"]}]}, "identifications": [candidate]}, {}, {})
    assert not assess({"id": "A03"}, [tesla])
    tesla["facts"]["countries"] = ["rs"]
    assert assess({"id": "A03"}, [tesla])
    broad = observe({"analysis": {"intent": "describe"}, "objective": {"mode": "thematic_search",
                    "themes": [{"term": "birds", "status": "excluded"}]},
                    "results": [{"id": "w2"}, {"id": "w3"}]},
                    {"messages": [{"picker": {"intro": "Some examples", "footer": "Tell me more"}}]}, {"search": 1})
    assert not assess({"id": "F03"}, [broad])
    broad["shown"].append("w5")
    assert any("bird" in issue for issue in assess({"id": "F03"}, [broad]))
    stale = observe({"analysis": {"intent": "describe"}, "results": [{"id": "j1"}]}, {}, {})
    assert not stale["shown"]
    rows = [pending(c) for c in SCENARIOS]
    for row, status in zip(rows, ["PASS", "FAIL", "ERROR", "INCONCLUSIVE"]):
        row["status"] = status
    assert rates(rows)["overall"]["pass_percent"] == 50
    assert rates(rows)["overall"]["SKIPPED"] == 52 and rates(rows)["overall"]["INCONCLUSIVE"] == 1
    assert list(summary(rows))
    with tempfile.TemporaryDirectory() as folder:
        path = write_report(rows, "offline", Path(folder))
        data = json.loads(path.read_text())
        assert data["scenarios"] == rows and len(data["dataset_sha256"]) == 64
        assert data["git_commit"] == git_commit() and data["rubric_version"] == 2
        if Path(".git/HEAD").exists():
            assert data["git_commit"]
        assert write_report(rows, "offline", Path(folder)) != path and json.loads(path.read_text()) == data
    assert Finishes().retries == 0
    print("Validated 56 scenarios, fixtures, negative controls and report round trip.", flush=True)


def collect():
    base = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    offline = subprocess.run(base + ["tests"], text=True, capture_output=True)
    assert offline.returncode == 0 and "::test_extended[" not in offline.stdout, offline.stdout[-1000:]
    print("Default discovery excludes extended cases.", flush=True)
    for group in [None, "", *GROUPS]:
        args = ["-m", "llm", "tests/live"]
        if group is not None:
            args += ["-o", "python_files=cases.py", "-k", "test_extended" + (" and " + group if group else "")]
        result = subprocess.run(base + args, text=True, capture_output=True)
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
