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
from .catalog import ROWS, TAGS, catalog
from .checks import assess, observe
from .report import pending, rates, summary, write_report

GROUPS = {"visual": 8, "historical": 8, "territories": 6, "ambiguous": 8,
          "denominations": 8, "discovery": 10, "dialogue": 8}


def validate():
    assert not LIVE_LLM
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
    for row, status in zip(rows, ["PASS", "FAIL", "ERROR"]):
        row["status"] = status
    assert rates(rows)["overall"]["pass_percent"] == 50
    assert rates(rows)["overall"]["SKIPPED"] == 53
    assert list(summary(rows))
    with tempfile.TemporaryDirectory() as folder:
        assert json.loads(write_report(rows, "offline", Path(folder)).read_text())["scenarios"] == rows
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
