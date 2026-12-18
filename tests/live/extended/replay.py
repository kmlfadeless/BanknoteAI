"""Re-score saved live reports with the current rules: python -m tests.live.extended.replay [report.json ...]

No model, catalog or network calls. Only the observations a report recorded are used; a rule that needs one it
did not record is marked [replay] (unverifiable) instead of guessed. Sources are read only. Each replay is a new
file in reports/replays/ marked run="replay" with the source name, its SHA-256 and its rubric.
"""
import copy
import hashlib
import json
import os
import sys
from pathlib import Path

if os.environ.get("BANKNOTEAI_LIVE_LLM") == "1":
    raise RuntimeError("Replay is offline only")

from . import checks
from .checks import assess, observe, verdict, warnings
from .report import HERE, dataset_sha256, summary, write_report

SCENARIOS = {c["id"]: c for c in json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))}
REPORTS = HERE / "reports"
# What the current runner records per turn and per signal, with the value a rule would see if it were empty.
TURN = observe({}, {}, {}) | {"pages": []}
SIGNALS = TURN.pop("signals")


class Recorded(dict):
    """A saved observation. Reading a field the report never recorded is noted for the rule being checked."""

    def __init__(self, data, defaults):
        super().__init__(data)
        self.defaults = defaults

    def __missing__(self, key):
        if key not in self.defaults:
            raise KeyError(key)
        checks.UNRECORDED.append(key)
        return copy.deepcopy(self.defaults[key])

    def get(self, key, default=None):
        return self[key] if key in self or key in self.defaults else default


def unrecovered(row):
    """Failed model calls from the saved call log, else from the usage counters (older reports)."""
    if "calls" in row:
        failed = [c for c in row["calls"] if c.get("outcome") == "error" and c.get("error") != "KeyboardInterrupt"]
        return len(failed) - min(row.get("retries", 0),
                                 sum(c.get("error") == "LengthFinishReasonError" for c in failed))
    return max(0, row.get("errors", 0) - row.get("retries", 0))


def rescore(row):
    case = SCENARIOS.get(row["id"])
    out = {k: v for k, v in row.items() if k not in ("issues", "warnings", "status")}
    out["original"] = {"status": row["status"], "issues": row["issues"]}
    if not case or any(row.get(k) != case[k] for k in ("group", "level", "expected")):
        return out | {"status": row["status"], "issues": row["issues"], "warnings": [],
                      "replay": "not re-scored: scenario differs from the current dataset"}
    if not row["actual"] or row["status"] == "SKIPPED" or any(i.startswith(("execution:", "evaluation", "provider",
                                                                            "application", "structured", "interrupted"))
                                                               for i in row["issues"]):
        return out | {"status": row["status"], "issues": row["issues"], "warnings": [],
                      "replay": "not re-scored: no complete observations"}
    turns = []
    for saved in copy.deepcopy(row["actual"]):
        turn = Recorded(saved, TURN)
        if "signals" in saved:
            turn["signals"] = Recorded(saved["signals"], SIGNALS)
        turns.append(turn)
    issues = assess(case, turns)
    status = verdict(issues)
    failed = unrecovered(row)
    if failed and status in ("FAIL", "INCONCLUSIVE"):
        status, issues = "ERROR", [f"{failed} model call(s) failed (recorded counts)"] + issues
        out["error"] = {"category": "provider", "stage": None, "exception": None}
    elif status == "ERROR":
        out["error"] = {"category": "application", "stage": "assessment", "exception": None}
    out["actual"] = json.loads(json.dumps(turns))
    replay_warnings = warnings(turns) + ([f"{failed} failed model call(s) absorbed"] if failed and status == "PASS"
                                         else [])
    unrecorded = sorted({i.split("needs unrecorded ")[1] for i in issues if "[replay]" in i})
    return out | {"status": status, "issues": issues, "warnings": replay_warnings,
                  "replay": "re-scored" + (f"; unrecorded: {'; '.join(unrecorded)}" if unrecorded else "")}


def replay(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    rows = [rescore(row) for row in data["scenarios"]]
    extra = {"source": {"file": Path(path).name, "sha256": hashlib.sha256(raw).hexdigest(),
                        "run": data.get("run", "live"), "rubric_version": data.get("rubric_version", 1),
                        "git_commit": data.get("git_commit"), "dataset_sha256": data.get("dataset_sha256"),
                        "dataset_matches": data.get("dataset_sha256") == dataset_sha256()
                        if data.get("dataset_sha256") else None}}
    return rows, data.get("model"), extra


def main(argv):
    sources = [Path(p) for p in argv] or sorted(REPORTS.glob("*.json"))
    for source in sources:
        rows, model, extra = replay(source)
        path = write_report(rows, model, REPORTS / "replays", run="replay", extra=extra,
                            suffix=".replay-of-" + source.stem)
        print(f"REPLAY of {source.name} (rubric {extra['source']['rubric_version']} -> {checks.RUBRIC}); "
              f"no model calls. Written {path.relative_to(HERE)}")
        for row in rows:
            if row["status"] != "SKIPPED":
                print(f"  {row['id']}: {row['original']['status']} -> {row['status']} ({row['replay']})")
                for issue in row["issues"]:
                    print("    " + issue)
                for warning in row["warnings"]:
                    print("    warning: " + warning)
        groups = {r["group"] for r in rows} | {"overall"}
        print("\n".join(line for line in summary(rows) if line.split(":")[0] in groups))


if __name__ == "__main__":
    main(sys.argv[1:])
