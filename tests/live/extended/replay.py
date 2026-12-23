"""Re-score saved live reports with the current rules: python -m tests.live.extended.replay [report.json ...]

No model, catalog or network calls. Only the observations a report recorded are used; a rule that needs one it
did not record is marked [replay] (unverifiable) instead of guessed. Sources are read only. Each replay is a new
file in reports/replays/ marked run="replay" with the source name, its SHA-256 and its rubric.
"""
import copy
import hashlib
import json
import os
import re
import sys
from pathlib import Path

if os.environ.get("BANKNOTEAI_LIVE_LLM") == "1":
    raise RuntimeError("Replay is offline only")

from app.agent.state import MAX_RESULTS_SHOWN
from . import checks
from .checks import assess, observe, verdict, warnings
from .diagnostics import unrecovered
from .report import HERE, dataset_sha256, fingerprint, summary, write_report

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


def recorded(saved, rubric):
    # Before rubric 4 "shown" was the state's result list. It equals the displayed picker only up to the
    # display limit of an ordinary result list; a longer one cannot be told apart and counts as unrecorded.
    if "shown_source" not in saved and len(saved.get("shown", [])) > MAX_RESULTS_SHOWN:
        del saved["shown"]
    # Before rubric 8 "confirms" was also true for the ranking's own "strong", which the customer never sees.
    if rubric < 8 and saved.get("signals", {}).get("confirms"):
        del saved["signals"]["confirms"]
    turn = Recorded(saved, TURN)
    turn["signals"] = Recorded(saved.get("signals", {}), SIGNALS)
    return turn


def rescore(row, rubric):
    case, note = SCENARIOS.get(row["id"]), []
    out = {k: v for k, v in row.items() if k not in ("issues", "warnings", "status")}
    out["original"] = {"status": row["status"], "issues": row["issues"]}
    kept = out | {"status": row["status"], "issues": row["issues"], "warnings": []}
    if not case:
        return kept | {"replay": "not re-scored: scenario no longer exists"}
    if "fingerprint" in row:
        if row["fingerprint"] != fingerprint(case):
            return kept | {"replay": "not re-scored: scenario input changed (fingerprint)"}
    elif any(row.get(k) != case[k] for k in ("group", "level", "expected")):
        return kept | {"replay": "not re-scored: scenario differs from the current dataset"}
    else:
        note = ["legacy row without fingerprint: matched by id, group, level and expected text"]
    # An exception or interrupt stopped the run: its observations are partial.
    stopped = any(re.match(r"execution:|interrupted|\w+ error during", i) for i in row["issues"])
    if not row["actual"] or row["status"] == "SKIPPED" or stopped:
        return kept | {"replay": "not re-scored: no complete observations"}
    turns = [recorded(saved, rubric) for saved in copy.deepcopy(row["actual"])]
    issues = assess(case, turns)
    status = verdict(issues)
    # Failed calls from the saved call log, else from the usage counters of older reports.
    failed = len(unrecovered(row["calls"])) if "calls" in row else max(0, row.get("errors", 0) - row.get("retries", 0))
    if failed and status in ("FAIL", "INCONCLUSIVE"):
        status, issues = "ERROR", [f"{failed} model call(s) failed (recorded)"] + issues
        out["error"] = {"category": "provider", "stage": None, "exception": None}
    elif status == "ERROR":
        out["error"] = {"category": "application", "stage": "assessment", "exception": None}
    unrecorded = sorted({i.split("needs unrecorded ")[1] for i in issues if "[replay]" in i})
    return out | {"actual": json.loads(json.dumps(turns)), "status": status, "issues": issues,
                  "warnings": note + warnings(turns) + ([f"{failed} failed model call(s) absorbed"]
                                                        if failed and status == "PASS" else []),
                  "replay": "re-scored" + (f"; unrecorded: {'; '.join(unrecorded)}" if unrecorded else "")}


def replay(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    rows = [rescore(row, data.get("rubric_version", 1)) for row in data["scenarios"]]
    # The version the answers were given with, not the one active now (None: a report from before the versions).
    extra = {"prompt_version": data.get("prompt_version"),
             "source": {"file": Path(path).name, "sha256": hashlib.sha256(raw).hexdigest(),
                        "run": data.get("run", "live"), "rubric_version": data.get("rubric_version", 1),
                        "git_commit": data.get("git_commit"), "dataset_sha256": data.get("dataset_sha256"),
                        "dataset_matches": data.get("dataset_sha256") == dataset_sha256()
                        if data.get("dataset_sha256") else None}}
    return rows, data.get("model"), extra


def main(argv):
    for source in [Path(p) for p in argv] or sorted(REPORTS.glob("*.json")):
        rows, model, extra = replay(source)
        path = write_report(rows, model, REPORTS / "replays", run="replay", extra=extra,
                            suffix=".replay-of-" + source.stem)
        print(f"REPLAY of {source.name} (rubric {extra['source']['rubric_version']} -> {checks.RUBRIC}); "
              f"no model calls. Written {path.relative_to(HERE)}")
        for row in rows:
            if row["status"] != "SKIPPED":
                print(f"  {row['id']}: {row['original']['status']} -> {row['status']} ({row['replay']})")
                for line in row["issues"] + ["warning: " + w for w in row["warnings"]]:
                    print("    " + line)
        groups = {r["group"] for r in rows} | {"overall"}
        print("\n".join(line for line in summary(rows) if line.split(":")[0] in groups))


if __name__ == "__main__":
    main(sys.argv[1:])
