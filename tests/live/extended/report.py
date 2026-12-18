"""Store only the scored projection, counts and controlled diagnostics."""
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from tests.live import budget

HERE = Path(__file__).resolve().parent


def git_commit():
    root = HERE.parents[2]
    try:
        return subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=root,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        # The slim live image does not install git. Read only the mounted HEAD and its ref.
        git = root / ".git"
        try:
            head = (git / "HEAD").read_text().strip()
            if head.startswith("ref: refs/"):
                ref = head[5:]
                if ".." in ref.split("/"):
                    return None
                if (git / ref).is_file():
                    head = (git / ref).read_text().strip()
                else:
                    head = next((line.split()[0] for line in (git / "packed-refs").read_text().splitlines()
                                 if line.endswith(" " + ref)), "")
            return head if re.fullmatch(r"[a-f0-9]{40,64}", head) else None
        except OSError:
            return None


def usage():
    stages = budget.RUN["by_stage"].values()
    return {**{k: budget.RUN[k] for k in ("requests", "errors", "cost_usd", "cost_unknown_calls")},
            **{k: sum(stage[k] for stage in stages) for k in ("tokens_in", "tokens_out")}}


def usage_delta(before):
    delta = {key: value - before[key] for key, value in usage().items()}
    missing = delta["cost_unknown_calls"]
    delta["cost_usd"] = None if missing and missing == delta["requests"] else round(delta["cost_usd"], 6)
    return delta


def pending(case):
    return {k: case[k] for k in ("id", "group", "level", "expected")} | {
        "status": "SKIPPED", "actual": [], "issues": [], "truncations": 0, "retries": 0,
        "catalog_requests": 0, **usage_delta(usage())}


def rates(rows):
    result = {}
    for group in [*dict.fromkeys(r["group"] for r in rows), "overall"]:
        counts = Counter(r["status"] for r in rows if group == "overall" or r["group"] == group)
        judged = counts["PASS"] + counts["FAIL"]
        result[group] = dict(counts, judged=judged,
                             pass_percent=round(100 * counts["PASS"] / judged, 1) if judged else None)
    return result


def write_report(rows, model, directory=Path(__file__).parent / "reports"):
    directory.mkdir(exist_ok=True)
    path = directory / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ.json")
    data = {"model": model, "rubric_version": 2, "git_commit": git_commit(),
            "dataset_sha256": hashlib.sha256((HERE / "scenarios.json").read_bytes()).hexdigest(),
            "summary": rates(rows), "scenarios": rows}
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return path


def summary(rows):
    for r in rows:
        cost = "unknown" if r["cost_usd"] is None else f"${r['cost_usd']:.6f}"
        yield (f"{r['id']} {r['group']} {r['status']} | {r['expected']} | "
               f"{r['requests']} calls, {r['tokens_in']} in / {r['tokens_out']} out, {cost} "
               f"({r['cost_unknown_calls']} unpriced), {r['truncations']} truncated, "
               f"{r['retries']} retries, {r['catalog_requests']} catalog")
        for i, t in enumerate(r["actual"], 1):
            yield (f"  {i}. {t['intent']}/{t['mode']} facts={t['facts']} asked={t['asked']} "
                   f"candidates={[(h.get('country'), h.get('denomination')) for h in t['hypotheses']]} "
                   f"shown={t['shown']} checks={t.get('checks', {})}")
        for issue in r["issues"]:
            yield "  " + issue
    for group, stats in rates(rows).items():
        rate = stats["pass_percent"]
        yield (f"{group}: {rate if rate is not None else 'n/a'}{'%' if rate is not None else ''} "
               f"({stats.get('PASS', 0)}/{stats['judged']} judged, {stats.get('ERROR', 0)} errors, "
               f"{stats.get('INCONCLUSIVE', 0)} inconclusive, {stats.get('SKIPPED', 0)} skipped)")
