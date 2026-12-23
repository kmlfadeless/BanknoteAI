"""Store only the scored projection, counts and controlled diagnostics."""
import hashlib
import json
import re
import subprocess
from collections import Counter
from datetime import datetime, UTC
from pathlib import Path

from app.agent import prompts
from tests.live import budget
from .checks import RUBRIC, SOFT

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


def fingerprint(case):
    """What the model is given: replay refuses rows whose scenario input has changed since."""
    data = json.dumps({k: case[k] for k in ("id", "kind", "level", "messages")}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode()).hexdigest()[:16]


def pending(case):
    return {k: case[k] for k in ("id", "group", "level", "expected")} | {
        "fingerprint": fingerprint(case), "status": "SKIPPED", "actual": [], "issues": [], "warnings": [],
        "error": None, "truncations": 0, "retries": 0, "catalog_requests": 0, "calls": [], "app_warnings": [],
        **usage_delta(usage())}


def percent(part, whole):
    return round(100 * part / whole, 1) if whole else None


def rates(rows):
    """Per group: PASS of all attempted rows and PASS of judged rows (PASS + FAIL), with the reasons behind
    INCONCLUSIVE (soft issue areas) and ERROR (categories)."""
    result = {}
    for group in [*dict.fromkeys(r["group"] for r in rows), "overall"]:
        selected = [r for r in rows if group == "overall" or r["group"] == group]
        counts = Counter(r["status"] for r in selected)
        attempted, judged = len(selected) - counts["SKIPPED"], counts["PASS"] + counts["FAIL"]
        reasons = Counter(area for r in selected if r["status"] == "INCONCLUSIVE"
                          for area in {a for a in SOFT for i in r["issues"] if f"[{a}]" in i})
        errors = Counter((r.get("error") or {}).get("category") or "unclassified" for r in selected
                         if r["status"] == "ERROR")
        result[group] = dict(counts, attempted=attempted, judged=judged,
                             pass_of_attempted=percent(counts["PASS"], attempted),
                             pass_of_judged=percent(counts["PASS"], judged), inconclusive_reasons=dict(reasons),
                             error_categories=dict(errors), warnings=sum(len(r.get("warnings", [])) for r in selected))
    return result


def dataset_sha256():
    return hashlib.sha256((HERE / "scenarios.json").read_bytes()).hexdigest()


def write_report(rows, model, directory=HERE / "reports", run="live", extra=None, suffix=""):
    """A new file per call (exclusive creation). run: "live" (fresh model calls) or "replay" (re-scored)."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ") + suffix + ".json")
    data = {"run": run, "model": model, "prompt_version": prompts.version(), "rubric_version": RUBRIC, "git_commit": git_commit(),
            "dataset_sha256": dataset_sha256(), **(extra or {}), "summary": rates(rows), "scenarios": rows}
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
        if r.get("error"):
            e = r["error"]
            yield f"  error: {e.get('category')} at {e.get('stage')} ({e.get('exception')})"
        for call in r.get("calls", []):
            if call.get("outcome") == "error" or call.get("finish_reason") not in (None, "stop", "tool_calls"):
                yield (f"  call turn {call.get('turn')} {call.get('step')}: {call.get('error') or 'ok'}, "
                       f"finish {call.get('finish_reason')}/{call.get('native_finish_reason')}, "
                       f"{call.get('tokens_in')} in / {call.get('tokens_out')} out")
        for item in r.get("app_warnings", []):
            yield f"  app warning turn {item['turn']}: {item['event']} {item['args']}"
        for issue in r["issues"]:
            yield "  " + issue
        for warning in r.get("warnings", []):
            yield "  warning: " + warning
    for group, stats in rates(rows).items():
        passed = stats.get("PASS", 0)
        yield (f"{group}: PASS {passed}/{stats['attempted']} attempted ({_share(stats['pass_of_attempted'])}), "
               f"{passed}/{stats['judged']} judged ({_share(stats['pass_of_judged'])}); "
               f"FAIL {stats.get('FAIL', 0)}, ERROR {stats.get('ERROR', 0)}{_detail(stats['error_categories'])}, "
               f"INCONCLUSIVE {stats.get('INCONCLUSIVE', 0)}{_detail(stats['inconclusive_reasons'])}, "
               f"SKIPPED {stats.get('SKIPPED', 0)}, warnings {stats['warnings']}")


def _share(value):
    return "n/a" if value is None else f"{value}%"


def _detail(counts):
    return f" ({', '.join(f'{k} {v}' for k, v in counts.items())})" if counts else ""
