"""Compare prompt versions on identical scenarios, from saved reports (no model calls):
    python -m tests.live.extended.compare reports/A.json reports/B.json ...

Reports are grouped by their prompt version, several runs of one version together: a model's answers vary between
runs, so one run each shows little. Counted are only scenarios with the same input (fingerprint) that every version
attempted; rows without a valid fingerprint (reports before rubric 4) are left out, since their input is unknown. A
scenario's result is the share of each status among its attempts, so versions may have a different number of runs. The model and the rubric must be the same in all reports (re-score older ones with replay.py)."""

import json
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path


def shares(rows: list[dict]) -> dict[str, Fraction]:
    """The part of the attempts that ended in each status."""
    return {status: Fraction(n, len(rows)) for status, n in Counter(row["status"] for row in rows).items()}


def described(rows: list[dict]) -> str:
    counts = Counter(row["status"] for row in rows)
    return ", ".join(f"{status} {counts[status]}/{len(rows)}" for status in sorted({"PASS", *counts}, key=lambda s: (s != "PASS", s)))


def compare(reports: list[dict]) -> list[str]:
    for key in ("model", "rubric_version"):
        if len(values := {str(r.get(key)) for r in reports}) > 1:
            raise SystemExit(f"not comparable: different {key} ({', '.join(sorted(values))})")
    runs: dict[str, dict[tuple, list[dict]]] = {}  # version -> (scenario id, fingerprint) -> its attempted rows
    unidentified = 0
    for report in reports:
        rows = runs.setdefault(report.get("prompt_version") or "unknown", {})
        for row in report["scenarios"]:
            if row["status"] == "SKIPPED":
                continue
            if not re.fullmatch(r"[0-9a-f]{16}", str(row.get("fingerprint"))):
                unidentified += 1
                continue
            rows.setdefault((row["id"], row["fingerprint"]), []).append(row)
    if len(runs) < 2:
        raise SystemExit(f"nothing to compare: only prompt version {', '.join(runs) or 'none'}")
    versions = sorted(runs)
    common = sorted(set.intersection(*(set(rows) for rows in runs.values())))
    seen = set.union(*(set(rows) for rows in runs.values()))
    lines = [f"model {reports[0].get('model')}, rubric {reports[0].get('rubric_version')}",
             f"{len(common)} identical scenarios compared, {len(seen) - len(common)} left out (not attempted by every "
             "version, or another input)"]
    if unidentified:
        lines.append(f"{unidentified} rows left out: no valid fingerprint, so their input is unknown")
    lines.append("")
    for version in versions:
        rows = [row for key in common for row in runs[version][key]]
        counts, priced = Counter(row["status"] for row in rows), [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
        tokens = sum(r["tokens_in"] + r["tokens_out"] for r in rows)
        cost = f"${sum(priced):.4f}" + (f" ({len(rows) - len(priced)} rows unpriced)" if len(priced) < len(rows) else "")
        # Per scenario first: a scenario that ran more often in one version must not weigh more there.
        rate = sum(shares(runs[version][key]).get("PASS", 0) for key in common) / len(common) if common else None
        lines.append(f"{version}: mean PASS rate per scenario {'n/a' if rate is None else f'{float(rate):.1%}'}, "
                     f"PASS {counts['PASS']}/{counts['PASS'] + counts['FAIL']} judged, "
                     f"{len(rows)} rows ({', '.join(f'{k} {v}' for k, v in sorted(counts.items())) or 'none'}), "
                     f"{sum(r['requests'] for r in rows)} calls, {tokens} tokens, {cost}")
    different = []
    for key in common:
        results = [shares(runs[version][key]) for version in versions]
        if any(r != results[0] for r in results):
            passed = [r.get("PASS", Fraction(0)) for r in results]
            different.append((min(passed) - max(passed), key, "  " + key[0] + ": " + " | ".join(
                f"{v} {described(runs[v][key])}" for v in versions)))
    lines += ["", "Different results (share of attempts, largest change of the PASS rate first):"]
    return lines + ([line for *_, line in sorted(different)] or ["  none" if common else "  nothing compared"])


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    print("\n".join(compare([json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:]])))
