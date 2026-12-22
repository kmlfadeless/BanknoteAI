"""Compare prompt versions on identical scenarios, from saved reports (no model calls):
    python -m tests.live.extended.compare reports/A.json reports/B.json ...

Reports are grouped by their prompt version, several runs of one version together: a model's answers vary between
runs, so one run each shows little. Counted are only scenarios with the same input (fingerprint) that every version
attempted. The model and the rubric must be the same in all reports (re-score older ones with replay.py)."""

import json
import sys
from collections import Counter
from pathlib import Path


def compare(reports: list[dict]) -> list[str]:
    for key in ("model", "rubric_version"):
        if len(values := {str(r.get(key)) for r in reports}) > 1:
            raise SystemExit(f"not comparable: different {key} ({', '.join(sorted(values))})")
    runs: dict[str, dict[tuple, list[dict]]] = {}  # version -> (scenario id, fingerprint) -> its attempted rows
    for report in reports:
        rows = runs.setdefault(report.get("prompt_version") or "unknown", {})
        for row in report["scenarios"]:
            if row["status"] != "SKIPPED":
                rows.setdefault((row["id"], row.get("fingerprint")), []).append(row)
    if len(runs) < 2:
        raise SystemExit(f"nothing to compare: only prompt version {', '.join(runs) or 'none'}")
    versions = sorted(runs)
    common = sorted(set.intersection(*(set(rows) for rows in runs.values())))
    seen = set.union(*(set(rows) for rows in runs.values()))
    lines = [f"model {reports[0].get('model')}, rubric {reports[0].get('rubric_version')}",
             f"{len(common)} identical scenarios compared, {len(seen) - len(common)} left out (not attempted by every "
             "version, or another input)", ""]
    for version in versions:
        rows = [row for key in common for row in runs[version][key]]
        counts, priced = Counter(row["status"] for row in rows), [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
        tokens = sum(r["tokens_in"] + r["tokens_out"] for r in rows)
        cost = f"${sum(priced):.4f}" + (f" ({len(rows) - len(priced)} rows unpriced)" if len(priced) < len(rows) else "")
        lines.append(f"{version}: PASS {counts['PASS']}/{counts['PASS'] + counts['FAIL']} judged, "
                     f"{len(rows)} rows ({', '.join(f'{k} {v}' for k, v in sorted(counts.items())) or 'none'}), "
                     f"{sum(r['requests'] for r in rows)} calls, {tokens} tokens, {cost}")
    lines += ["", "Different results:"]
    for key in common:
        results = [sorted(r["status"] for r in runs[version][key]) for version in versions]
        if any(set(r) != set(results[0]) for r in results):
            lines.append(f"  {key[0]}: " + " | ".join(f"{v} {' '.join(r)}" for v, r in zip(versions, results)))
    return lines if len(lines) > lines.index("Different results:") + 1 else [*lines, "  none"]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    print("\n".join(compare([json.loads(Path(p).read_text(encoding="utf-8")) for p in sys.argv[1:]])))
