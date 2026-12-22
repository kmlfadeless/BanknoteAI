#!/bin/sh
# Static analysis, run INSIDE the test image (make lint, make quality-report, make audit; CI). Settings: pyproject.toml.
#   lint     blocking: Ruff, duplicated code in the app. No network.
#   report   advisory: complexity, module size, possibly unused code, shorter duplicates. Always exits 0. No network.
#   audit    known vulnerabilities of the installed packages (needs the network). Exits 1 when there are any.
# Usage: sh scripts/check.sh lint|report|audit
set -eu
export RUFF_NO_CACHE=true PYLINTHOME=/tmp/pylint
CODE="app config.py wsgi.py"

section() { printf '\n== %s\n' "$1"; }

case "${1:-}" in
  lint)
    failed=0
    section "Ruff"
    ruff check . || failed=1
    section "Duplicated code (Pylint R0801)"
    # shellcheck disable=SC2086  # a list of paths
    pylint --disable=all --enable=R0801 --score=n $CODE && echo "none" || failed=1
    exit "$failed"
    ;;
  report)
    section "Functions by cyclomatic complexity, rank D (21) and worse (Radon)"
    # shellcheck disable=SC2086
    radon cc $CODE -s -n D -o SCORE --total-average || true
    section "Largest modules (lines)"
    find app -name '*.py' -exec wc -l {} + | sort -rn | sed -n '2,13p'
    section "Possibly unused code (Vulture: check by hand, frameworks call some of it)"
    vulture || true
    section "Shorter duplicates, from 4 lines (Pylint R0801)"
    # shellcheck disable=SC2086
    pylint --disable=all --enable=R0801 --score=n --min-similarity-lines=4 $CODE || true
    ;;
  audit)
    pip-audit --progress-spinner off --desc off
    ;;
  *)
    echo "usage: sh scripts/check.sh lint|report|audit" >&2
    exit 2
    ;;
esac
