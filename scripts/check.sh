#!/bin/sh
# Code checks, run INSIDE the test image (make lint, make quality-report, make audit; CI) and, one by one, by the
# pre-commit hooks (scripts/hooks.sh). Settings: pyproject.toml.
#   lint        blocking: the four checks below, at the same time. No network.
#     ruff [file ...]   Ruff, on the whole repository without files
#     duplicates        duplicated code in the app (Pylint R0801)
#     yaml [file ...]   config.yaml, every prompt version, and the YAML files given
#     types             the types of the app and the scripts (mypy)
#   report      advisory: complexity, module size, possibly unused code, shorter duplicates. Always exits 0. No network.
#   audit       known vulnerabilities of the installed packages (needs the network). Exits 1 when there are any.
# Usage: sh scripts/check.sh lint|ruff|duplicates|yaml|types|report|audit
set -eu
export PYLINTHOME=/tmp/pylint
CODE="app config.py wsgi.py"

section() { printf '\n== %s\n' "$1"; }
# shellcheck disable=SC2086  # a list of paths
duplicates() { python -m pylint --disable=all --enable=R0801 --score=n "$@" $CODE; }
types() { python -m mypy --cache-dir="${MYPY_CACHE_DIR:-/tmp/mypy}"; }

case "${1:-}" in
  lint)
    export RUFF_NO_CACHE=true
    failed=0
    out=$(mktemp -d)
    trap 'rm -rf "$out"' EXIT
    types > "$out/types" 2>&1 & types_pid=$!
    duplicates > "$out/duplicates" 2>&1 & duplicates_pid=$!
    section "Ruff"
    ruff check . || failed=1
    section "Configuration and prompts"
    python -m scripts.check_yaml || failed=1
    section "Duplicated code (Pylint R0801)"
    if wait "$duplicates_pid"; then echo "none"; else cat "$out/duplicates"; failed=1; fi
    section "Types (mypy)"
    wait "$types_pid" || failed=1
    cat "$out/types"
    exit "$failed"
    ;;
  ruff)
    shift
    [ "$#" -gt 0 ] || set -- .
    ruff check --force-exclude "$@"
    ;;
  duplicates)
    duplicates
    ;;
  types)
    types
    ;;
  yaml)
    shift
    python -m scripts.check_yaml "$@"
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
    duplicates --min-similarity-lines=4 || true
    ;;
  audit)
    pip-audit --progress-spinner off --desc off
    ;;
  *)
    echo "usage: sh scripts/check.sh lint|ruff|duplicates|yaml|types|report|audit" >&2
    exit 2
    ;;
esac
