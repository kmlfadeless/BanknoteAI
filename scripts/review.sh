#!/bin/sh
# Every quality and security check that does not run the app or its tests (`make review`). All of them run, also after one
# that failed. Exit code: 1 when lint (with the types) or the secret scan failed, else 0. As in CI, the quality report and
# known vulnerabilities (`audit`) are advisory: shown, and named at the end, but they fail nothing.
# Changes no file. Needs the image of `make test-image`.
# Usage: sh scripts/review.sh
set -u
cd "$(dirname "$0")/.." || exit 1
export MSYS_NO_PATHCONV=1  # Git Bash on Windows: keep container paths as they are
ROOT=$(pwd -W 2>/dev/null || pwd)

failed=0
summary=""
run() {  # run <blocking|advisory> <name> <command ...>
  kind=$1 name=$2
  shift 2
  printf '\n#### %s (%s)\n' "$name" "$kind"
  if "$@"; then result=ok; else
    result="failed (exit code $?)"
    [ "$kind" = advisory ] || failed=1
  fi
  summary="$summary$name ($kind): $result
"
}
check() { docker run --rm -v "$ROOT:/app" -w /app "$@"; }

run blocking lint check --network none banknoteai-test sh scripts/check.sh lint
run blocking secrets sh scripts/secrets.sh all
run advisory quality-report check --network none banknoteai-test sh scripts/check.sh report
run advisory audit check banknoteai-test sh scripts/check.sh audit

printf '\n#### Summary\n%s' "$summary"
exit "$failed"
