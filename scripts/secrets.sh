#!/bin/sh
# Secret detection. Rules: .gitleaks.toml. Uses the gitleaks on the PATH when it can run (not installed, or blocked by the
# system: next), otherwise the official Docker image; Renovate updates IMAGE (.github/renovate.json5).
#   (nothing)   the staged changes: the pre-commit hook. Any failure stops the commit.
#   history     every commit: CI (.github/workflows/deploy.yml)
#   all         every commit, the staged changes and the other changes of tracked files (`make secrets`, `make review`)
# `history` and `all` need every commit: they stop in a shallow clone (CI: `fetch-depth: 0`), where they would pass unread.
# Usage: sh scripts/secrets.sh [history|all]
set -eu
cd "$(dirname "$0")/.."
IMAGE=zricethezav/gitleaks:v8.30.1@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f
if [ -n "${1-}" ] && [ -s .git/shallow ]; then
  echo "shallow clone: the whole history is needed (git fetch --unshallow)" >&2
  exit 1
fi

OPTIONS="--redact --no-banner --verbose --config .gitleaks.toml ."
case "${1-}" in
  "") set -- "--pre-commit --staged" ;;
  history) set -- "" ;;
  all) set -- "" "--pre-commit --staged" "--pre-commit" ;;
  *) echo "usage: sh scripts/secrets.sh [history|all]" >&2; exit 2 ;;
esac

# Every scan runs, also after one that found something.
scan() {
  failed=0
  for scope in "$@"; do
    # shellcheck disable=SC2086  # words without spaces in them
    gitleaks_run git $scope $OPTIONS || failed=1
  done
  exit "$failed"
}

# `git --help` fails when gitleaks cannot start and also when it is too old for the `git` command (before 8.19).
if gitleaks git --help > /dev/null 2>&1; then
  echo "native gitleaks $(gitleaks version)"
  gitleaks_run() { gitleaks "$@"; }
  scan "$@"
fi

echo "gitleaks in Docker"
# The container sees only this folder. What git reads must be inside .git itself, or the scan would look at something
# else than the commit: then it stops. Compared as files (-ef), not as text: a path has several spellings on Windows.
unsupported() { echo "$1: secret detection needs a native gitleaks here" >&2; exit 1; }
{ [ -d .git ] && [ ! -L .git ] && [ "${GIT_DIR-.git}" -ef .git ]; } || unsupported "git data outside .git (a worktree?)"
[ -z "${GIT_OBJECT_DIRECTORY-}${GIT_ALTERNATE_OBJECT_DIRECTORIES-}${GIT_COMMON_DIR-}" ] && [ ! -s .git/objects/info/alternates ] ||
  unsupported "git objects outside .git"
# `git commit -a` and `git commit <file>` stage into a temporary index in .git; a relative path starts at this folder.
index=${GIT_INDEX_FILE-.git/index}
{ [ -f "$index" ] && [ ! -L "$index" ] && [ "$(dirname -- "$index")" -ef .git ]; } || unsupported "git index '$index' not in .git"
export MSYS_NO_PATHCONV=1  # Git Bash on Windows: keep container paths as they are
gitleaks_run() {
  docker run --rm --network none -v "$(pwd -W 2>/dev/null || pwd):/repo:ro" -w /repo \
    -e "GIT_INDEX_FILE=/repo/.git/$(basename -- "$index")" "$IMAGE" "$@"
}
scan "$@"
