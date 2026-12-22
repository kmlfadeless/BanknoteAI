#!/bin/sh
# Secret detection in the staged changes (pre-commit hook). Rules: .gitleaks.toml. Uses the gitleaks on the PATH when it
# can run (not installed, or blocked by the system: next), otherwise the official Docker image. Any failure stops the
# commit. CI scans the whole history (.github/workflows/deploy.yml, `secrets-scan`); keep the versions equal.
set -eu
cd "$(dirname "$0")/.."
IMAGE=zricethezav/gitleaks:v8.30.1@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f
set -- git --pre-commit --staged --redact --no-banner --verbose --config .gitleaks.toml .

# `git --help` fails when gitleaks cannot start and also when it is too old for the `git` command (before 8.19).
if gitleaks git --help > /dev/null 2>&1; then
  echo "native gitleaks $(gitleaks version)"
  exec gitleaks "$@"
fi

echo "gitleaks in Docker"
if [ ! -d .git ]; then  # a linked worktree: its git data is outside the folder the container sees
  echo "secret detection in a git worktree needs a native gitleaks" >&2
  exit 1
fi
# `git commit -a` and `git commit <file>` stage into a temporary index: the container must read that one.
index=$(basename "${GIT_INDEX_FILE:-index}")
[ -f ".git/$index" ] || { echo "git index .git/$index not found" >&2; exit 1; }
export MSYS_NO_PATHCONV=1  # Git Bash on Windows: keep container paths as they are
exec docker run --rm --network none -v "$(pwd -W 2>/dev/null || pwd):/repo:ro" -w /repo \
  -e "GIT_INDEX_FILE=/repo/.git/$index" "$IMAGE" "$@"
