#!/bin/sh
# Secret detection in the staged changes (pre-commit hook). Rules: .gitleaks.toml. Uses the gitleaks on the PATH when it
# can run (not installed, or blocked by the system: next), otherwise the official Docker image. Any failure stops the
# commit. CI scans the whole history with the same IMAGE, read from this file
# (.github/workflows/deploy.yml, `secrets-scan`); Renovate updates it (.github/renovate.json5).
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
exec docker run --rm --network none -v "$(pwd -W 2>/dev/null || pwd):/repo:ro" -w /repo \
  -e "GIT_INDEX_FILE=/repo/.git/$(basename -- "$index")" "$IMAGE" "$@"
