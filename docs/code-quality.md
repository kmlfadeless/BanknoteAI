# Code quality

The static checks of BanknoteAI: what runs, what blocks a deployment, and the rules to follow. The tools are locked
development dependencies and run in the test image; settings are in `pyproject.toml`, the commands in
`scripts/check.sh`.

## Checks

| Command | Tools | In CI |
|---|---|---|
| `make review` | all of the below that change nothing: `lint`, `secrets`, `quality-report`, `audit`. Every check runs, also after one that failed (`scripts/review.sh`), and a summary ends the output; it fails when `lint` or `secrets` does | – |
| `make lint` | Ruff (unused code, common mistakes, security, complexity), Pylint R0801 (duplicated code), mypy (types), and the check of `config.yaml` and all prompt versions | **blocks** |
| `make typecheck` | only mypy, a part of `make lint` | – |
| `make secrets` | Gitleaks: secrets in the whole git history, the staged changes and the other changes of tracked files. A file git does not know yet is scanned when it is staged | **blocks** (the history), before the image is built |
| `make hooks` | the pre-commit hooks below, for this clone | – |
| `make quality-report` | Radon (complexity), module sizes, Vulture (possibly unused code), shorter duplicates | advisory, on the run's summary page |
| `make audit` | pip-audit (known vulnerabilities, needs the network) | advisory, with a warning |
| `make lint-fix` | Ruff's safe fixes | – |

Run `make test-image` first, and again after a dependency change: the tools (all but Gitleaks), and the packages
`make audit` checks, are the ones in that image. The optional `e5` packages are not in it, so they are not audited.

## Pre-commit hooks

`make hooks` installs them once per clone (`.pre-commit-config.yaml`). It needs uv, and Gitleaks or a running Docker. They check the
staged changes, and a finding stops the commit:

| Hook | Runs for |
|---|---|
| Ruff | staged Python files |
| YAML, configuration and prompt versions | YAML files, `config.py`, `prompts.py` |
| Duplicated code | Python files of the app; the slowest hook, because it compares all modules |
| Secrets (Gitleaks) | every commit |

- The first three are the checks of `make lint` (`scripts/check.sh`) with the versions of `uv.lock`, run by uv in
  `.venv-hooks`. The tests, the image and the reports stay in CI.
- `scripts/secrets.sh` uses the `gitleaks` on the `PATH` when it can run (version 8.19 or later; on Windows for example
  `winget install Gitleaks.Gitleaks`). If it is not installed or the system blocks it, the official Docker image is
  used, pinned by digest. With neither, the commit stops. The container sees only the repository folder, so a linked
  worktree, an index or objects outside `.git` need the native one; the commit stops otherwise.
- The output is redacted everywhere. A scan of the history stops in a shallow clone, where it would read only the few commits
  that are there and pass; CI checks out with `fetch-depth: 0`.
- Made-up credentials in tests are allowed one by one in `.gitleaks.toml`, for the hook and for CI.
- CI scans the full history again (`scripts/secrets.sh history`), so a skipped hook does not let a secret through to an image. **A secret that was
  pushed is exposed all the same: revoke it**, removing the commit is not enough.
- The Gitleaks version is only in `scripts/secrets.sh`, which CI runs too; Renovate updates it
  ([dependencies.md](dependencies.md)).
- `make hooks-run` runs all hooks on all files. Gitleaks then still looks at staged changes only.
- `SKIP=duplicates git commit …` leaves one hook out; CI still runs the first three.

## GitHub Actions

`.github/workflows/deploy.yml` runs for pull requests to `main`, pushes to `main` and `renovate/**`, and by hand.

| Job | Does | When |
|---|---|---|
| `image` | secret scan, then build, then the tests with lint, types and the reports beside them, then a start with the production settings | every run |
| `publish` | pushes the image that was tested (the same image id); runs no code of the repository | `main` only |
| `deploy` | deploys that image, then a smoke test | `main` only |

- **Blocking:** the secret scan, lint, types, tests, and the start of the app. Nothing is published or deployed after one of them
  failed. **Advisory:** the quality report and the dependency audit, on the run's summary page.
- **One job for all checks:** GitHub bills every job as whole minutes, and a second job would have to build the image
  again. The runner has two processors, so the tests and the other checks run at the same time.
- **Docker layers** are kept in GitHub's cache. The packages are installed again only when `pyproject.toml`, `uv.lock`,
  the `Dockerfile` or the base image changes; the base image is asked for in every run. Only `main` writes the cache.
- **Cancelled:** a newer push to a pull request or a `renovate/**` branch cancels the older run. A run on `main` is
  never cancelled, and deployments wait for each other.
- The two jobs that handle the image switch Docker to its containerd image store. Without it Docker could not use that
  cache, and `publish` would upload every layer each time.

To check a change of the workflow without a push:
`docker run --rm -v "$PWD:/repo:ro" -w /repo rhysd/actionlint` (in Git Bash with `MSYS_NO_PATHCONV=1`).

## Rules

- **Complexity:** a function may have a cyclomatic complexity of at most 15 (Ruff C901). Do not add a
  `# noqa: C901`; split the function instead.
- **Duplicates:** six or more similar lines in two modules of the app fail the check. Tests are not checked.
- **Types:** mypy checks the bodies of all functions of `app/`, `scripts/`, `config.py` and `wsgi.py`, with Pydantic's
  plugin. Fix the code, not the check: a value that may be `None` is handled where it is read. A `# type: ignore` names
  its error code and says why; mypy reports one that is not needed. Functions that only read the chat's state take
  `ReadState` (`app/agent/state.py`), and `kind_of(state)` gives the chosen kind.
- **Line length** is not enforced and there is no automatic formatting.
- `tests/` has relaxed rules (`per-file-ignores`): asserts, made-up keys and imported fixtures are normal there.

## Why these tools

| Tool | Decision |
|---|---|
| Ruff | Blocking: fast, and precise after tuning. |
| Pylint | Only R0801, which Ruff does not have. Its other checks overlap with Ruff. |
| mypy | Blocking. Not a pre-commit hook: it needs every package of the app and takes about half a minute without a cache. |
| Radon | Advisory. It also counts boolean operators and comprehensions, so it finds dense functions that C901 misses. Its maintainability index is not used: for large modules it says no more than the line count. |
| Vulture | Advisory. Most hits are used by a framework, a template, JavaScript or stored data; each needs a look by hand. |
| pip-audit | Advisory. A newly published advisory must not stop an unrelated deployment. |
