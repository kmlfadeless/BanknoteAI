# Code quality: checks and findings

Static analysis of BanknoteAI: what runs, what blocks a deployment, and the findings of the first full run
(22 December 2026). The tools are locked development dependencies and run in the test image; settings are in
`pyproject.toml`, the commands in `scripts/check.sh`.

## Checks

| Command | Tools | In CI |
|---|---|---|
| `make lint` | Ruff (unused code, common mistakes, security, complexity), Pylint R0801 (duplicated code), and the check of `config.yaml` and all prompt versions | **blocks** |
| – | Gitleaks: secrets in the whole git history (job `secrets-scan`) | **blocks**, before the image is built |
| `make hooks` | the pre-commit hooks below, for this clone | – |
| `make quality-report` | Radon (complexity), module sizes, Vulture (possibly unused code), shorter duplicates | advisory, on the run's summary page |
| `make audit` | pip-audit (known vulnerabilities, needs the network) | advisory, with a warning |
| `make lint-fix` | Ruff's safe fixes | – |

Run `make test-image` first, and again after a dependency change: the tools, and the packages `make audit` checks, are
the ones in that image. The optional `e5` packages are not in it, so they are not audited.

## Pre-commit hooks

`make hooks` installs them once per clone (`.pre-commit-config.yaml`). It needs uv, and Gitleaks or a running Docker. They check the
staged changes, and a finding stops the commit:

| Hook | Runs for | Time |
|---|---|---|
| Ruff | staged Python files | under 1 s |
| YAML, configuration and prompt versions | YAML files, `config.py`, `prompts.py` | about 1 s |
| Duplicated code | Python files of the app | about 8 s: it compares all modules |
| Secrets (Gitleaks) | every commit | under 1 s native, about 1 s in Docker |

- The first three are the checks of `make lint` (`scripts/check.sh`) with the versions of `uv.lock`, run by uv in
  `.venv-hooks`. The tests, the image and the reports stay in CI.
- `scripts/secrets.sh` uses the `gitleaks` on the `PATH` when it can run (version 8.19 or later; on Windows for example
  `winget install Gitleaks.Gitleaks`). If it is not installed or the system blocks it, the official Docker image is
  used, pinned by digest. With neither, the commit stops. The container sees only the repository folder, so a linked
  worktree, an index or objects outside `.git` need the native one; the commit stops otherwise.
- Made-up credentials in tests are allowed one by one in `.gitleaks.toml`, for the hook and for CI.
- CI scans the full history again, so a skipped hook does not let a secret through to an image. **A secret that was
  pushed is exposed all the same: revoke it**, removing the commit is not enough.
- To update Gitleaks, change the version and checksum in `deploy.yml` and the image in `scripts/secrets.sh` together.
- `make hooks-run` runs all hooks on all files. Gitleaks then still looks at staged changes only.
- `SKIP=duplicates git commit …` leaves one hook out; CI still runs the first three.

**Rules worth knowing**
- **Complexity:** a function may have a cyclomatic complexity of at most 15 (Ruff C901). The twelve functions already
  above it carry `# noqa: C901`. Do not add new ones; Ruff reports a `noqa` that is no longer needed.
- **Duplicates:** six or more similar lines in two modules of the app fail the check. Tests are not checked.
- **Line length** is not enforced and there is no automatic formatting.
- `tests/` has relaxed rules (`per-file-ignores`): asserts, made-up keys and imported fixtures are normal there.

**Why these tools**

| Tool | Decision |
|---|---|
| Ruff | Blocking: fast, and precise after tuning. |
| Pylint | Only R0801, which Ruff does not have. Its other checks overlap with Ruff. |
| Radon | Advisory. It also counts boolean operators and comprehensions, so it finds dense functions that C901 misses (`rank_and_present`: 56). Its maintainability index is not used: it is 0 for every large module here and says no more than the line count. |
| Vulture | Advisory. Most hits are used by a framework, a template, JavaScript or stored data; each needs a look by hand. |
| pip-audit | Advisory. A newly published advisory must not stop an unrelated deployment. |

## Findings

### Priority 1: security (fixed)

- **Vulnerable packages.** pip-audit reported advisories for Pillow 12.1.0, Flask 3.1.2 and python-dotenv 1.2.1. Now
  Pillow 13.0.0, Flask 3.1.3 and python-dotenv 1.2.2.
- **Uploads reached every image parser.** Pillow opened a customer's file with all its format readers, and the format
  was checked afterwards. Now only the JPEG, PNG and WebP decoders are tried (`app/agent/vision.py`).
- **Open:** CVE-2026-137940 (Pillow, no fixed release yet) concerns `ImageMath`, which the app does not use.

### Priority 2: overly complex functions

Average complexity is good (5.2, rank B, over about 1,200 blocks). 38 functions have rank D or worse. The first four
hold central decisions, so a mistake there is likely and expensive:

| Function | Radon | Lines | Suggested step |
|---|---|---|---|
| `dialogue.apply_turn` | 149 | 181 | One function per field or intent; it is a sequence of independent rules. |
| `search_flow.run_search` | 95 | 169 | Separate choosing the plan, running it and building the state update. |
| `ranking.score` | 84 | 128 | One scorer per kind of evidence (country, value, years, design), summed up. |
| `offers._check` | 72 | 95 | A list of small page checks, each returning its matches and conflicts. |
| `replies.results_texts` | 71 | 83 | One function per search outcome. |
| `search_flow.rank_and_present` | 56 | 87 | Move the presentation part to `presentation.py`. |
| `goal_agent.search_shops` | 52 | 101 | Separate the preconditions, the request and the observation. |

`build_graph` (1,070 lines) has the highest C901 value (199) because all graph nodes are functions nested in it. The
single nodes are mostly simple, so this is a size problem (below).

### Priority 3: large modules

| Module | Lines | Possible split |
|---|---|---|
| `app/agent/graph.py` | 1,254 | Nodes grouped by phase in modules of their own, with `build_graph` only wiring them. |
| `app/services/offers.py` | 1,021 | Providers, page checks, and facts with query building. |
| `app/services/search_flow.py` | 994 | Search, presentation, and checking one suggestion. |
| `app/agent/service.py` | 944 | Photos, results and Found, and the run of one turn. |

### Priority 4: duplicated code

Little is copied word for word: nothing of six lines or more, and four places of four to six lines.
- **The agent loop** (`run` in `search_agent`, `review_agent`, `ranking_agent`, `goal_agent`) exists four times with small
  differences: charge the budget, call the model, run the tools, turn refusals and errors into observations. Only
  short pieces are identical, but the structure is the same. One shared loop with hooks is the most useful
  refactoring here, because a fix in one loop is easily forgotten in the others.
- **The cached search** in `CommonsPictures` and the museum source shares a day-long cache with a lock.

### Priority 5: dead code

Removed: `pictures.pictures_for` (only tests used it), the constants `objective.OPEN` and `validate.STATUSES`, an unused
parameter of `lookup._linked`, and a duplicated import. Left for a decision:

| Code | Observation |
|---|---|
| `usage.PriceTable` | The app always builds it empty ("unset"), and only a test calls `parse`. Either configure prices or remove it. |
| `results_saved` (graph state) | Written in six places, never read. It is part of stored chats, so remove it with care. |
| `CatalogMemory.stats`, `ToolRegistry.specs` | Only tests use them. |
| `offers.OUTCOMES`, `schemas.title_source`, `source_url`, `mode_source` | Set or listed, never read in the code. |

`SearchCriteria.observations` and `completed` of an offer look unused but are kept on purpose for chats saved earlier.

### Priority 6: worth knowing

- **32 broad `except Exception`** in the app, mostly around providers and image work, where a failure must not end the
  chat. Most log the type of the error; new ones should too.
- **`date.today()`** uses the server's time zone. It is only used for the current year, so it matters for a few hours
  around New Year.
- **34 functions with more than five parameters**, mostly in the search and ranking steps.

The suggested order is: the shared agent loop, then `apply_turn` and `score`, then splitting `graph.py`. Each is a
change of its own, with the offline tests as the safety net.
