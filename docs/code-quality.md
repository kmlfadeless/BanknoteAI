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
- The Gitleaks version is only in `scripts/secrets.sh`; CI reads it from there and Renovate updates it
  ([dependencies.md](dependencies.md)).
- `make hooks-run` runs all hooks on all files. Gitleaks then still looks at staged changes only.
- `SKIP=duplicates git commit …` leaves one hook out; CI still runs the first three.

**Rules worth knowing**
- **Complexity:** a function may have a cyclomatic complexity of at most 15 (Ruff C901). No function
  in `app/` is above it. Do not add a `# noqa: C901`; split the function instead.
- **Duplicates:** six or more similar lines in two modules of the app fail the check. Tests are not checked.
- **Line length** is not enforced and there is no automatic formatting.
- `tests/` has relaxed rules (`per-file-ignores`): asserts, made-up keys and imported fixtures are normal there.

**Why these tools**

| Tool | Decision |
|---|---|
| Ruff | Blocking: fast, and precise after tuning. |
| Pylint | Only R0801, which Ruff does not have. Its other checks overlap with Ruff. |
| Radon | Advisory. It also counts boolean operators and comprehensions, so it finds dense functions that C901 misses (`run_search`: C901 15, Radon 51). Its maintainability index is not used: it is 0 for every large module here and says no more than the line count. |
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

Average complexity is good (5.0, rank A). 35 functions have rank D or worse. The densest:

| Function | Radon | Lines | Suggested step |
|---|---|---|---|
| `search_flow.run_search` | 51 | 98 | None for now: it shows the order of one search turn (D42). |

`build_graph` (done) had the highest C901 value (205, over 1,092 lines) because all graph nodes were functions nested in
it. It now only wires them (value 5, 84 lines). Of the functions that came out of it, the densest are
`currency.browse_currency` (Radon 38), `currency.name_currency` (24), `routing.route_start` (23, a flat list of buttons)
and `search.name_items` (22).

The processing of a message (done) is one function per rule, called in order:

| Function | Radon | C901 | Lines |
|---|---|---|---|
| `dialogue.apply_turn` | 149 -> 22 | 43 -> 7 | 181 -> 46 |
| `messages.apply_message` | 57 -> 9 | 14 -> 2 | 71 -> 22 |

The densest extracted rules are `examples_wanted` (18), `answered_fields` and `with_places` (17 each): conditions that
belong together. `dialogue._next_mode` (34, C901 11) was already a function of its own and is unchanged.

`ranking.score` (done) is one function per kind of evidence, which add to a shared `Tally`: Radon 84 -> 8, C901 42 -> 4,
128 -> 23 lines. The densest is `hypothesis_evidence` (17).

The search turn (done) is split into steps, and ranking and presenting moved to `app/services/search_results.py`:

| Function | Radon | C901 | Lines |
|---|---|---|---|
| `run_search` | 95 -> 51 | 31 -> 15 | 169 -> 98 |
| `rank_and_present` | 56 -> 24 | 14 -> 5 | 87 -> 46 |
| `rank_with_agent` | 46 -> 24 | 11 -> 8 | 67 -> 36 |

The shop search and the text of a result list (done) stay in their modules, as functions:

| Function | Radon | C901 | Lines | Now |
|---|---|---|---|---|
| `offers._check` | 72 -> 14 | 30 -> 8 | 95 -> 21 | one function per kind of evidence, then `_grade` |
| `GoalJob.search_shops` | 52 -> 12 | 19 -> 10 | 101 -> 49 | query, earlier search, checking it again, request |
| `replies.results_texts` | 71 -> 5 | 20 -> 2 | 83 -> 8 | a theme's examples, one item's matches, shared lines |

The densest extracted functions are `_identification_texts` (19), `_year_evidence` (16) and `_shop_query` (15).

### Priority 3: large modules

| Module | Lines | Possible split |
|---|---|---|
| `app/services/offers.py` | 1,052 | Providers, page checks, and facts with query building. |
| `app/agent/service.py` | 944 | Photos, results and Found, and the run of one turn. |

`app/agent/graph.py` (done, 1,280 lines) is now 115 lines, with the nodes in `app/agent/nodes/` (seven modules, 51 to
201 lines) and the conditional edges in `app/agent/routing.py` (235). `app/services/search_flow.py` (done, 994 lines) is
now 691, with ranking and presentation in `search_results.py` (415).

### Priority 4: duplicated code

Little is copied word for word: nothing of six lines or more, and four places of four to six lines.
- **The agent loop** (done) existed four times with small differences. The search, review, ranking and goals agents now
  share `app/agent/tool_loop.py`; what is specific to an agent stays in its `run`. Radon complexity of `run`: search
  21 -> 12, review 19 -> 9, ranking 29 -> 20, goals 39 -> 15.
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
- **45 functions with more than five parameters**, mostly in the search and ranking steps.

The planned splits of complex functions are done; the large modules above are the next candidates.
