ifeq ($(filter test test-unit test-integration api-fixtures test-llm test-llm-extended,$(MAKECMDGOALS)),)
-include .env
endif
APP_PORT ?= 5000

.PHONY: help start stop restart logs build test test-unit test-integration api-fixtures test-llm llm-budget llm-budget-reset test-image \
	knowledge lock lint typecheck lint-fix quality-report secrets audit review review-checks hooks hooks-run

# List the commands. Printed by make itself ($(info)): no shell needed, so it also works in cmd.exe on Windows.
help:
	$(info Usage: make <command>)
	$(info )
	$(info App)
	$(info - start             Build and start the app with Docker Compose (http://localhost:$(APP_PORT)))
	$(info - stop              Stop the app)
	$(info - restart           Stop, then start the app)
	$(info - logs              Follow the app's logs)
	$(info - build             Build the Docker images)
	$(info )
	$(info Tests (build the test image first))
	$(info - test-image        Build the test image (banknoteai-test))
	$(info - test              All offline tests, unit and integration: no .env, no internet)
	$(info - test-unit         Only the unit tests)
	$(info - test-integration  Only the integration tests: graph, chat service, web app, throwaway database)
	$(info - api-fixtures      Write the synthetic /api/ responses to tests/fixtures/api (for the app's tests))
	$(info - test-llm          Live model tests through OpenRouter: explicit only, within the daily and per-run limits)
	$(info - compare-prompts   Compare prompt versions from saved evaluation reports: REPORTS="A.json B.json")
	$(info - llm-budget        Live test budget: today's usage, remaining, limits, lifetime tokens and cost)
	$(info - llm-budget-reset  Renew today's live test allowance by hand: make llm-budget-reset CONFIRM=yes)
	$(info )
	$(info Code quality (in the test image; docs/code-quality.md))
	$(info - review            Every quality and security check below, without the tests; changes no file)
	$(info - hooks             Install the pre-commit hooks for this clone, once; needs uv on this machine)
	$(info - hooks-run         Run the hooks on all files)
	$(info - lint              Blocking in CI: Ruff, duplicated code, types, configuration and prompts, offline)
	$(info - typecheck         Only the types (mypy), a part of lint)
	$(info - lint-fix          Let Ruff fix what it can fix safely)
	$(info - quality-report    Advisory: complexity, module size, possibly unused code, short duplicates)
	$(info - secrets           Blocking in CI: secrets in the whole history and in uncommitted changes; Gitleaks or Docker)
	$(info - audit             Advisory in CI: known vulnerabilities of the installed packages (needs the network))
	$(info )
	$(info Data)
	$(info - knowledge         Validate the reference data and build the retrieval index, offline)
	$(info )
	$(info Dependencies)
	$(info - lock              Update uv.lock after a change in pyproject.toml, uv runs in Docker; e.g. make lock ARGS="--upgrade-package flask")
	$(info - renovate-check    Validate the Renovate configuration (docs/dependencies.md))
	$(info - help              Show this list)
	@exit 0

start:
	docker compose up -d --build
	@echo App is running at http://localhost:$(APP_PORT)

stop:
	docker compose down

# One after the other, also with `make -j`.
restart:
	$(MAKE) --no-print-directory stop
	$(MAKE) --no-print-directory start

logs:
	docker compose logs -f

build:
	docker compose build

# Tests run offline: no .env, no internet, a throwaway database (scripts/test-offline.sh). Build the image first.
test-image:
	docker build --target test -t banknoteai-test .

# Native Windows Make may start without Git Bash or Docker Desktop on PATH.
ifeq ($(OS),Windows_NT)
test test-unit test-integration test-llm llm-budget llm-budget-reset: export PATH := $(PATH);$(LOCALAPPDATA)\Programs\DockerDesktop\resources\bin;C:\Program Files\Git\bin
endif

# The complete offline suite, as in CI: everything but the live model tests (`make test-llm`).
test:
	sh scripts/test-offline.sh

# Isolated offline unit tests (no graph run, service, web app or database).
test-unit:
	sh scripts/test-offline.sh -m "not integration and not llm"

# The offline integration tests (graph, chat service, web app, a throwaway database).
test-integration:
	sh scripts/test-offline.sh -m integration

api-fixtures:
	sh scripts/test-offline.sh tests/test_api_contract.py --export-api-fixtures

# Live model tests through OpenRouter: only when invoked, within limits.live_tests of config.yaml or config.local.yaml
# (never in CI). Exit code 10: the budget stopped the run and nothing failed functionally.
test-llm:
	sh scripts/test-live.sh

# The live test budget (tests/live/budget.py), offline in the test image: no key, no network. A reset renews
# today's allowance only on CONFIRM=yes and is recorded.
LIVE_BUDGET_RUN = docker run --rm --network none -v "$(CURDIR):/app" -w /app -e BANKNOTEAI_NO_DOTENV=1 \
	banknoteai-test python -m tests.live.budget

# Git Bash would rewrite the container paths ("/app") into Windows paths; no effect elsewhere.
llm-budget llm-budget-reset: export MSYS_NO_PATHCONV := 1

llm-budget:
	$(LIVE_BUDGET_RUN) show

llm-budget-reset:
	$(LIVE_BUDGET_RUN) reset --confirm "$(CONFIRM)"

# Static analysis with the tools of the test image, on the mounted working copy (scripts/check.sh, settings in
# pyproject.toml). Rebuild the test image after a change of the dependencies: `audit` checks what is installed in it.
lint typecheck lint-fix quality-report audit review-checks: export MSYS_NO_PATHCONV := 1
CHECK_RUN = docker run --rm -v "$(CURDIR):/app" -w /app

lint:
	$(CHECK_RUN) --network none banknoteai-test sh scripts/check.sh lint

typecheck:
	$(CHECK_RUN) --network none banknoteai-test sh scripts/check.sh types

lint-fix:
	$(CHECK_RUN) --network none -e RUFF_NO_CACHE=true banknoteai-test ruff check . --fix

quality-report:
	$(CHECK_RUN) --network none banknoteai-test sh scripts/check.sh report

audit:
	$(CHECK_RUN) banknoteai-test sh scripts/check.sh audit

secrets:
	sh scripts/secrets.sh all

# Everything that is checked without running the app or its tests. --keep-going: every check runs, also after one that
# failed; the exit code is that of `lint` and `secrets`. As in CI, known vulnerabilities (`audit`) and the quality report
# are shown and fail nothing.
review:
	@$(MAKE) --no-print-directory --keep-going review-checks

review-checks: lint secrets quality-report
	-$(CHECK_RUN) banknoteai-test sh scripts/check.sh audit

# Git hooks: the same checks before a commit (.pre-commit-config.yaml), with the local uv instead of Docker.
ifeq ($(OS),Windows_NT)
hooks hooks-run secrets: export PATH := $(PATH);C:\Program Files\Git\bin
endif
hooks:
	sh scripts/hooks.sh install

hooks-run:
	sh scripts/hooks.sh all

# Validate the reference data (app/knowledge/data) and build the retrieval index, offline (no .env, no network).
knowledge:
	docker run --rm --network none -v "$(CURDIR):/app" -v "$(CURDIR)/tests/empty.env:/app/.env:ro" -w /app \
		-e BANKNOTEAI_NO_DOTENV=1 -e HF_HUB_OFFLINE=1 banknoteai-test python -m app.knowledge.build

# Dependencies: uv from the Dockerfile's `uv` stage, so no local uv is needed. Existing versions are kept unless ARGS
# asks for an upgrade. Rebuild the images afterwards (make build, make test-image).
lock: export MSYS_NO_PATHCONV := 1
lock:
	docker build --target uv -t banknoteai-uv .
	docker run --rm -v "$(CURDIR):/app" banknoteai-uv uv lock $(ARGS)

# Check .github/renovate.json5 with the official validator (needs the network to get the image). `latest`, as the hosted app.
.PHONY: renovate-check
renovate-check: export MSYS_NO_PATHCONV := 1
renovate-check:
	docker run --rm --pull always --network none -v "$(CURDIR)/.github:/work/.github:ro" -w /work ghcr.io/renovatebot/renovate:latest \
		renovate-config-validator --strict --no-global .github/renovate.json5

# Compare prompt versions on identical scenarios, from saved reports of test-llm-extended (docs/prompts.md): no model
# calls. make compare-prompts REPORTS="tests/live/extended/reports/A.json tests/live/extended/reports/B.json"
.PHONY: compare-prompts
compare-prompts: export MSYS_NO_PATHCONV := 1
compare-prompts:
	$(CHECK_RUN) --network none -e BANKNOTEAI_NO_DOTENV=1 banknoteai-test python -m tests.live.extended.compare $(REPORTS)

.PHONY: test-llm-extended
EXTENDED_GROUPS := visual historical territories ambiguous denominations discovery dialogue
ifeq ($(OS),Windows_NT)
test-llm-extended: export PATH := $(PATH);$(LOCALAPPDATA)\Programs\DockerDesktop\resources\bin;C:\Program Files\Git\bin
endif
test-llm-extended:
	$(if $(word 2,$(GROUP)),$(error Choose one GROUP))
	$(if $(filter-out $(EXTENDED_GROUPS),$(GROUP)),$(error Unknown GROUP. Choose $(EXTENDED_GROUPS)))
	sh scripts/test-live.sh -o python_files=cases.py -k "test_extended$(if $(strip $(GROUP)), and $(strip $(GROUP)))" --tb=no --show-capture=no
