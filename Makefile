-include .env
APP_PORT ?= 5000

.PHONY: start stop restart logs build test test-integration test-llm test-image knowledge

start:
	docker compose up -d --build
	@echo App is running at http://localhost:$(APP_PORT)

stop:
	docker compose down

restart: stop start

logs:
	docker compose logs -f

build:
	docker compose build

# Tests run offline: no .env, no internet, a throwaway database (scripts/test-offline.sh). Build the image first.
test-image:
	docker build -f tests/Dockerfile -t banknoteai-test .

# Isolated offline unit tests (no graph run, service, web app or database).
test:
	sh scripts/test-offline.sh -m "not integration and not llm"

# The offline integration tests (graph, chat service, web app, a throwaway database).
test-integration:
	sh scripts/test-offline.sh -m integration

# Live model tests through OpenRouter: only when invoked, at most 50 real requests over all runs (never in CI).
test-llm:
	sh scripts/test-live.sh

# Validate the reference data (app/knowledge/data) and build the retrieval index, offline (no .env, no network).
knowledge:
	docker run --rm --network none -v "$(CURDIR):/app" -v "$(CURDIR)/tests/empty.env:/app/.env:ro" -w /app \
		-e BANKNOTEAI_NO_DOTENV=1 -e HF_HUB_OFFLINE=1 banknoteai-test python -m app.knowledge.build
