-include .env
APP_PORT ?= 5000

.PHONY: start stop restart logs build test test-image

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

test:
	sh scripts/test-offline.sh
