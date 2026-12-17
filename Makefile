-include .env
APP_PORT ?= 5000

.PHONY: start stop restart logs build test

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

test:
	docker compose run --rm web sh -c "pip install -q --user --no-warn-script-location -r requirements-dev.txt && python -m pytest -q"
