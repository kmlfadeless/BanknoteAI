-include .env
APP_PORT ?= 5000

.PHONY: start stop restart logs build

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
