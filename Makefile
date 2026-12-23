.DEFAULT_GOAL := help
BACKEND := cd backend &&

.PHONY: help env up up-all down install migrate api worker corpus lint typecheck test test-integration check

help: ## List the available commands
	@grep -hE '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "%-18s %s\n", $$1, $$2}'

env: ## Create .env with random local passwords (never overwrites)
	@test ! -f .env || { echo ".env already exists"; exit 1; }
	@python3 -c "import re,secrets,pathlib; t=pathlib.Path('.env.example').read_text(); p=pathlib.Path('.env'); p.touch(0o600); p.write_text(re.sub(r'=change-me', lambda _: '='+secrets.token_hex(16), t))"
	@echo "Created .env"

up: ## Start Redis, PostgreSQL and Neo4j
	docker compose up -d --wait

up-all: ## Start the databases, run migrations and start the API in Docker
	docker compose --profile app up -d --build --wait

down: ## Stop the containers (data is kept)
	docker compose --profile app down

install: ## Install the backend and its development tools
	$(BACKEND) uv sync --extra ml

migrate: ## Apply database migrations
	$(BACKEND) uv run alembic upgrade head

api: ## Run the API on the host with auto-reload
	$(BACKEND) uv run uvicorn researchmate.api.app:create_app --factory --reload --no-access-log

worker: ## Run the ingestion worker on the host
	$(BACKEND) uv run python -m researchmate.ingestion.worker

corpus: ## Load 28 arXiv papers on fraud and credit risk (needs a running worker)
	$(BACKEND) uv run python -m researchmate.tools.corpus

lint: ## Check style and formatting
	$(BACKEND) uv run ruff check . && uv run ruff format --check .

typecheck: ## Run mypy in strict mode
	$(BACKEND) uv run mypy

test: ## Run unit tests (no services needed)
	$(BACKEND) uv run pytest -m "not integration"

test-integration: ## Run integration tests (needs `make up`)
	$(BACKEND) uv run pytest -m integration

check: lint typecheck test ## Everything that needs no services
