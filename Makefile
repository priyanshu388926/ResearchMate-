.DEFAULT_GOAL := help
BACKEND := cd backend &&
FRONTEND := cd frontend &&

.PHONY: help env up up-all corpus-docker down install migrate api worker web corpus lint lint-backend lint-frontend typecheck typecheck-backend typecheck-frontend test test-backend test-frontend test-integration test-browser check evaluate evaluate-answers report

help: ## List the available commands
	@grep -hE '^[a-z0-9-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "%-18s %s\n", $$1, $$2}'

env: ## Create .env with random local passwords (never overwrites)
	@test ! -f .env || { echo ".env already exists"; exit 1; }
	@python3 -c "import re,secrets,pathlib; t=pathlib.Path('.env.example').read_text(); p=pathlib.Path('.env'); p.touch(0o600); p.write_text(re.sub(r'=change-me', lambda _: '='+secrets.token_hex(16), t))"
	@echo "Created .env"

up: ## Start Redis, PostgreSQL and Neo4j
	docker compose up -d --wait

up-all: ## Start everything in Docker: http://localhost:3000
	docker compose --profile app up -d --build --wait

corpus-docker: ## Load the demonstration papers after `make up-all`
	docker compose --profile app exec worker python -m researchmate.tools.corpus

down: ## Stop the containers (data is kept)
	docker compose --profile app down

install: ## Install the backend, the frontend and their development tools
	$(BACKEND) uv sync --extra ml --extra eval
	$(FRONTEND) npm ci

migrate: ## Apply database migrations
	$(BACKEND) uv run alembic upgrade head

api: ## Run the API on the host with auto-reload
	$(BACKEND) uv run uvicorn researchmate.api.app:create_app --factory --reload --no-access-log

worker: ## Run the ingestion worker on the host
	$(BACKEND) uv run python -m researchmate.ingestion.worker

web: ## Run the web interface on the host: http://localhost:5173
	$(FRONTEND) npm run dev

corpus: ## Load 28 arXiv papers on fraud and credit risk (needs a running worker)
	$(BACKEND) uv run python -m researchmate.tools.corpus

lint: lint-backend lint-frontend ## Check style and formatting
lint-backend:
	$(BACKEND) uv run ruff check . && uv run ruff format --check .
lint-frontend:
	$(FRONTEND) npm run lint

typecheck: typecheck-backend typecheck-frontend ## Check types: mypy in strict mode, and TypeScript
typecheck-backend:
	$(BACKEND) uv run mypy
typecheck-frontend:
	$(FRONTEND) npm run typecheck

test: test-backend test-frontend ## Run unit tests (no services needed)
test-backend:
	$(BACKEND) uv run pytest -m "not integration"
test-frontend:
	$(FRONTEND) npm test

test-integration: ## Run integration tests (needs `make up`)
	$(BACKEND) uv run pytest -m integration

test-browser: ## Run browser tests with stand-in models (needs `make up`)
	$(FRONTEND) npx playwright install chromium && npm run e2e

check: lint typecheck test ## Everything that needs no services

evaluate: ## Run E1 to E5, the reworded questions and the support check, then write the report (needs `make corpus`)
	$(BACKEND) uv run python -m researchmate.evaluation retrieval
	$(BACKEND) uv run python -m researchmate.evaluation robustness
	$(BACKEND) uv run python -m researchmate.evaluation checks
	$(MAKE) report

evaluate-answers: ## Test answers, Ragas scores and planted instructions (needs a language model)
	$(BACKEND) uv run python -m researchmate.evaluation answers
	$(BACKEND) uv run python -m researchmate.evaluation ragas
	$(BACKEND) uv run python -m researchmate.evaluation attacks
	$(MAKE) report

report: ## Write evaluation/report.md and its charts from the raw results
	$(BACKEND) uv run python -m researchmate.evaluation report
