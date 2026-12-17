.PHONY: install models up down logs ingest agent test lint format

install:
	uv sync --extra tracing

models:
	ollama pull nomic-embed-text
	ollama pull qwen3.6:35b-a3b

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

ingest:
	uv run fde-ingest

agent:
	uv run fde-agent "$(Q)"

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
