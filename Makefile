# SatQuery AI - Linux/macOS helpers. On Windows use the PowerShell scripts in ./scripts.
PY := .venv/bin/python

.PHONY: setup setup-ml dev test lint models demo

setup:
	python3.11 -m venv .venv
	$(PY) -m pip install --upgrade pip
	cd backend && ../$(PY) -m pip install -e ".[dev]"
	[ -f .env ] || cp .env.example .env
	cd frontend && npm install

setup-ml: setup
	$(PY) -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	cd backend && ../$(PY) -m pip install -e ".[dev,ml]"

models:
	cd backend && ../$(PY) -m app.scripts.download_models

dev:
	@trap 'kill 0' INT TERM; \
	(cd backend && ../$(PY) -m uvicorn app.main:app --reload --port 8000) & \
	(cd frontend && npm run dev) & \
	wait

demo:
	SATQUERY_DEMO_MODE=true $(MAKE) dev

test:
	cd backend && ../$(PY) -m pytest
	cd frontend && npm run typecheck

lint:
	cd backend && ../$(PY) -m ruff check . && ../$(PY) -m ruff format --check . && ../$(PY) -m mypy app
	cd frontend && npm run lint && npm run typecheck
