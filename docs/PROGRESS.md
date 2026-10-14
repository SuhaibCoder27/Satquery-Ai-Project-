# Progress log

## Phase 0 - Scaffold (done)
- FastAPI app (`backend/app`): settings with `lite`/`gpu`/`auto` profile, structured logging, error envelope,
  SQLModel tables (images, sessions, turns, tool runs, overlays), `ModelManager` (lazy load, status, latency),
  tool contract + registry, `/health`.
- Frontend: Vite + React + TS + Tailwind with theme tokens and empty three-panel layout; builds, lints, type-checks.
- PowerShell scripts (setup/dev/test/lint/download_models) and Makefile; README with Windows + Linux + Ollama setup.
- Tests: 5 passing; ruff, mypy, eslint, tsc clean.
