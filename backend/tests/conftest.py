"""Test configuration: isolated data/models dirs, LLM disabled by default, heavy models mocked."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="satquery_test_"))
os.environ["SATQUERY_DATA_DIR"] = str(_TMP / "data")
os.environ["SATQUERY_MODELS_DIR"] = str(_TMP / "models")
os.environ["SATQUERY_EVALUATION_DIR"] = str(_TMP / "evaluation")
os.environ["SATQUERY_PROFILE"] = "lite"
os.environ["SATQUERY_USE_LLM_ROUTER"] = "false"
os.environ["SATQUERY_USE_LLM_COMPOSER"] = "false"
os.environ["SATQUERY_DEMO_MODE"] = "false"
os.environ["SATQUERY_LIVE_SCHEDULER_ENABLED"] = "false"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _database() -> None:
    from app.db.session import init_db

    init_db()


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def client() -> TestClient:
    from app.main import app

    with TestClient(app) as c:
        yield c  # type: ignore[misc]
