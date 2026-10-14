from __future__ import annotations

import pytest

from app.config import get_settings
from app.core.model_manager import LoadedModel, ModelManager, ModelSpec
from app.tools.base import Tool, ToolRegistry, ToolResult


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["profile"] == "lite"


def test_settings_dirs_created():
    s = get_settings()
    assert s.uploads_dir.exists() and s.overlays_dir.exists()
    assert s.db_url.startswith("sqlite:///")


def test_unknown_route_uses_error_envelope(client):
    r = client.get("/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "http_error"


class _Echo(Tool):
    name = "echo"
    description = "Echo for tests."
    input_schema = {"type": "object", "properties": {"text": {"type": "string"}}}

    def _execute(self, image_ref, **args):
        return ToolResult(summary=f"{image_ref}:{args.get('text', '')}")


def test_registry_and_latency():
    reg = ToolRegistry()
    reg.register(_Echo())
    with pytest.raises(ValueError):
        reg.register(_Echo())
    res = reg.get("echo").run("img1", text="hi")
    assert res.summary == "img1:hi"
    assert res.latency_ms >= 0
    assert "echo(text: string)" in reg.prompt_block()
    with pytest.raises(KeyError):
        reg.get("missing")


def test_model_manager_lazy_load_and_status():
    calls = []

    def loader():
        calls.append(1)
        return LoadedModel(obj=object(), name="m", version="1", finetuned=False)

    mm = ModelManager()
    mm.register(ModelSpec("m", "Model", "test", loader, lambda: (False, "models/m")))
    assert mm.status()[0]["loaded"] is False
    mm.get("m")
    mm.get("m")
    assert len(calls) == 1
    mm.record("m", 10.0)
    row = mm.status()[0]
    assert row["loaded"] and row["weights"] == "pretrained" and row["avg_latency_ms"] == 10.0
