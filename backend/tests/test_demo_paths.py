"""End-to-end run of every demo slot and its suggested questions through the real API (fake heavy models)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.api.samples import SLOTS
from app.config import get_settings
from app.core.model_manager import LoadedModel, ModelSpec, get_model_manager, reset_model_manager
from app.tools import detect, florence, segment
from app.tools.base import reset_registry
from app.tools.vocab import LOVEDA_CLASSES

from .helpers import make_png
from .test_api import parse_sse
from .test_tools_models import FakeRunner, FakeYolo


def load_prepare_demo():
    path = Path(__file__).resolve().parents[2] / "scripts" / "prepare_demo.py"
    spec = importlib.util.spec_from_file_location("prepare_demo", path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@pytest.fixture
def demo_env(monkeypatch):
    torch = pytest.importorskip("torch")
    pd = load_prepare_demo()
    samples = get_settings().samples_dir
    monkeypatch.setattr(pd, "SAMPLES", samples)
    pd.synthetic()
    for stem in ("harbour", "airport", "farmland", "flood_area"):
        make_png(samples / f"{stem}.png", 160, 240)

    class Proc:
        def __call__(self, images, return_tensors):
            return SimpleNamespace(to=lambda dev: {"x": torch.zeros(1)})

    def net(**kw):
        lg = torch.zeros(1, 2, 16, 16)
        lg[0, 0, :, :8] = 5
        lg[0, 1, :, 8:] = 5
        return SimpleNamespace(logits=lg)

    onehot = torch.zeros(2, len(LOVEDA_CLASSES))
    onehot[0, 1] = 1
    onehot[1, 3] = 1
    mm = get_model_manager()
    for key, obj, extra in (
        (detect.MODEL_KEY, FakeYolo(), {"names": FakeYolo.names}),
        (segment.MODEL_KEY, net, {"processor": Proc(), "onehot": onehot}),
        (florence.MODEL_KEY, FakeRunner(), {}),
    ):
        mm.register(
            ModelSpec(
                key,
                key,
                "t",
                lambda o=obj, e=extra: LoadedModel(o, "fake", "0", False, "cpu", e),
                lambda: (False, ""),
            )
        )
        mm.unload(key)
    yield samples
    for f in samples.iterdir():
        f.unlink()
    reset_model_manager()
    reset_registry()


def test_every_demo_slot_and_question_runs(client, demo_env):
    slots = {s["id"]: s for s in client.get("/api/samples").json()}
    assert all(s["available"] for s in slots.values()), {
        k: v["missing"] for k, v in slots.items() if not v["available"]
    }
    ran = 0
    for slot in SLOTS:
        opened = client.post(f"/api/samples/{slot['id']}/open")
        assert opened.status_code == 200, (slot["id"], opened.text)
        body = opened.json()
        assert body["image"]["kind"] == slot["kind"] or slot["kind"] == "rgb"
        if slot["id"] in ("city_growth", "sar_flood"):
            assert body["before_image"] is not None
        for question in body["suggested_questions"]:
            r = client.post(
                "/api/chat",
                json={
                    "question": question,
                    "image_id": body["image"]["id"],
                    "before_image_id": body["before_image"]["id"] if body["before_image"] else None,
                },
            )
            events = parse_sse(r.text)
            names = [n for n, _ in events]
            ctx = f"{slot['id']}: {question}"
            assert "error" not in names, (ctx, events[-1])
            assert names[-1] == "answer_done", ctx
            done = dict(events)["answer_done"]
            assert done["numbers_grounded"] is True and done["answer"].strip(), ctx
            finished = [d for n, d in events if n == "tool_finished"]
            ok_tools = [d for d in finished if d["status"] == "ok"]
            assert ok_tools or dict(events)["plan_created"]["unanswerable"], (ctx, json.dumps(finished)[:400])
            ran += 1
    assert ran >= 30
