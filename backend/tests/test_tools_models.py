"""Model-backed tools with fake/tiny models: no downloads, no GPU. Verifies weights detection and fallbacks."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from app.config import get_settings
from app.core.model_manager import LoadedModel, ModelSpec, get_model_manager, reset_model_manager
from app.geo.store import get_image_store
from app.tools import detect, florence, segment
from app.tools.base import ToolError, get_registry, reset_registry

from .helpers import make_png, make_rgb_tif, make_s2_tif, make_sar_tif


def add(path) -> str:
    return get_image_store().add_file(path).id


@pytest.fixture
def fake_model():
    """Install a fake model under a key for the duration of a test; restore real specs afterwards."""

    def install(key, obj, name="fake", finetuned=False, extra=None):
        mm = get_model_manager()
        mm.register(
            ModelSpec(
                key,
                key,
                "test",
                lambda: LoadedModel(obj, name, "0", finetuned, "cpu", extra or {}),
                lambda: (False, ""),
            )
        )
        mm.unload(key)

    yield install
    reset_model_manager()
    reset_registry()


class _Arr:
    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)


class _Obb:
    def __init__(self, a):
        self.xywhr, self.conf, self.cls = _Arr(a[:, :5]), _Arr(a[:, 5]), _Arr(a[:, 6])

    def __len__(self):
        return len(self.conf)


class FakeYolo:
    """Returns one ship box at the centre of each tile, plus a tank in tile 0 only."""

    names = {0: "plane", 1: "ship", 2: "storage tank"}

    def __init__(self):
        self.calls = 0

    def predict(self, img, **kw):
        h, w = img.shape[:2]
        rows = [(w / 2, h / 2, 40.0, 20.0, 0.3, 0.9, 1)]
        if self.calls == 0:
            rows.append((60.0, 60.0, 30.0, 30.0, 0.0, 0.6, 2))
        self.calls += 1
        a = np.array(rows)
        return [SimpleNamespace(obb=_Obb(a))]


def test_registry_has_all_tools():
    reset_registry()
    names = get_registry().names()
    assert set(names) == {
        "describe_scene", "answer_visual_question", "detect_objects", "segment_land_cover",
        "spectral_index", "detect_change", "map_flood_sar",
    }  # fmt: skip
    block = get_registry().prompt_block()
    assert all(n in block for n in names)
    st = {r["key"]: r for r in get_model_manager().status()}
    assert {"yolo_obb", "segformer", "florence2", "change_net", "flood_net"} <= set(st)
    assert all(r["weights"] == "pretrained" and not r["loaded"] for r in st.values())


def test_detect_counts_dedup_and_filter(tmp_path, fake_model):
    iid = add(make_png(tmp_path / "big.png", 1000, 2200))  # tiles of 1024 with overlap -> several windows
    yolo = FakeYolo()
    fake_model(detect.MODEL_KEY, yolo, extra={"names": FakeYolo.names})
    r = detect.DetectTool().run(iid)
    assert r.metrics["total"] == sum(r.metrics["counts"].values())
    assert r.metrics["tiles_processed"] > 1 and r.metrics["counts"]["ship"] >= 1
    assert any("Pretrained" in lim for lim in r.limitations) and r.used_finetuned is False
    assert r.overlays[0].kind == "geojson" and str(r.metrics["total"]) in r.summary
    # class filter with a synonym
    yolo.calls = 0
    r2 = detect.DetectTool().run(iid, classes=["boats"])
    assert set(r2.metrics["counts"]) == {"ship"} and r2.metrics["class_filter"] == ["ship"]
    with pytest.raises(ToolError, match="Unknown object class"):
        detect.DetectTool().run(iid, classes=["unicorn"])


def test_detect_warns_on_coarse_resolution_and_rejects_sar(tmp_path, fake_model):
    fake_model(detect.MODEL_KEY, FakeYolo(), extra={"names": FakeYolo.names})
    r = detect.DetectTool().run(add(make_rgb_tif(tmp_path / "c.tif", pixel=10.0)))
    assert any("10.0 m/px" in lim for lim in r.limitations)
    with pytest.raises(ToolError, match="SAR"):
        detect.DetectTool().run(add(make_sar_tif(tmp_path / "s.tif")))


def test_ade_lookup_maps_keywords():
    lut = segment._ade_lookup(
        {0: "wall", 1: "building, edifice", 2: "sky", 3: "tree", 4: "road, route", 5: "water", 6: "grass"}
    )
    assert lut.tolist() == [1, 1, 0, 5, 2, 3, 6]


def test_segment_percentages_with_fake_model(tmp_path, fake_model):
    torch = pytest.importorskip("torch")
    from app.tools.vocab import LOVEDA_CLASSES

    iid = add(make_rgb_tif(tmp_path / "seg.tif", 64, 96, pixel=10.0))

    class Proc:
        def __call__(self, images, return_tensors):
            return SimpleNamespace(to=lambda dev: {"x": torch.zeros(1)})

    def net(**kw):  # left half "building" logits, right half "water" logits (2 fake ADE labels)
        lg = torch.zeros(1, 2, 16, 16)
        lg[0, 0, :, :8] = 5
        lg[0, 1, :, 8:] = 5
        return SimpleNamespace(logits=lg)

    onehot = torch.zeros(2, len(LOVEDA_CLASSES))
    onehot[0, 1] = 1  # building
    onehot[1, 3] = 1  # water
    fake_model(segment.MODEL_KEY, net, extra={"processor": Proc(), "onehot": onehot})
    r = segment.SegmentTool().run(iid)
    pct = r.metrics["percent_by_class"]
    assert pct["building"] == pytest.approx(50.0, abs=1.5) and pct["water"] == pytest.approx(50.0, abs=1.5)
    assert r.metrics["hectares_by_class"]["water"] == pytest.approx(64 * 96 * 100 / 10_000 / 2, rel=0.03)
    r2 = segment.SegmentTool().run(iid, classes=["lake"])
    assert r2.summary.startswith("Land cover: water")
    assert r2.overlays[0].legend and {x.label for x in r2.overlays[0].legend} == {"water"}


class FakeRunner:
    def __init__(self):
        self.prompts = []

    def generate(self, prompt, rgb, max_new_tokens=128):
        self.prompts.append(prompt)
        return "</s><s>raw</s>"

    def text(self, raw):
        return "An aerial view of a harbour."

    def parse(self, raw, task, size):
        w, h = size
        return {"bboxes": [[0, 0, w / 2, h / 2]], "labels": ["ship"]}


def test_describe_and_vqa_with_fake_florence(tmp_path, fake_model):
    iid = add(make_rgb_tif(tmp_path / "f.tif", 64, 96, pixel=2.0))
    runner = FakeRunner()
    fake_model(florence.MODEL_KEY, runner, name="Florence-2-base")
    d = florence.DescribeSceneTool().run(iid, detail="brief")
    assert d.summary == "An aerial view of a harbour." and runner.prompts[0] == "<CAPTION>"
    v = florence.VQATool().run(iid, question="Is there a harbour?", ground_phrase="ship")
    assert v.metrics["scene_caption"] and "unreliable" in v.limitations[0]
    assert v.metrics["grounded_boxes"] == 1 and v.overlays[0].layer_type == "boxes"
    with pytest.raises(ToolError):
        florence.VQATool().run(iid, question=" ")
    with pytest.raises(ToolError, match="detail"):
        florence.DescribeSceneTool().run(iid, detail="huge")


def test_finetuned_weights_detected_and_used(tmp_path):
    torch = pytest.importorskip("torch")
    from app.tools.change import ChangeTool
    from app.tools.flood import FloodTool
    from app.tools.nets import SiameseUNet, UNet

    reset_model_manager()
    reset_registry()
    models = get_settings().models_dir
    (models / "change_levircd").mkdir(parents=True, exist_ok=True)
    (models / "sar_flood_sen1floods11").mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": SiameseUNet(3, 1, 4).state_dict(), "in_ch": 3, "base": 4, "version": "t"},
        models / "change_levircd" / "model.pt",
    )
    torch.save(
        {"state_dict": UNet(2, 1, 4).state_dict(), "in_ch": 2, "base": 4, "version": "t"},
        models / "sar_flood_sen1floods11" / "model.pt",
    )
    try:
        get_registry()
        status = {r["key"]: r for r in get_model_manager().status()}
        assert status["change_net"]["weights"] == "fine-tuned" and status["flood_net"]["finetuned"]
        before, after = (
            add(make_rgb_tif(tmp_path / "b.tif", 64, 64)),
            add(make_rgb_tif(tmp_path / "a.tif", 64, 64)),
        )
        r = ChangeTool().run(after, before_image_id=before)
        assert (
            r.used_finetuned and r.metrics["method"] == "Siamese U-Net" and r.model_name.startswith("Siamese")
        )
        r2 = ChangeTool().run(after, before_image_id=before, method="baseline")
        assert not r2.used_finetuned
        sar = add(make_sar_tif(tmp_path / "s.tif", 64, 96))
        f = FloodTool().run(sar)
        assert f.used_finetuned and f.metrics["threshold_method"] == "U-Net"
        assert not FloodTool().run(sar, method="baseline").used_finetuned
    finally:
        for p in (models / "change_levircd" / "model.pt", models / "sar_flood_sen1floods11" / "model.pt"):
            p.unlink(missing_ok=True)
        reset_model_manager()
        reset_registry()


def test_model_status_endpoint_registry_lazy(tmp_path):
    reset_model_manager()
    reset_registry()
    get_registry()
    assert all(not r["loaded"] for r in get_model_manager().status())
    _ = make_s2_tif  # keep helper import used
