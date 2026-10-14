"""Training notebooks: valid JSON, syntactically valid code, and consistent with the app's expectations."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

NB_DIR = Path(__file__).resolve().parents[2] / "notebooks"
NAMES = [
    "01_yolo11_obb_dota.ipynb",
    "02_florence2_lora_rsvqa_rsicd.ipynb",
    "03_segformer_loveda.ipynb",
    "04_change_levircd.ipynb",
    "05_sar_flood_sen1floods11.ipynb",
]


def load(name: str) -> dict:
    return json.loads((NB_DIR / name).read_text(encoding="utf-8"))


def code_of(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def strip_magics(src: str) -> str:
    return "\n".join("pass" if line.lstrip().startswith(("!", "%")) else line for line in src.splitlines())


@pytest.mark.parametrize("name", NAMES)
def test_notebook_is_valid_and_parses(name):
    nb = load(name)
    assert nb["nbformat"] == 4 and nb["cells"]
    for i, src in enumerate(code_of(nb)):
        try:
            ast.parse(strip_magics(src))
        except SyntaxError as exc:  # pragma: no cover - failure path
            pytest.fail(f"{name} code cell {i}: {exc}\n{src[:300]}")


@pytest.mark.parametrize("name", NAMES)
def test_notebook_has_required_stages(name):
    text = "\n".join(code_of(load(name)))
    assert "pip" in text  # install cell
    assert "EXPORT" in text and "zipfile.ZipFile" in text  # export cell
    assert "evaluation" in text and ".json" in text  # metrics json
    assert "CKPT" in text or "save_period" in text  # per-epoch checkpoints
    assert "resum" in text.lower()


def test_notebooks_embed_the_apps_architecture():
    nets = (NB_DIR.parents[0] / "backend/app/tools/nets.py").read_text(encoding="utf-8")
    for name in ("04_change_levircd.ipynb", "05_sar_flood_sen1floods11.ipynb"):
        text = "\n".join(code_of(load(name)))
        for cls in ("class Encoder", "class Decoder", "class UNet", "class SiameseUNet"):
            assert cls in text and cls in nets
        assert "def normalize_sar" in text and "def normalize_rgb" in text


def test_export_paths_match_app_probes():
    from app.tools import change, detect, flood, florence, segment

    assert detect.FINETUNED_REL == ("yolo11_obb_dota", "best.pt")
    assert "models/florence2_lora/" in florence._probe()[1]
    assert "models/segformer_loveda/" in segment._probe()[1]
    assert "models/change_levircd/model.pt" in change._probe()[1]
    assert "models/sar_flood_sen1floods11/model.pt" in flood._probe()[1]
    joined = {n: "\n".join(code_of(load(n))) for n in NAMES}
    assert "models/yolo11_obb_dota" in joined[NAMES[0]]
    assert "models/florence2_lora" in joined[NAMES[1]] and "<MORE_DETAILED_CAPTION>" in joined[NAMES[1]]
    assert "models/segformer_loveda" in joined[NAMES[2]]
    assert "models/change_levircd" in joined[NAMES[3]] and "model.pt" in joined[NAMES[3]]
    assert "models/sar_flood_sen1floods11" in joined[NAMES[4]]
