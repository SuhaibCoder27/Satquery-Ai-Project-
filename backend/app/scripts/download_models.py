"""Download pretrained weights once so the app can run fully offline afterwards.

Usage: python -m app.scripts.download_models [--only yolo florence segformer] [--gpu]
Weights are stored in ``models/`` (YOLO) and the Hugging Face cache (Florence-2, SegFormer).
"""

from __future__ import annotations

import argparse
import os
import sys

from app.config import get_settings


def download_yolo(names: list[str]) -> None:
    from ultralytics import YOLO

    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(models_dir)  # ultralytics downloads into the current directory
    try:
        for n in names:
            print(f"Downloading {n} ...")
            YOLO(n)
    finally:
        os.chdir(cwd)


def download_hf(model_id: str, revision: str | None = None) -> None:
    from huggingface_hub import snapshot_download

    print(f"Downloading {model_id}" + (f" @ {revision}" if revision else "") + " ...")
    snapshot_download(model_id, revision=revision)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="*", choices=["yolo", "florence", "segformer"])
    p.add_argument("--gpu", action="store_true", help="also fetch the larger yolo11s-obb weights")
    a = p.parse_args()
    s = get_settings()
    todo = set(a.only or ["yolo", "florence", "segformer"])
    ok = True
    for name, fn in (
        ("yolo", lambda: download_yolo([s.yolo_lite_weights] + ([s.yolo_gpu_weights] if a.gpu else []))),
        ("florence", lambda: download_hf(s.florence_model, s.florence_revision)),
        ("segformer", lambda: download_hf(s.segformer_pretrained, s.segformer_revision)),
    ):
        if name in todo:
            try:
                fn()
            except Exception as exc:  # keep going; report at the end
                ok = False
                print(f"FAILED {name}: {exc}", file=sys.stderr)
    if ok:
        print("Record what was downloaded with:  python -m app.scripts.verify_models --write")
    print(
        "Done."
        if ok
        else "Finished with errors (see above). The app falls back gracefully for missing models."
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
