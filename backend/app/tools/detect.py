"""detect_objects: YOLO11-OBB with sliced inference for large images."""

from __future__ import annotations

import statistics
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings
from app.core.device import resolved_profile, torch_device
from app.core.model_manager import LoadedModel, ModelSpec, get_model_manager
from app.geo import overlays
from app.geo.loader import read_rgb
from app.geo.tiling import Detection, make_tiles, merge_tile_detections
from app.geo.transform import detections_to_geojson
from app.tools._common import load_info, models_path, num
from app.tools.base import LegendItem, Tool, ToolError, ToolResult
from app.tools.vocab import DOTA_CLASSES, class_color, classes_mentioned, normalize_object_class

MODEL_KEY = "yolo_obb"
FINETUNED_REL = ("yolo11_obb_dota", "best.pt")
_PREDICT_LOCK = threading.Lock()


def _probe() -> tuple[bool, str]:
    return models_path(*FINETUNED_REL).exists(), "models/yolo11_obb_dota/best.pt"


def _load() -> LoadedModel:
    import ultralytics
    from ultralytics import YOLO

    s = get_settings()
    ft = models_path(*FINETUNED_REL)
    if ft.exists():
        weights, finetuned = str(ft), True
    else:
        name = s.yolo_gpu_weights if resolved_profile() == "gpu" else s.yolo_lite_weights
        local = models_path(name)
        weights, finetuned = (str(local) if local.exists() else name), False
    model = YOLO(weights)
    dev = torch_device()
    return LoadedModel(
        model, f"YOLO11-OBB ({Path(weights).name})", ultralytics.__version__, finetuned, dev,
        extra={"names": dict(model.names)},
    )  # fmt: skip


def register_model() -> None:
    get_model_manager().register(
        ModelSpec(MODEL_KEY, "Object detection (YOLO11-OBB)", "detection", _load, _probe)
    )


class DetectTool(Tool):
    name = "detect_objects"
    description = (
        "Detect and COUNT objects in high-resolution aerial/satellite imagery with oriented boxes: planes, ships, "
        "storage tanks, vehicles, harbors, bridges, tennis/basketball courts, baseball diamonds, soccer fields, "
        "running tracks, roundabouts, swimming pools, helicopters. Use for 'how many ...' and 'where are ...' questions. "
        "Optional 'classes' limits the search. Not meant for coarse 10 m Sentinel imagery."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "classes": {
                "type": "array",
                "items": {"type": "string"},
                "description": f"optional object classes to keep, from: {', '.join(DOTA_CLASSES)}",
            },
            "confidence": {"type": "number", "description": "minimum confidence 0-1 (default 0.25)"},
        },
    }
    model_key = MODEL_KEY

    def sanitize_args(self, args: dict[str, Any], question: str) -> dict[str, Any]:
        out = dict(args)
        if "classes" in out:
            kept = classes_mentioned(question, list(out["classes"]))
            if kept:
                out["classes"] = kept
            else:
                out.pop("classes")
        return out

    def _execute(self, image_ref: str, **args: Any) -> ToolResult:
        info = load_info(image_ref)
        if info.kind == "sar":
            raise ToolError(
                "Object detection needs an optical image; this is a SAR image. Try the SAR flood tool instead."
            )
        wanted = self._parse_classes(args.get("classes"))
        s = get_settings()
        conf = float(args.get("confidence") or s.detect_conf)
        lm = get_model_manager().get(MODEL_KEY)
        names: dict[int, str] = lm.extra["names"]

        tiles = make_tiles(info.width, info.height, s.detect_slice, s.detect_overlap)
        per_tile: list[tuple[Any, list[Detection]]] = []
        for t in tiles:
            rgb = read_rgb(info, t.window)
            # One YOLO object serves every request, and its predictor keeps per-call state: calls are serialised.
            # Held per tile (not per job) so a timed-out job still reaches its next cancellation check promptly.
            with _PREDICT_LOCK:
                res = lm.obj.predict(
                    np.ascontiguousarray(rgb[:, :, ::-1]),  # ultralytics expects BGR arrays
                    imgsz=s.detect_slice, conf=conf, device=lm.device, verbose=False,
                )[0]  # fmt: skip
            dets: list[Detection] = []
            if res.obb is not None and len(res.obb):
                xywhr = res.obb.xywhr.cpu().numpy()
                cf = res.obb.conf.cpu().numpy()
                cl = res.obb.cls.cpu().numpy().astype(int)
                for (cx, cy, w, h, r), c, k in zip(xywhr, cf, cl, strict=True):
                    cls_name = names.get(int(k), str(k))
                    if wanted and cls_name not in wanted:
                        continue
                    dets.append(
                        Detection(float(cx), float(cy), float(w), float(h), float(r), float(c), cls_name)
                    )
            per_tile.append((t, dets))
        dets_all = merge_tile_detections(per_tile, info.width, info.height)

        counts = Counter(d.cls for d in dets_all)
        by_cls: dict[str, list[Detection]] = {}
        for d in dets_all:
            by_cls.setdefault(d.cls, []).append(d)
        metrics: dict[str, Any] = {
            "total": len(dets_all),
            "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
            "confidence_threshold": num(conf),
            "avg_confidence": num(statistics.fmean(d.conf for d in dets_all), 3) if dets_all else None,
            "avg_confidence_by_class": {
                k: num(statistics.fmean(d.conf for d in v), 3) for k, v in by_cls.items()
            },
            "tiles_processed": len(tiles),
            "class_filter": sorted(wanted) if wanted else None,
        }
        if info.pixel_size_m:
            metrics["median_length_m_by_class"] = {
                k: num(statistics.median(max(d.w, d.h) for d in v) * info.pixel_size_m, 1)
                for k, v in by_cls.items()
            }
        fc = detections_to_geojson(info, dets_all)
        for feat in fc["features"]:
            feat["properties"]["color"] = class_color(feat["properties"]["class"])
        legend = [LegendItem(label=f"{k} ({n})", color=class_color(k)) for k, n in counts.items()]
        ov = overlays.save_geojson(fc, "boxes", "Detected objects", legend, opacity=0.9)

        limits: list[str] = []
        if not lm.finetuned:
            limits.append(
                "Pretrained YOLO11-OBB (DOTA) weights; fine-tuning with notebook 01 may improve accuracy."
            )
        if info.pixel_size_m and info.pixel_size_m > 2.0:
            limits.append(
                f"Image resolution is {info.pixel_size_m:.1f} m/px; the detector was trained on much finer imagery "
                "(roughly 0.1-1 m/px), so counts are unreliable."
            )
        if info.kind != "rgb":
            limits.append("Detection ran on a contrast-stretched RGB rendering of a non-RGB image.")
        return ToolResult(
            summary=self._summary(metrics, wanted),
            metrics=metrics, overlays=[ov], model_name=lm.name, model_version=lm.version,
            used_finetuned=lm.finetuned, limitations=limits,
        )  # fmt: skip

    @staticmethod
    def _parse_classes(raw: Any) -> set[str]:
        if not raw:
            return set()
        items = [raw] if isinstance(raw, str) else list(raw)
        out: set[str] = set()
        bad: list[str] = []
        for it in items:
            c = normalize_object_class(str(it))
            (out.add(c) if c else bad.append(str(it)))
        if bad and not out:
            raise ToolError(
                f"Unknown object class(es): {', '.join(bad)}. Supported: {', '.join(DOTA_CLASSES)}."
            )
        return out

    @staticmethod
    def _summary(m: dict[str, Any], wanted: set[str]) -> str:
        if m["total"] == 0:
            what = ", ".join(sorted(wanted)) if wanted else "objects"
            return f"No {what} detected at confidence >= {m['confidence_threshold']} ({m['tiles_processed']} tile(s) scanned)."
        parts = ", ".join(f"{n} {k}" for k, n in m["counts"].items())
        return f"Detected {m['total']} object(s): {parts} (confidence >= {m['confidence_threshold']}, {m['tiles_processed']} tile(s))."
