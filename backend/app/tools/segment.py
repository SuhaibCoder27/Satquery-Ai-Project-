"""segment_land_cover: SegFormer with LoveDA classes (pretrained ADE20K fallback mapped to LoveDA)."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.config import get_settings
from app.core.device import torch_device
from app.core.model_manager import LoadedModel, ModelSpec, get_model_manager
from app.geo import overlays
from app.geo.loader import read_rgb
from app.geo.render import class_map_rgba
from app.geo.tiling import core_region, make_tiles
from app.geo.transform import pixels_to_hectares
from app.tools._common import load_info, models_path, num, use_offline_hub_if_cached
from app.tools.base import LegendItem, Tool, ToolError, ToolResult
from app.tools.vocab import (
    ADE_KEYWORD_TO_LOVEDA,
    LANDCOVER_SYNONYMS,
    LOVEDA_CLASSES,
    LOVEDA_PALETTE,
    landcover_mentioned,
)

MODEL_KEY = "segformer"
TILE = 512
OVERLAP = 64
MAX_ANALYSIS_PX = 4096


def _probe() -> tuple[bool, str]:
    return (models_path("segformer_loveda") / "config.json").exists(), "models/segformer_loveda/"


def _ade_lookup(id2label: dict[int, str]) -> np.ndarray:
    """ADE20K label id -> LoveDA class id by keyword on the label name (default background)."""
    lut = np.zeros(len(id2label), dtype=np.int64)
    for i, name in id2label.items():
        low = name.lower()
        for kws, cid in ADE_KEYWORD_TO_LOVEDA:
            if any(k in low for k in kws):
                lut[int(i)] = cid
                break
    return lut


def _load() -> LoadedModel:
    import torch
    import transformers
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    dev = torch_device()
    ft = models_path("segformer_loveda")
    if (ft / "config.json").exists():
        model = SegformerForSemanticSegmentation.from_pretrained(str(ft), dtype=torch.float32)
        lut = np.arange(model.config.num_labels, dtype=np.int64)
        proc = SegformerImageProcessor(do_reduce_labels=False)
        name, finetuned = f"SegFormer LoveDA ({ft.name})", True
    else:
        mid = get_settings().segformer_pretrained
        use_offline_hub_if_cached(mid)
        rev = get_settings().segformer_revision
        pin: dict[str, Any] = {"revision": rev} if rev else {}  # optional, see verify_models
        model = SegformerForSemanticSegmentation.from_pretrained(mid, dtype=torch.float32, **pin)
        proc = SegformerImageProcessor.from_pretrained(mid, **pin)
        lut = _ade_lookup({int(k): v for k, v in (model.config.id2label or {}).items()})
        name, finetuned = f"SegFormer ({mid}, ADE20K mapped to LoveDA)", False
    model.to(dev).eval()  # type: ignore[arg-type]
    onehot = torch.zeros(len(lut), len(LOVEDA_CLASSES))
    onehot[torch.arange(len(lut)), torch.from_numpy(lut)] = 1.0
    return LoadedModel(
        model, name, transformers.__version__, finetuned, dev, extra={"processor": proc, "onehot": onehot.to(dev)}
    )  # fmt: skip


def register_model() -> None:
    get_model_manager().register(
        ModelSpec(MODEL_KEY, "Land-cover segmentation (SegFormer)", "segmentation", _load, _probe)
    )


class SegmentTool(Tool):
    name = "segment_land_cover"
    description = (
        "Segment the image into land-cover classes (building, road, water, barren, forest, agriculture) and report the "
        "percentage and hectares of each. Use for 'how much of the image is water / forest / farmland / built-up', "
        "land-use composition and area questions on RGB aerial or satellite images. Optional 'classes' focuses on some."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "classes": {
                "type": "array",
                "items": {"type": "string"},
                "description": f"optional classes to highlight, from: {', '.join(LOVEDA_CLASSES[1:])}",
            }
        },
    }
    model_key = MODEL_KEY

    def sanitize_args(self, args: dict[str, Any], question: str) -> dict[str, Any]:
        out = dict(args)
        if "classes" in out:
            kept = landcover_mentioned(question, list(out["classes"]))
            if kept:
                out["classes"] = kept
            else:
                out.pop("classes")
        return out

    def _execute(self, image_ref: str, **args: Any) -> ToolResult:
        import torch

        info = load_info(image_ref)
        if info.kind == "sar":
            raise ToolError(
                "Land-cover segmentation needs an optical image; this is SAR. Use flood mapping for SAR."
            )
        focus = self._parse_classes(args.get("classes"))
        lm = get_model_manager().get(MODEL_KEY)
        scale = min(1.0, MAX_ANALYSIS_PX / max(info.width, info.height))
        aw, ah = max(1, round(info.width * scale)), max(1, round(info.height * scale))
        class_map = np.zeros((ah, aw), dtype=np.uint8)
        proc, onehot = lm.extra["processor"], lm.extra["onehot"]
        with torch.no_grad():
            for t in make_tiles(aw, ah, TILE, OVERLAP / TILE):
                src = (round(t.x / scale), round(t.y / scale), round(t.w / scale), round(t.h / scale))
                src = (src[0], src[1], min(src[2], info.width - src[0]), min(src[3], info.height - src[1]))
                rgb = read_rgb(info, src, out_shape=(t.h, t.w))
                inputs = proc(images=rgb, return_tensors="pt").to(lm.device)
                logits = lm.obj(**inputs).logits
                # merge classes at logit resolution (H/4) first, then upsample only the 7 merged channels
                probs = torch.einsum("bchw,ck->bkhw", logits.softmax(1), onehot)
                probs = torch.nn.functional.interpolate(
                    probs, size=(t.h, t.w), mode="bilinear", align_corners=False
                )
                pred = probs.argmax(1)[0].cpu().numpy().astype(np.uint8)
                x0, y0, x1, y1 = core_region(t, aw, ah, OVERLAP)
                class_map[y0:y1, x0:x1] = pred[y0 - t.y : y1 - t.y, x0 - t.x : x1 - t.x]

        px_area = 1.0 / (scale * scale)  # one analysis pixel covers this many full-resolution pixels
        total = class_map.size
        counts = {c: int((class_map == i).sum()) for i, c in enumerate(LOVEDA_CLASSES)}
        pct = {c: num(100.0 * n / total) for c, n in counts.items() if n}
        ha = (
            {c: num(pixels_to_hectares(info, n * px_area)) for c, n in counts.items() if n}
            if info.pixel_area_m2
            else None
        )
        named = {c: v for c, v in pct.items() if c != "background"}
        dominant = max(named, key=lambda k: float(named[k] or 0)) if named else "background"

        palette = {i: LOVEDA_PALETTE[i] for i in LOVEDA_PALETTE if not focus or LOVEDA_CLASSES[i] in focus}
        legend = [
            LegendItem(label=LOVEDA_CLASSES[i], color=c)
            for i, c in palette.items()
            if counts[LOVEDA_CLASSES[i]]
        ]
        ov = overlays.save_png(
            class_map_rgba(class_map, palette, 165), "mask", "Land-cover segmentation", legend, opacity=0.7
        )

        metrics: dict[str, Any] = {
            "percent_by_class": pct,
            "hectares_by_class": ha,
            "dominant_class": dominant,
            "analysis_scale": num(scale, 3),
            "analysis_pixels": total,
        }
        order = [c for c in LOVEDA_CLASSES if c in focus] + [
            c for c in sorted(named, key=lambda k: -float(named[k] or 0)) if c not in focus
        ]
        shown = [c for c in order if c in pct and c != "background"][: max(4, len(focus))]
        parts = (
            ", ".join(f"{c} {pct[c]}%" + (f" ({ha[c]} ha)" if ha else "") for c in shown)
            or "no land-cover classes found"
        )
        summary = f"Land cover: {parts}. Dominant class: {dominant}."
        if focus:
            miss = [c for c in focus if c not in pct]
            if miss:
                summary += f" Not found: {', '.join(miss)}."
        limits: list[str] = []
        if not lm.finetuned:
            limits.append(
                "No LoveDA fine-tuned weights: using an ADE20K SegFormer (trained on ground-level photos) mapped to "
                "LoveDA classes. Results on satellite imagery are rough; train notebook 03 for reliable areas."
            )
        if scale < 1:
            limits.append(f"Large image analysed at {scale:.2f}x resolution to keep inference fast.")
        if ha is None:
            limits.append("Image is not georeferenced, so only percentages are available.")
        return ToolResult(
            summary=summary, metrics=metrics, overlays=[ov], model_name=lm.name, model_version=lm.version,
            used_finetuned=lm.finetuned, limitations=limits,
        )  # fmt: skip

    @staticmethod
    def _parse_classes(raw: Any) -> set[str]:
        if not raw:
            return set()
        out: set[str] = set()
        for it in [raw] if isinstance(raw, str) else list(raw):
            key = str(it).strip().lower()
            c = (
                key
                if key in LOVEDA_CLASSES
                else LANDCOVER_SYNONYMS.get(key) or LANDCOVER_SYNONYMS.get(key.rstrip("s"))
            )
            if c:
                out.add(c)
        return out
