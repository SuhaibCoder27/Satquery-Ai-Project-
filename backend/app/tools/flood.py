"""map_flood_sar: open-water / flood mapping on Sentinel-1 VV backscatter.

Baseline = Lee speckle filter -> dB -> Otsu threshold -> morphological clean-up. If
``models/sar_flood_sen1floods11/model.pt`` (U-Net from notebook 05) is present and a VH band exists, the
learned model is used instead and the result is flagged fine-tuned.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import ndimage

from app.core.device import torch_device
from app.core.model_manager import LoadedModel, ModelSpec, get_model_manager
from app.geo import overlays
from app.geo.analysis import check_coregistration, lee_filter, otsu_from_hist, read_aligned
from app.geo.loader import ImageInfo, is_db_array, read_bands, to_db
from app.geo.render import class_map_rgba
from app.geo.tiling import make_tiles
from app.geo.transform import pixels_to_hectares
from app.tools._common import load_info, models_path, num
from app.tools.base import LegendItem, Tool, ToolError, ToolResult

MODEL_KEY = "flood_net"
HALO = 4
DB_MIN, DB_MAX, DB_STEP = -40.0, 10.0, 0.25
OTSU_RANGE = (-26.0, -10.0)  # plausible VV open-water threshold range
PALETTE = {1: "#38bdf8", 2: "#e5484d"}


def _probe() -> tuple[bool, str]:
    return models_path(
        "sar_flood_sen1floods11", "model.pt"
    ).exists(), "models/sar_flood_sen1floods11/model.pt"


def _load() -> LoadedModel:
    import torch

    from app.tools.nets import UNet

    ckpt = torch.load(
        models_path("sar_flood_sen1floods11", "model.pt"), map_location="cpu", weights_only=False
    )
    cfg = ckpt if isinstance(ckpt, dict) and "state_dict" in ckpt else {}
    state = ckpt["state_dict"] if cfg else ckpt
    net = UNet(int(cfg.get("in_ch", 2)), 1, int(cfg.get("base", 16)))
    net.load_state_dict(state)
    dev = torch_device()
    net.to(dev).eval()
    return LoadedModel(net, "U-Net (Sen1Floods11)", str(cfg.get("version", "custom")), True, dev)


def register_model() -> None:
    get_model_manager().register(
        ModelSpec(MODEL_KEY, "SAR flood segmentation (U-Net)", "sar-flood", _load, _probe)
    )


Reader = Callable[[tuple[int, int, int, int]], np.ndarray]


def _filtered_db(reader: Reader, H: int, W: int, is_db: bool) -> np.ndarray:
    """Speckle-filtered VV in dB for the whole grid (float16 to bound memory), tile by tile with a halo."""
    out = np.full((H, W), np.nan, dtype=np.float16)
    for t in make_tiles(W, H, 1024, 0.0):
        x0, y0 = max(0, t.x - HALO), max(0, t.y - HALO)
        x1, y1 = min(W, t.x + t.w + HALO), min(H, t.y + t.h + HALO)
        raw = reader((x0, y0, x1 - x0, y1 - y0)).astype(np.float32)
        lin = np.power(10.0, raw / 10.0) if is_db else raw
        lin = np.where(np.isfinite(lin) & (lin > 0), lin, np.nan)
        db = 10.0 * np.log10(np.maximum(lee_filter(lin), 1e-8))
        db[~np.isfinite(lin)] = np.nan
        out[t.y : t.y + t.h, t.x : t.x + t.w] = db[t.y - y0 : t.y - y0 + t.h, t.x - x0 : t.x - x0 + t.w]
    return out


def _water_mask(db: np.ndarray, thr: float | None) -> tuple[np.ndarray, float, str]:
    """Threshold a dB image. ``thr=None`` -> Otsu on the histogram (clamped to a plausible range)."""
    edges = np.arange(DB_MIN, DB_MAX + DB_STEP, DB_STEP)
    valid = np.isfinite(db) & (db > DB_MIN)
    method = "user"
    if thr is None:
        hist = np.histogram(db[valid].astype(np.float32), bins=edges)[0]
        if hist.sum() == 0:
            raise ToolError("No valid backscatter pixels found (image is empty or all nodata).")
        thr = otsu_from_hist(hist, edges)
        method = "otsu"
        lo, hi = OTSU_RANGE
        if not lo <= thr <= hi:
            thr, method = float(np.clip(thr, lo, hi)), "otsu_clamped"
    mask = valid & (db < thr)
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), dtype=bool))
    return mask, float(thr), method


class FloodTool(Tool):
    name = "map_flood_sar"
    uses_band_names = True
    description = (
        "Map open water and flooding from a Sentinel-1 SAR image (VV backscatter): speckle filter plus automatic "
        "threshold. Returns the flood/water mask and the flooded area in hectares. If a second pre-flood SAR image is "
        "provided it separates NEW flooding from permanent water. Works ONLY on SAR images (VV band), not RGB or optical."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "threshold_db": {
                "type": "number",
                "description": "optional manual VV threshold in dB (e.g. -18)",
            },
            "method": {"type": "string", "enum": ["auto", "baseline", "model"]},
        },
    }
    model_key = MODEL_KEY
    needs_second_image = False  # optional 'before' SAR image

    def _execute(self, image_ref: str, **args: Any) -> ToolResult:
        info = load_info(image_ref)
        if info.kind != "sar" or not info.has("vv"):
            raise ToolError(
                f"Flood mapping needs a Sentinel-1 SAR image with a VV band, but this image is {info.kind} "
                f"(bands: {', '.join(info.band_names)}). Use the SAR flood sample or upload a Sentinel-1 GeoTIFF."
            )
        method = args.get("method", "auto")
        if method == "model" and not _probe()[0]:
            raise ToolError(
                "No fine-tuned flood model found in models/sar_flood_sen1floods11/. Use method=baseline."
            )
        if method in ("auto", "model") and _probe()[0] and info.has("vh"):
            return self._run_model(info)
        return self._run_baseline(info, args)

    # -- baseline ---------------------------------------------------------------
    def _run_baseline(self, info: ImageInfo, args: dict[str, Any]) -> ToolResult:
        H, W = info.height, info.width
        vv = info.idx("vv")
        user_thr = args.get("threshold_db")
        user_thr = None if user_thr is None else float(user_thr)
        limits = [
            "VV thresholding can confuse smooth surfaces (tarmac, sand, radar shadow) with water.",
        ]

        db_after = _filtered_db(lambda w: read_bands(info, [vv], window=w)[0], H, W, self._is_db(info, vv))
        mask, thr, thr_method = _water_mask(db_after, user_thr)
        if thr_method == "otsu_clamped":
            limits.append(
                "No clear water/land split was found; the threshold was clamped to a typical range. Check the map."
            )
        n_valid = int((np.isfinite(db_after) & (db_after > DB_MIN)).sum())
        water_px = int(mask.sum())

        metrics: dict[str, Any] = {
            "threshold_db": num(thr),
            "threshold_method": thr_method,
            "valid_pixels": n_valid,
            "water_pixels": water_px,
            "percent_water": num(100.0 * water_px / max(n_valid, 1)),
            "water_hectares": num(pixels_to_hectares(info, water_px)),
        }
        class_map = mask.astype(np.uint8)
        legend = [LegendItem(label="water / flooded", color=PALETTE[1])]
        before_id = args.get("before_image_id")
        if before_id:
            before = load_info(str(before_id))
            if before.kind != "sar" or not before.has("vv"):
                raise ToolError("The 'before' image is not a Sentinel-1 SAR image with a VV band.")
            limits += check_coregistration(before, info)
            vb = before.idx("vv")
            db_before = _filtered_db(
                lambda w: read_aligned(before, info, [vb], w)[0], H, W, self._is_db(before, vb)
            )
            mask_b, thr_b, _ = _water_mask(db_before, user_thr)
            new = mask & ~mask_b
            gone = mask_b & ~mask
            class_map = np.where(new, 2, np.where(mask & mask_b, 1, 0)).astype(np.uint8)
            legend = [
                LegendItem(label="permanent water", color=PALETTE[1]),
                LegendItem(label="new flooding", color=PALETTE[2]),
            ]
            metrics.update(
                {
                    "before_water_pixels": int(mask_b.sum()),
                    "before_water_hectares": num(pixels_to_hectares(info, int(mask_b.sum()))),
                    "new_flood_pixels": int(new.sum()),
                    "new_flood_hectares": num(pixels_to_hectares(info, int(new.sum()))),
                    "receded_hectares": num(pixels_to_hectares(info, int(gone.sum()))),
                    "before_threshold_db": num(thr_b),
                }
            )
        else:
            limits.append(
                "Without a pre-flood image, permanent water bodies cannot be separated from new flooding."
            )
        ov = overlays.save_png(
            class_map_rgba(class_map, PALETTE, 175), "mask", "Flood / open-water mask", legend, opacity=0.8
        )
        return ToolResult(
            summary=self._summary(metrics, info),
            metrics=metrics, overlays=[ov], model_name="Lee filter + Otsu threshold", model_version="1.0",
            used_finetuned=False, limitations=limits,
        )  # fmt: skip

    @staticmethod
    def _is_db(info: ImageInfo, band: int) -> bool:
        s = min(1.0, 512 / max(info.width, info.height))
        sample = read_bands(
            info, [band], out_shape=(max(1, round(info.height * s)), max(1, round(info.width * s)))
        )
        return is_db_array(sample)

    @staticmethod
    def _summary(m: dict[str, Any], info: ImageInfo) -> str:
        area = (
            f"{m['water_hectares']} ha" if m["water_hectares"] is not None else f"{m['water_pixels']} pixels"
        )
        s = (
            f"SAR water/flood mapping (VV threshold {m['threshold_db']} dB, {m['threshold_method']}): "
            f"{m['percent_water']}% of valid pixels are water-like, covering {area}."
        )
        if "new_flood_pixels" in m:
            new = (
                f"{m['new_flood_hectares']} ha"
                if m["new_flood_hectares"] is not None
                else f"{m['new_flood_pixels']} pixels"
            )
            s += f" Compared with the before image, {new} is newly flooded."
        return s

    # -- learned model -----------------------------------------------------------
    def _run_model(self, info: ImageInfo) -> ToolResult:
        import torch

        from app.tools.nets import normalize_sar

        lm = get_model_manager().get(MODEL_KEY)
        H, W = info.height, info.width
        vv, vh = info.idx("vv"), info.idx("vh")
        mask = np.zeros((H, W), dtype=bool)
        with torch.no_grad():
            for t in make_tiles(W, H, 512, 0.0):
                arr = read_bands(info, [vv, vh], window=t.window)
                arr = np.nan_to_num(to_db(arr), nan=-30.0)
                x = torch.from_numpy(arr)[None].float().to(lm.device)
                ph, pw = (-t.h) % 8, (-t.w) % 8
                if ph or pw:
                    x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
                p = torch.sigmoid(lm.obj(normalize_sar(x)))[0, 0, : t.h, : t.w].cpu().numpy()
                mask[t.y : t.y + t.h, t.x : t.x + t.w] = p > 0.5
        water_px = int(mask.sum())
        metrics = {
            "threshold_method": "U-Net",
            "valid_pixels": H * W,
            "water_pixels": water_px,
            "percent_water": num(100.0 * water_px / (H * W)),
            "water_hectares": num(pixels_to_hectares(info, water_px)),
            "threshold_db": None,
        }
        area = (
            f"{metrics['water_hectares']} ha"
            if metrics["water_hectares"] is not None
            else f"{water_px} pixels"
        )
        summary = f"SAR flood mapping (U-Net): {metrics['percent_water']}% of pixels are flooded/water, covering {area}."
        ov = overlays.save_png(
            class_map_rgba(mask.astype(np.uint8), PALETTE, 175), "mask", "Flood mask (U-Net)",
            [LegendItem(label="water / flooded", color=PALETTE[1])], opacity=0.8,
        )  # fmt: skip
        return ToolResult(
            summary=summary, metrics=metrics, overlays=[ov], model_name=lm.name, model_version=lm.version,
            used_finetuned=True,
            limitations=["Trained on Sen1Floods11 hand-labelled chips; performance may drop on very different terrain."],
        )  # fmt: skip
