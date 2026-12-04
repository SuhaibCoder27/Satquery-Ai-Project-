"""detect_change: two images of the same area -> change mask and changed area.

Baseline = index differencing (NDVI / NDWI / NDBI on multispectral pairs, standardised RGB difference
with an Otsu threshold otherwise). If ``models/change_levircd/model.pt`` (Siamese U-Net trained with
notebook 04) exists and both images are RGB-able, it is used instead and the result is flagged fine-tuned.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from rasterio.crs import CRS

from app.core.device import torch_device
from app.core.model_manager import LoadedModel, ModelSpec, get_model_manager
from app.geo import overlays
from app.geo.analysis import (
    INDEX_DEFAULT_THRESHOLD,
    INDEX_DEFS,
    INDEX_LABELS,
    INDEX_TARGET,
    check_coregistration,
    estimate_shift,
    normalized_difference,
    otsu,
    read_aligned,
    require_index_bands,
)
from app.geo.loader import ImageInfo, read_bands, read_rgb
from app.geo.render import class_map_rgba
from app.geo.tiling import make_tiles, partition_tiles
from app.geo.transform import pixels_to_hectares
from app.tools._common import load_info, models_path, num
from app.tools.base import LegendItem, Tool, ToolError, ToolResult

MODEL_KEY = "change_net"
_COLORS = {1: "#2f9e6b", 2: "#e5484d", 3: "#e8a33d"}  # increase, decrease, changed (rgb / model)


def _probe() -> tuple[bool, str]:
    p = models_path("change_levircd", "model.pt")
    return p.exists(), "models/change_levircd/model.pt"


def _load() -> LoadedModel:
    import torch

    from app.tools.nets import SiameseUNet

    ckpt = torch.load(models_path("change_levircd", "model.pt"), map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    cfg = ckpt if isinstance(ckpt, dict) else {}
    net = SiameseUNet(int(cfg.get("in_ch", 3)), 1, int(cfg.get("base", 16)))
    net.load_state_dict(state)
    dev = torch_device()
    net.to(dev).eval()
    return LoadedModel(net, "Siamese U-Net (LEVIR-CD)", str(cfg.get("version", "custom")), True, dev)


def register_model() -> None:
    get_model_manager().register(
        ModelSpec(MODEL_KEY, "Change detection (Siamese U-Net)", "change", _load, _probe)
    )


class ChangeTool(Tool):
    name = "detect_change"
    uses_band_names = True
    description = (
        "Compare TWO images of the same area (before vs after) and map what changed: new construction / urban growth, "
        "vegetation loss, water gain or loss, land-use change. Returns a change map and the changed area. "
        "Only usable when a second ('before') image has been provided. For water use index=ndwi, vegetation index=ndvi, "
        "built-up index=ndbi (multispectral images); otherwise leave index as auto."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "index": {
                "type": "string",
                "enum": ["auto", "ndvi", "ndwi", "ndbi", "rgb"],
                "description": "what kind of change",
            },
            "threshold": {"type": "number", "description": "minimum index difference that counts as change"},
            "method": {"type": "string", "enum": ["auto", "baseline", "model"]},
        },
    }
    model_key = MODEL_KEY
    needs_second_image = True

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _pick_index(requested: str, before: ImageInfo, after: ImageInfo) -> str:
        if requested in INDEX_DEFS:
            for im in (before, after):
                require_index_bands(im, requested)
            return requested
        if requested == "rgb":
            return "rgb"
        if all(im.kind == "multispectral" and im.has("nir", "red") for im in (before, after)):
            return "ndvi"
        return "rgb"

    def _execute(self, image_ref: str, **args: Any) -> ToolResult:
        before_id = args.get("before_image_id")
        if not before_id:
            raise ToolError(
                "Change detection needs two images. Add a 'before' image (use the second upload slot or the "
                "before/after sample) and ask again."
            )
        after = load_info(image_ref)
        before = load_info(str(before_id))
        if before.id == after.id:
            raise ToolError("The 'before' and 'after' images are the same file; pick two different dates.")
        limits = check_coregistration(before, after)
        method = args.get("method", "auto")
        index = self._pick_index(str(args.get("index", "auto")).lower(), before, after)

        use_model = method == "model" or (method == "auto" and _probe()[0])
        if use_model:
            if not _probe()[0]:
                raise ToolError(
                    "No fine-tuned change model found in models/change_levircd/. Use method=baseline."
                )
            if not (before.kind in ("rgb", "multispectral") and after.kind in ("rgb", "multispectral")):
                use_model = False
        if use_model:
            return self._run_model(before, after, limits)
        return self._run_baseline(before, after, index, args.get("threshold"), limits)

    # -- baseline ----------------------------------------------------------
    def _run_baseline(
        self, before: ImageInfo, after: ImageInfo, index: str, threshold: float | None, limits: list[str]
    ) -> ToolResult:
        H, W = after.height, after.width
        cmap_ = np.zeros((H, W), dtype=np.uint8)
        n_valid = 0
        pre_target = post_target = 0
        shift_note = ""

        if index == "rgb":
            if after.kind == "sar" or before.kind == "sar":
                raise ToolError(
                    "RGB differencing cannot be used on SAR images; use a multispectral or RGB pair."
                )
            stats_a, stats_b = self._rgb_stats(after), self._rgb_stats(before, after)
            thr = (
                float(threshold)
                if threshold is not None
                else self._auto_rgb_threshold(after, before, stats_a, stats_b)
            )
            for t in partition_tiles(W, H, 1024):
                ra = (read_rgb(after, t.window).astype(np.float32) - stats_a[0]) / stats_a[1]
                rb = (
                    self._read_before_rgb(before, after, t.window).astype(np.float32) - stats_b[0]
                ) / stats_b[1]
                mag = np.sqrt(((ra - rb) ** 2).mean(axis=2))
                valid = np.isfinite(mag)
                n_valid += int(valid.sum())
                cmap_[t.y : t.y + t.h, t.x : t.x + t.w] = np.where(valid & (mag > thr), 3, 0)
            label, unit = "RGB difference", "standardised difference"
            shift_note = self._shift(after, before, None)
        else:
            ia, ib = require_index_bands(after, index)
            ba, bb = require_index_bands(before, index)
            thr = float(threshold) if threshold is not None else 0.2
            tgt = INDEX_DEFAULT_THRESHOLD[index]
            for t in partition_tiles(W, H, 1024):
                a_after = read_bands(after, [ia, ib], window=t.window)
                a_before = read_aligned(before, after, [ba, bb], t.window)
                d_after = normalized_difference(a_after[0], a_after[1])
                d_before = normalized_difference(a_before[0], a_before[1])
                diff = d_after - d_before
                valid = np.isfinite(diff)
                n_valid += int(valid.sum())
                pre_target += int((d_before[valid] > tgt).sum())
                post_target += int((d_after[valid] > tgt).sum())
                cls = np.zeros(diff.shape, dtype=np.uint8)
                cls[valid & (diff > thr)] = 1
                cls[valid & (diff < -thr)] = 2
                cmap_[t.y : t.y + t.h, t.x : t.x + t.w] = cls
            label, unit = INDEX_LABELS[index], f"{index.upper()} difference"
            shift_note = self._shift(after, before, (ia, ba))
        if shift_note:
            limits.append(shift_note)
        if n_valid == 0:
            raise ToolError("No overlapping valid pixels between the two images.")

        metrics = self._metrics(after, cmap_, n_valid, index, thr)
        metrics.update(self._provenance(before, after, n_valid, limits))
        if index in INDEX_DEFS:
            ha_pre, ha_post = pixels_to_hectares(after, pre_target), pixels_to_hectares(after, post_target)
            metrics.update(
                {
                    "target_class": INDEX_TARGET[index],
                    "before_pixels": pre_target,
                    "after_pixels": post_target,
                    "before_hectares": num(ha_pre),
                    "after_hectares": num(ha_post),
                    "net_change_hectares": num(ha_post - ha_pre)
                    if ha_pre is not None and ha_post is not None
                    else None,
                    "net_change_pixels": post_target - pre_target,
                }
            )
        legend = (
            [LegendItem(label="increase", color=_COLORS[1]), LegendItem(label="decrease", color=_COLORS[2])]
            if index in INDEX_DEFS
            else [LegendItem(label="changed", color=_COLORS[3])]
        )
        ov = overlays.save_png(
            class_map_rgba(cmap_, _COLORS, 180), "change", f"Change map ({label})", legend, opacity=0.8
        )
        metrics["method"] = "index differencing"
        limits.append(
            "Baseline index differencing is sensitive to season, illumination and clouds; verify visually."
        )
        return ToolResult(
            summary=self._summary(metrics, label, unit, index),
            metrics=metrics, overlays=[ov], model_name="Index differencing baseline", model_version="1.0",
            used_finetuned=False, limitations=limits,
        )  # fmt: skip

    # -- model path -------------------------------------------------------------
    def _run_model(self, before: ImageInfo, after: ImageInfo, limits: list[str]) -> ToolResult:
        import torch

        from app.tools.nets import normalize_rgb

        lm = get_model_manager().get(MODEL_KEY)
        net = lm.obj
        H, W = after.height, after.width
        cmap_ = np.zeros((H, W), dtype=np.uint8)
        with torch.no_grad():
            for t in make_tiles(W, H, 512, 0.0):
                ra = read_rgb(after, t.window)
                rb = self._read_before_rgb(before, after, t.window)
                xa = torch.from_numpy(ra).permute(2, 0, 1)[None].float().to(lm.device)
                xb = torch.from_numpy(rb).permute(2, 0, 1)[None].float().to(lm.device)
                ph, pw = (-t.h) % 8, (-t.w) % 8
                if ph or pw:
                    xa, xb = (torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect") for x in (xa, xb))
                prob = (
                    torch.sigmoid(net(normalize_rgb(xa), normalize_rgb(xb)))[0, 0, : t.h, : t.w].cpu().numpy()
                )
                cmap_[t.y : t.y + t.h, t.x : t.x + t.w] = np.where(prob > 0.5, 3, 0)
        metrics = self._metrics(after, cmap_, H * W, "model", 0.5)
        metrics.update(self._provenance(before, after, H * W, limits))
        metrics["method"] = "Siamese U-Net"
        ov = overlays.save_png(
            class_map_rgba(cmap_, _COLORS, 180), "change", "Change map (Siamese U-Net)",
            [LegendItem(label="changed", color=_COLORS[3])], opacity=0.8,
        )  # fmt: skip
        limits.append(
            "The change model was trained on LEVIR-CD (0.5 m RGB building changes) and may miss other change types."
        )
        return ToolResult(
            summary=self._summary(metrics, "learned change", "probability", "model"),
            metrics=metrics, overlays=[ov], model_name=lm.name, model_version=lm.version, used_finetuned=True,
            limitations=limits,
        )  # fmt: skip

    # -- shared -------------------------------------------------------------------
    @staticmethod
    def _provenance(before: ImageInfo, after: ImageInfo, n_valid: int, limits: list[str]) -> dict[str, Any]:
        """Inputs, coverage and area basis of a comparison (additive fields; every value is measured or copied)."""
        total = after.width * after.height
        geographic = False
        if after.crs:
            try:
                geographic = bool(CRS.from_string(after.crs).is_geographic)
            except Exception:  # an unparseable CRS string is reported as unknown, not guessed
                geographic = False
        if after.pixel_area_m2 is None:
            area_basis = "not georeferenced: no area available"
        elif geographic:
            area_basis = "approximate: degrees converted to metres at the scene centre latitude"
            limits.append(
                "Areas are approximate: the image uses geographic coordinates (degrees), converted to metres."
            )
        else:
            area_basis = "pixel count times pixel area from the projected geotransform"
        limits.append(
            "This is observed spectral change between two images, not a confirmed real-world event; "
            "clouds, shadows, season and illumination can also change pixel values."
        )
        live_b, live_a = before.extra.get("live") or {}, after.extra.get("live") or {}
        return {
            "total_pixels": total,
            "valid_coverage_percent": num(100.0 * n_valid / total) if total else None,
            "excluded_pixels": total - n_valid,
            "crs": after.crs,
            "pixel_size_m": num(after.pixel_size_m),
            "bounds_wgs84": [round(v, 6) for v in after.bounds_wgs84] if after.bounds_wgs84 else None,
            "area_basis": area_basis,
            "before_image": before.filename,
            "after_image": after.filename,
            "before_date": live_b.get("date"),
            "after_date": live_a.get("date"),
        }

    @staticmethod
    def _metrics(info: ImageInfo, cmap_: np.ndarray, n_valid: int, index: str, thr: float) -> dict[str, Any]:
        inc, dec, chg = (int((cmap_ == k).sum()) for k in (1, 2, 3))
        changed = inc + dec + chg
        m: dict[str, Any] = {
            "index": index.upper(),
            "threshold": num(thr),
            "valid_pixels": n_valid,
            "changed_pixels": changed,
            "percent_changed": num(100.0 * changed / n_valid),
            "changed_hectares": num(pixels_to_hectares(info, changed)),
        }
        if index in INDEX_DEFS:
            m.update(
                increase_pixels=inc, decrease_pixels=dec,
                increase_hectares=num(pixels_to_hectares(info, inc)),
                decrease_hectares=num(pixels_to_hectares(info, dec)),
            )  # fmt: skip
        return m

    @staticmethod
    def _summary(m: dict[str, Any], label: str, unit: str, index: str) -> str:
        area = (
            f"{m['changed_hectares']} ha"
            if m["changed_hectares"] is not None
            else f"{m['changed_pixels']} pixels"
        )
        s = f"Change detection ({label}): {m['percent_changed']}% of the area changed ({area}; threshold {m['threshold']} {unit})."
        if m.get("net_change_hectares") is not None:
            s += (
                f" {m['target_class'].capitalize()} went from {m['before_hectares']} ha to {m['after_hectares']} ha "
                f"(net {m['net_change_hectares']} ha)."
            )
        elif m.get("net_change_pixels") is not None:
            s += f" {m['target_class'].capitalize()} pixels: {m['before_pixels']} before, {m['after_pixels']} after."
        return s

    @staticmethod
    def _overview_shape(info: ImageInfo, px: int = 512) -> tuple[int, int]:
        s = min(1.0, px / max(info.width, info.height))
        return max(8, round(info.height * s)), max(8, round(info.width * s))

    def _shift(self, after: ImageInfo, before: ImageInfo, bands: tuple[int, int] | None) -> str:
        """Phase-correlation check on an overview; returns a warning if the images look misaligned."""
        if after.width * after.height > 40_000_000:
            return ""
        full = (0, 0, after.width, after.height)
        step = max(1, max(after.width, after.height) // 512)
        try:
            if bands is not None:
                a = read_bands(after, [bands[0]], window=full)[0][::step, ::step]
                b = read_aligned(before, after, [bands[1]], full)[0][::step, ::step]
            else:
                a = read_rgb(after).mean(axis=2)[::step, ::step]
                b = self._read_before_rgb(before, after, full).mean(axis=2)[::step, ::step]
            dy, dx = estimate_shift(a, b)
        except Exception:
            return ""
        px = float(np.hypot(dy, dx) * step)
        if px > 3:
            return (
                f"The images appear misaligned by about {px:.0f} px; co-register them first, "
                "otherwise edges show up as false change."
            )
        return ""

    @staticmethod
    def _read_before_rgb(
        before: ImageInfo, after: ImageInfo, window: tuple[int, int, int, int]
    ) -> np.ndarray:
        """RGB of ``before`` on the grid of ``after`` for ``window``."""
        if before.georeferenced and after.georeferenced and before.kind in ("rgb", "multispectral"):
            roles = (
                ("red", "green", "blue")
                if before.kind == "multispectral" and before.has("red", "green", "blue")
                else None
            )
            idx = [before.idx(r) for r in roles] if roles else [0, 1, 2]
            arr = read_aligned(before, after, idx, window)
            lo, hi = np.nanpercentile(arr, 2), np.nanpercentile(arr, 98)
            if before.dtype == "uint8":
                lo, hi = 0.0, 255.0
            return (
                (np.nan_to_num((arr - lo) / max(hi - lo, 1e-6)).clip(0, 1) * 255)
                .astype(np.uint8)
                .transpose(1, 2, 0)
            )
        x, y, w, h = window
        sx, sy = before.width / after.width, before.height / after.height
        bx, by = int(round(x * sx)), int(round(y * sy))
        bw, bh = max(1, int(round(w * sx))), max(1, int(round(h * sy)))
        return read_rgb(
            before, (bx, by, min(bw, before.width - bx), min(bh, before.height - by)), out_shape=(h, w)
        )

    def _rgb_stats(self, info: ImageInfo, ref: ImageInfo | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Per-band mean/std of an overview RGB (``ref`` gives the grid when ``info`` is the before image)."""
        if ref is None:
            shape = self._overview_shape(info)
            rgb = read_rgb(info, out_shape=shape).astype(np.float32)
        else:
            rgb = self._read_before_rgb(info, ref, (0, 0, ref.width, ref.height))
            step = max(1, max(ref.width, ref.height) // 512)
            rgb = rgb[::step, ::step].astype(np.float32)
        return rgb.reshape(-1, 3).mean(0), rgb.reshape(-1, 3).std(0) + 1e-6

    def _auto_rgb_threshold(self, after: ImageInfo, before: ImageInfo, sa: Any, sb: Any) -> float:
        shape = self._overview_shape(after)
        ra = (read_rgb(after, out_shape=shape).astype(np.float32) - sa[0]) / sa[1]
        full = (0, 0, after.width, after.height)
        step = max(1, max(after.width, after.height) // 512)
        rb = self._read_before_rgb(before, after, full)[::step, ::step].astype(np.float32)
        rb = (rb - sb[0]) / sb[1]
        h, w = min(ra.shape[0], rb.shape[0]), min(ra.shape[1], rb.shape[1])
        mag = np.sqrt(((ra[:h, :w] - rb[:h, :w]) ** 2).mean(axis=2))
        thr = otsu(mag)
        return float(max(thr, 1.0))  # never flag differences smaller than one standard deviation
