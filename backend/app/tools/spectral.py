"""spectral_index: NDVI / NDWI / NDBI with heatmap and area statistics."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.config import get_settings
from app.geo import overlays
from app.geo.analysis import (
    INDEX_DEFAULT_THRESHOLD,
    INDEX_DEFS,
    INDEX_LABELS,
    INDEX_TARGET,
    normalized_difference,
    require_index_bands,
)
from app.geo.loader import read_bands
from app.geo.render import colormap_swatches, heatmap_rgba, mask_rgba
from app.geo.tiling import partition_tiles
from app.geo.transform import pixels_to_hectares
from app.tools._common import load_info, num
from app.tools.base import LegendItem, Tool, ToolError, ToolResult

# (cmap, vmin, vmax)
_STYLE = {"ndvi": ("RdYlGn", -0.2, 0.9), "ndwi": ("RdYlBu", -0.6, 0.6), "ndbi": ("YlOrBr", -0.4, 0.4)}
_MASK_COLOR = {"ndvi": "#1f7a4d", "ndwi": "#3b82f6", "ndbi": "#e5484d"}
_HIST_BINS = 400


class SpectralIndexTool(Tool):
    name = "spectral_index"
    uses_band_names = True
    description = (
        "Compute a spectral index on a multispectral Sentinel-2 image. NDVI = vegetation / crop health / greenness, "
        "NDWI = open water, lakes, rivers, NDBI = built-up and urban area. Returns a heatmap, the area above a "
        "threshold (hectares if georeferenced) and statistics. Needs NIR (and SWIR for NDBI) bands, so it does NOT "
        "work on plain RGB or SAR images."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "index": {"type": "string", "enum": ["ndvi", "ndwi", "ndbi"], "description": "which index"},
            "threshold": {
                "type": "number",
                "description": "pixels above this value count as the target class",
            },
        },
        "required": ["index"],
    }

    def _execute(self, image_ref: str, **args: Any) -> ToolResult:
        index = str(args.get("index", "")).lower()
        if index not in INDEX_DEFS:
            raise ToolError(f"Unknown index '{index}'. Choose one of: ndvi, ndwi, ndbi.")
        thr = args.get("threshold")
        thr = INDEX_DEFAULT_THRESHOLD[index] if thr is None else float(thr)
        info = load_info(image_ref)
        ia, ib = require_index_bands(info, index)

        # exact statistics over the full-resolution image, tile by tile
        edges = np.linspace(-1, 1, _HIST_BINS + 1)
        hist = np.zeros(_HIST_BINS, dtype=np.int64)
        n_valid = n_above = 0
        total = 0.0
        vmin, vmax = np.inf, -np.inf
        for t in partition_tiles(info.width, info.height, 1024):
            a, b = read_bands(info, [ia, ib], window=t.window)
            v = normalized_difference(a, b)
            ok = v[np.isfinite(v)]
            if not ok.size:
                continue
            n_valid += ok.size
            n_above += int((ok > thr).sum())
            total += float(ok.sum(dtype=np.float64))
            vmin, vmax = min(vmin, float(ok.min())), max(vmax, float(ok.max()))
            hist += np.histogram(ok, bins=edges)[0]
        if n_valid == 0:
            raise ToolError(f"No valid pixels to compute {index.upper()} (all values are nodata or zero).")
        cum = np.cumsum(hist)
        median = float(edges[int(np.searchsorted(cum, n_valid / 2))])

        ha_above = pixels_to_hectares(info, n_above)
        ha_valid = pixels_to_hectares(info, n_valid)
        pct = 100.0 * n_above / n_valid

        # display layers from a decimated read
        s = min(1.0, get_settings().max_preview_px / max(info.width, info.height))
        shape = (max(1, round(info.height * s)), max(1, round(info.width * s)))
        a, b = read_bands(info, [ia, ib], out_shape=shape)
        vis = normalized_difference(a, b)
        cmap, lo, hi = _STYLE[index]
        sw = colormap_swatches(cmap, 5)
        label = INDEX_LABELS[index]
        heat = overlays.save_png(
            heatmap_rgba(vis, lo, hi, cmap),
            "heatmap",
            f"{index.upper()} heatmap",
            [LegendItem(label=f"{lo:g}", color=sw[0]), LegendItem(label=f"{(lo + hi) / 2:g}", color=sw[2]),
             LegendItem(label=f"{hi:g}", color=sw[4])],
            opacity=0.75,
        )  # fmt: skip
        mask = overlays.save_png(
            mask_rgba(np.nan_to_num(vis, nan=-9) > thr, _MASK_COLOR[index]),
            "mask",
            f"{INDEX_TARGET[index].capitalize()} ({index.upper()} > {thr:g})",
            [LegendItem(label=f"{index.upper()} > {thr:g}", color=_MASK_COLOR[index])],
            opacity=0.6,
        )

        metrics: dict[str, Any] = {
            "index": index.upper(),
            "threshold": num(thr),
            "mean": num(total / n_valid, 3),
            "median": num(median, 3),
            "min": num(vmin, 3),
            "max": num(vmax, 3),
            "valid_pixels": n_valid,
            "pixels_above_threshold": n_above,
            "percent_above_threshold": num(pct),
            "hectares_above_threshold": num(ha_above),
            "total_hectares": num(ha_valid),
        }
        where = (
            f"{num(ha_above)} ha"
            if ha_above is not None
            else f"{n_above} pixels (image is not georeferenced)"
        )
        summary = (
            f"{label}: mean {metrics['mean']}, range {metrics['min']} to {metrics['max']}. "
            f"{metrics['percent_above_threshold']}% of valid pixels have {index.upper()} > {thr:g} "
            f"({INDEX_TARGET[index]}), covering {where}."
        )
        limits = [
            "Surface reflectance offsets (L2A baseline >= 04.00) are not corrected; absolute values may shift slightly."
        ]
        if ha_above is None:
            limits.append("Image is not georeferenced, so areas are reported in pixels.")
        return ToolResult(
            summary=summary, metrics=metrics, overlays=[heat, mask], model_name="NumPy band arithmetic",
            model_version="1.0", used_finetuned=False, limitations=limits,
        )  # fmt: skip
