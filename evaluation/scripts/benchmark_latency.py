"""Latency benchmark per tool on this machine / hardware profile.

Usage:  python evaluation/scripts/benchmark_latency.py [--image PATH] [--runs 5] [--tools detect_objects ...]
Run it once per hardware profile (e.g. on the CPU laptop with SATQUERY_PROFILE=lite and on a GPU machine with
SATQUERY_PROFILE=gpu); each run writes evaluation/results/latency_benchmark_<profile>.json.

Optical tools use --image (default: data/samples/harbour.* if present, otherwise a generated noise image, which is
recorded in the output). Spectral / change / flood tools use generated Sentinel-2 / Sentinel-1 style rasters of
the same size, since real scenes are not bundled. "cold_ms" is the first call (includes lazy model loading).
"""

from __future__ import annotations

import argparse
import platform
import statistics
import tempfile
from pathlib import Path

import numpy as np
from common import REPO, RESULTS, bar_chart, now_iso, write_result


def rss_mb() -> float | None:
    """Resident memory of this process in MB (None if psutil is not installed)."""
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.Process().memory_info().rss / 1e6, 1)


def make_rasters(tmp: Path, size: int) -> dict[str, Path]:
    import rasterio
    from rasterio.transform import from_origin

    rng = np.random.default_rng(0)
    paths: dict[str, Path] = {}
    names = ["B02", "B03", "B04", "B08", "B11"]
    for key in ("s2_after", "s2_before"):
        p = tmp / f"{key}.tif"
        data = (rng.random((5, size, size)) * 3000 + 200).astype("uint16")
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            height=size,
            width=size,
            count=5,
            dtype="uint16",
            crs="EPSG:32644",
            transform=from_origin(500000, 2500000, 10, 10),
        ) as d:
            d.write(data)
            for i, n in enumerate(names, 1):
                d.set_band_description(i, n)
        paths[key] = p
    p = tmp / "s1.tif"
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        height=size,
        width=size,
        count=2,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(78, 17, 0.0001, 0.0001),
    ) as d:
        d.write(rng.gamma(20, 0.2 / 20, (2, size, size)).astype("float32"))
        d.set_band_description(1, "VV")
        d.set_band_description(2, "VH")
    paths["s1"] = p
    return paths


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, default=None)
    ap.add_argument("--size", type=int, default=1024, help="side length of generated rasters")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--tools", nargs="*", default=None)
    a = ap.parse_args()

    from app.core.device import cuda_available, resolved_profile, torch_device
    from app.db.session import init_db
    from app.geo.store import get_image_store
    from app.tools.base import get_registry

    init_db()
    store, reg = get_image_store(), get_registry()
    tmp = Path(tempfile.mkdtemp(prefix="satquery_bench_"))
    rasters = make_rasters(tmp, a.size)
    optical = a.image or next(iter(sorted((REPO / "data" / "samples").glob("harbour.*"))), None)
    if optical is None:
        from PIL import Image

        optical = tmp / "noise.png"
        Image.fromarray((np.random.default_rng(1).random((a.size, a.size, 3)) * 255).astype("uint8")).save(
            optical
        )
        optical_note = f"generated noise image {a.size}x{a.size}"
    else:
        optical_note = str(optical)
    ids = {k: store.add_file(p, copy=False).id for k, p in {**rasters, "optical": Path(optical)}.items()}

    plan: dict[str, tuple[str, dict]] = {
        "describe_scene": ("optical", {}),
        "answer_visual_question": ("optical", {"question": "Is there a harbour?"}),
        "detect_objects": ("optical", {}),
        "segment_land_cover": ("optical", {}),
        "spectral_index": ("s2_after", {"index": "ndvi"}),
        "detect_change": (
            "s2_after",
            {"before_image_id": ids["s2_before"], "index": "ndvi"},
        ),
        "map_flood_sar": ("s1", {}),
    }
    out: dict[str, dict] = {}
    for tool_name, (img_key, args) in plan.items():
        if a.tools and tool_name not in a.tools:
            continue
        tool = reg.get(tool_name)
        try:
            times: list[float] = []
            for _ in range(a.runs + 1):
                res = tool.run(ids[img_key], **args)
                times.append(res.latency_ms)
        except Exception as exc:  # model weights missing or offline: record, do not crash
            out[tool_name] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            print(f"{tool_name}: FAILED {exc}")
            continue
        warm = sorted(times[1:])
        out[tool_name] = {
            "cold_ms": round(times[0], 1),
            "mean_ms": round(statistics.fmean(warm), 1),
            "p50_ms": round(statistics.median(warm), 1),
            "p95_ms": round(warm[min(len(warm) - 1, int(round(0.95 * (len(warm) - 1))))], 1),
            "n": len(warm),
            "image": optical_note if img_key == "optical" else f"generated {a.size}x{a.size} raster",
            "model": res.model_name,
            "used_finetuned": res.used_finetuned,
            # whole-process RSS after this tool: cumulative with every model loaded so far, not per-tool peak
            "process_rss_mb_after": rss_mb(),
        }
        print(tool_name, out[tool_name])

    profile = resolved_profile()
    cpu = platform.processor() or platform.machine()
    write_result(
        f"latency_benchmark_{profile}",
        {
            "generated_at": now_iso(),
            "profile": profile,
            "device": torch_device(),
            "cuda_available": cuda_available(),
            "cpu": cpu,
            "platform": platform.platform(),
            "runs_per_tool": a.runs,
            "tools": {k: v for k, v in out.items() if "error" not in v},
            "failed": {k: v["error"] for k, v in out.items() if "error" in v},
        },
    )
    ok = {k: v for k, v in out.items() if "error" not in v}
    if ok:
        bar_chart(
            RESULTS / f"latency_{profile}.png",
            f"Mean warm latency per tool ({profile} profile, {torch_device()})",
            [k.replace("_", "\n") for k in ok],
            {"mean ms": [v["mean_ms"] for v in ok.values()]},
            "milliseconds",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
