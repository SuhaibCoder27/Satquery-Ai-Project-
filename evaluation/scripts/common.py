"""Helpers shared by the evaluation scripts. Nothing here produces numbers on its own."""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
RESULTS = REPO / "evaluation" / "results"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
os.environ.setdefault("SATQUERY_EVALUATION_DIR", str(REPO / "evaluation"))


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_result(name: str, data: dict[str, Any]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"wrote {p}")
    return p


def synthetic_info(kind: str):  # type: ignore[no-untyped-def]
    """Image metadata of the given kind (no pixels needed for routing)."""
    from app.geo.loader import ImageInfo

    bands = {
        "rgb": ["R", "G", "B"],
        "multispectral": ["B02", "B03", "B04", "B08", "B11"],
        "sar": ["VV", "VH"],
    }[kind]
    return ImageInfo(
        id=f"synthetic-{kind}", filename=f"{kind}.tif", path="", kind=kind, width=1024, height=1024,
        band_count=len(bands), band_names=bands, dtype="float32" if kind == "sar" else "uint16",
        georeferenced=True, pixel_size_m=10.0 if kind != "rgb" else 0.5, pixel_area_m2=100.0 if kind != "rgb" else 0.25,
        sensor={"rgb": "unknown", "multispectral": "sentinel-2", "sar": "sentinel-1"}[kind],
    )  # fmt: skip


def bar_chart(
    path: Path,
    title: str,
    categories: list[str],
    series: dict[str, list[float | None]],
    ylabel: str,
    ymax: float | None = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#0f6b6e", "#c9822b", "#7c8fa6", "#8a6fb3"]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    n = max(len(series), 1)
    w = 0.8 / n
    for i, (name, vals) in enumerate(series.items()):
        xs = [j + i * w - 0.4 + w / 2 for j in range(len(categories))]
        ys = [v if v is not None else 0 for v in vals]
        bars = ax.bar(xs, ys, w * 0.92, label=name, color=colors[i % len(colors)])
        for b, v in zip(bars, vals, strict=True):
            if v is not None:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height(),
                    f"{v:.2f}" if v <= 1.0 else f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
    ax.set_xticks(range(len(categories)), categories, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    if ymax:
        ax.set_ylim(0, ymax)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    if n > 1:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")
