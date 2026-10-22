"""Prepare the demo sample slots in data/samples/.

The project does not bundle real imagery (licences differ). You provide public sources; this script downloads
or copies them into the file names the app expects, and reports what is still missing.

  python scripts/prepare_demo.py --status                     # what is present / missing
  python scripts/prepare_demo.py --sources data/samples/sources.json     # download URLs you listed
  python scripts/prepare_demo.py --local harbour=C:/pics/port.jpg city_before=a.tif city_after=b.tif
  python scripts/prepare_demo.py --synthetic                  # offline stand-ins for the Sentinel slots (NOT real imagery)

Slots / file stems: harbour, airport, farmland, flood_area, city_before + city_after, sar_flood (+ sar_preflood),
sentinel2_scene. Large images are kept as they are (the app tiles them); PNG/JPG/TIF are all accepted.
Synthetic scenes exist only so the spectral / change / SAR flood tools can be demonstrated without downloads; they
must never be used for evaluation or described as real data.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "data" / "samples"
EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")

SLOTS: dict[str, dict] = {
    "harbour": {"stems": ["harbour"], "what": "aerial RGB view of a harbour with vessels"},
    "airport": {"stems": ["airport"], "what": "aerial RGB view of an airport apron with aircraft"},
    "farmland": {"stems": ["farmland"], "what": "aerial/satellite RGB view of agricultural land"},
    "flood_area": {"stems": ["flood_area"], "what": "aerial RGB view of an inundated area"},
    "city_growth": {
        "stems": ["city_before", "city_after"],
        "what": "the same area on two dates (RGB or multispectral)",
    },
    "sar_flood": {
        "stems": ["sar_flood", "sar_preflood"],
        "what": "Sentinel-1 VV/VH GeoTIFF (+ optional pre-flood scene)",
        "optional": ["sar_preflood"],
    },
    "sentinel2_scene": {
        "stems": ["sentinel2_scene"],
        "what": "Sentinel-2 multispectral GeoTIFF (B02, B03, B04, B08, B11 or 12-band stack)",
    },
}


def find(stem: str) -> Path | None:
    for ext in EXTS:
        p = SAMPLES / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def status() -> int:
    missing = 0
    print(f"Sample folder: {SAMPLES}\n")
    for sid, slot in SLOTS.items():
        for stem in slot["stems"]:
            p = find(stem)
            opt = stem in slot.get("optional", [])
            mark = "ok     " if p else ("optional" if opt else "MISSING")
            if not p and not opt:
                missing += 1
            print(f"  [{mark}] {sid:16} {stem:16} {p.name if p else '-':24} ({slot['what']})")
    print(f"\n{missing} required file(s) missing." if missing else "\nAll required samples are present.")
    if missing:
        print(
            "Provide them with --sources / --local, or see docs/USER_GUIDE.md. Missing slots are greyed out in the UI."
        )
    return 0


_CONTENT_TYPE_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/tiff": ".tif",
    "image/geotiff": ".tif",
    "application/geotiff": ".tif",
}


def _ext_of(url: str, content_type: str | None = None, explicit: str | None = None) -> str | None:
    """File extension to save as: the explicit ``ext`` from sources.json, else the URL's, else the Content-Type's."""
    if explicit:
        ext = explicit.lower() if explicit.startswith(".") else "." + explicit.lower()
        return ext if ext in EXTS else None
    ext = Path(urllib.parse.urlparse(url).path).suffix.lower()
    if ext in EXTS:
        return ext
    return _CONTENT_TYPE_EXT.get((content_type or "").split(";")[0].strip().lower())


def download(stem: str, url: str, ext: str | None = None) -> None:
    print(f"  downloading {stem} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "SatQueryAI-demo-prep/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 (user-provided URL)
        use = _ext_of(url, r.headers.get("Content-Type"), ext)
        if use is None:
            raise ValueError(
                'cannot tell the file type from the URL or the server; add "ext": "tif" (or png/jpg) to this entry'
            )
        dest = SAMPLES / f"{stem}{use}"
        with open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
    print(f"    saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def from_sources(path: Path) -> None:
    spec = json.loads(path.read_text(encoding="utf-8"))
    for stem, item in spec.items():
        if stem.startswith("_"):
            continue
        url = item["url"] if isinstance(item, dict) else item
        ext = item.get("ext") if isinstance(item, dict) else None
        if not url:
            print(f"  skip {stem}: no url given")
            continue
        try:
            download(stem, url, ext)
        except Exception as exc:  # network errors are reported, not fatal
            print(f"  FAILED {stem}: {exc}", file=sys.stderr)


def from_local(pairs: list[str]) -> None:
    for pair in pairs:
        stem, _, src = pair.partition("=")
        p = Path(src)
        if not p.exists() or p.suffix.lower() not in EXTS:
            print(f"  skip {pair}: file missing or unsupported type", file=sys.stderr)
            continue
        shutil.copyfile(p, SAMPLES / f"{stem}{p.suffix.lower()}")
        print(f"  copied {p.name} -> {stem}{p.suffix.lower()}")


def synthetic() -> None:
    """Offline stand-ins: Sentinel-2-like scene, SAR pair, RGB before/after city blocks. NOT real imagery."""
    import numpy as np
    import rasterio
    from PIL import Image
    from rasterio.transform import from_origin

    rng = np.random.default_rng(42)
    h, w = 512, 768
    cm = np.zeros((h, w), dtype=np.uint8)  # water | vegetation | built-up thirds
    cm[:, w // 3 : 2 * w // 3] = 1
    cm[:, 2 * w // 3 :] = 2
    refl = {  # B02 B03 B04 B08 B11, typical surface reflectance x10000
        0: (600, 800, 500, 200, 100), 1: (400, 700, 400, 4000, 1800), 2: (1200, 1300, 1500, 1800, 2600),
    }  # fmt: skip
    names = ["B02", "B03", "B04", "B08", "B11"]
    data = np.zeros((5, h, w), dtype="uint16")
    for c, vals in refl.items():
        for b, v in enumerate(vals):
            data[b][cm == c] = v
    data = np.clip(data.astype("int32") + rng.integers(-60, 60, data.shape), 0, 10000).astype("uint16")

    def write(path: Path, arr, names_, dtype, crs, tf) -> None:
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=arr.shape[1],
            width=arr.shape[2],
            count=arr.shape[0],
            dtype=dtype,
            crs=crs,
            transform=tf,
        ) as d:
            d.write(arr.astype(dtype))
            for i, n in enumerate(names_, 1):
                d.set_band_description(i, n)
            d.update_tags(SATQUERY_DATA="SYNTHETIC demo data - not real imagery")

    write(
        SAMPLES / "sentinel2_scene.tif",
        data,
        names,
        "uint16",
        "EPSG:32644",
        from_origin(500000, 2500000, 10, 10),
    )
    # SAR: land ~0.2 linear backscatter, water ~0.005; pre-flood has a narrower river
    for name, water in (("sar_preflood", (0, 120)), ("sar_flood", (0, 300))):
        vv = rng.gamma(20, 0.2 / 20, (h, w)).astype("float32")
        vv[:, water[0] : water[1]] = rng.gamma(20, 0.005 / 20, (h, water[1] - water[0]))
        write(
            SAMPLES / f"{name}.tif",
            np.stack([vv, vv * 0.4]),
            ["VV", "VH"],
            "float32",
            "EPSG:4326",
            from_origin(78.0, 17.0, 0.0001, 0.0001),
        )
    # RGB before/after: green field with a growing grey block
    for name, size in (("city_before", 120), ("city_after", 300)):
        img = np.zeros((h, w, 3), dtype="uint8")
        img[...] = (70, 120, 60)
        img += rng.integers(0, 12, img.shape).astype("uint8")
        img[100 : 100 + size // 2, 150 : 150 + size] = (150, 150, 150)
        Image.fromarray(img).save(SAMPLES / f"{name}.png")
    print(
        "  wrote synthetic: sentinel2_scene.tif, sar_flood.tif, sar_preflood.tif, city_before.png, city_after.png"
    )
    print("  NOTE: synthetic data is for UI demonstration only.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--sources", type=Path)
    ap.add_argument("--local", nargs="+", metavar="STEM=PATH")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    SAMPLES.mkdir(parents=True, exist_ok=True)
    if a.sources:
        from_sources(a.sources)
    if a.local:
        from_local(a.local)
    if a.synthetic:
        synthetic()
    return status()


if __name__ == "__main__":
    raise SystemExit(main())
