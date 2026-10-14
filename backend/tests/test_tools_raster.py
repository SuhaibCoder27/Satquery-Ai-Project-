"""Spectral, change and SAR flood tools on synthetic rasters (no ML models needed)."""

from __future__ import annotations

import numpy as np
import pytest

from app.geo.store import get_image_store
from app.tools.base import ToolError
from app.tools.change import ChangeTool
from app.tools.flood import FloodTool
from app.tools.spectral import SpectralIndexTool

from .helpers import make_png, make_rgb_tif, make_s2_tif, make_sar_tif, scene_layout


def add(path) -> str:
    return get_image_store().add_file(path).id


H, W = 60, 90


# --- spectral ---------------------------------------------------------------
@pytest.fixture(scope="module")
def s2_id(tmp_path_factory) -> str:
    return add(make_s2_tif(tmp_path_factory.mktemp("s2") / "scene.tif", H, W))


@pytest.mark.parametrize("index", ["ndvi", "ndwi", "ndbi"])
def test_spectral_index_area_matches_layout(s2_id, index):
    r = SpectralIndexTool().run(s2_id, index=index)
    m = r.metrics
    assert m["index"] == index.upper()
    assert m["percent_above_threshold"] == pytest.approx(100 / 3, abs=0.05)
    assert m["hectares_above_threshold"] == pytest.approx(H * (W // 3) * 100 / 10_000, abs=0.01)  # 18 ha
    assert m["valid_pixels"] == H * W
    assert {o.layer_type for o in r.overlays} == {"heatmap", "mask"}
    assert str(m["hectares_above_threshold"]) in r.summary and r.used_finetuned is False
    assert r.latency_ms > 0


def test_spectral_threshold_and_stats(s2_id):
    r = SpectralIndexTool().run(s2_id, index="ndvi", threshold=0.95)
    assert r.metrics["pixels_above_threshold"] == 0
    r2 = SpectralIndexTool().run(s2_id, index="ndvi", threshold=-0.9)
    assert r2.metrics["percent_above_threshold"] == pytest.approx(100.0)
    assert r2.metrics["min"] < 0 < r2.metrics["max"]


def test_ndvi_on_rgb_explains_nir_is_required(tmp_path):
    rid = add(make_rgb_tif(tmp_path / "rgb.tif"))
    with pytest.raises(ToolError) as e:
        SpectralIndexTool().run(rid, index="ndvi")
    assert "NIR" in str(e.value) and "rgb" in str(e.value)
    with pytest.raises(ToolError, match="SWIR|shortwave"):
        SpectralIndexTool().run(
            add(make_s2_tif(tmp_path / "nos.tif", names=["B02", "B03", "B04", "B08"])), index="ndbi"
        )
    with pytest.raises(ToolError, match="Unknown index"):
        SpectralIndexTool().run(rid, index="evi")


def test_spectral_non_georeferenced_reports_pixels(tmp_path):
    # 4-band uint16 non-georeferenced tif is read as B02,B03,B04,B08 multispectral
    p = make_s2_tif(tmp_path / "plain.tif", names=["B02", "B03", "B04", "B08"], describe=False)
    import rasterio

    with rasterio.open(p) as src:
        data, prof = src.read(), src.profile
    prof.update(crs=None, transform=rasterio.Affine.identity())
    q = tmp_path / "plain2.tif"
    with rasterio.open(q, "w", **prof) as dst:
        dst.write(data)
    r = SpectralIndexTool().run(add(q), index="ndvi")
    assert r.metrics["hectares_above_threshold"] is None
    assert "pixels" in r.summary and any("georeferenced" in lim for lim in r.limitations)


# --- change -----------------------------------------------------------------
def _layout_with_block(kind_from: int, kind_to: int, rows: int) -> np.ndarray:
    cm = scene_layout(H, W)
    sel = (cm == kind_from) & (np.arange(H)[:, None] < rows)
    cm[sel] = kind_to
    return cm


def test_change_ndvi_vegetation_loss(tmp_path):
    before = add(make_s2_tif(tmp_path / "b.tif", H, W))
    after = add(make_s2_tif(tmp_path / "a.tif", H, W, layout=_layout_with_block(1, 2, 30), seed=5))
    r = ChangeTool().run(after, before_image_id=before, index="ndvi")
    m = r.metrics
    assert m["decrease_pixels"] == 30 * 30 and m["increase_pixels"] == 0
    assert m["changed_hectares"] == pytest.approx(9.0)
    assert (m["before_hectares"], m["after_hectares"], m["net_change_hectares"]) == (18.0, 9.0, -9.0)
    assert r.overlays[0].layer_type == "change" and not r.used_finetuned
    assert "net -9.0 ha" in r.summary


def test_change_ndwi_water_gain(tmp_path):
    before = add(make_s2_tif(tmp_path / "b.tif", H, W))
    after = add(make_s2_tif(tmp_path / "a.tif", H, W, layout=_layout_with_block(1, 0, 60), seed=7))
    r = ChangeTool().run(after, before_image_id=before, index="ndwi")
    assert r.metrics["increase_hectares"] == pytest.approx(18.0)
    assert r.metrics["net_change_hectares"] == pytest.approx(18.0)


def test_change_auto_and_rgb_baseline(tmp_path):
    before = add(make_s2_tif(tmp_path / "b.tif", H, W))
    after = add(make_s2_tif(tmp_path / "a.tif", H, W, layout=_layout_with_block(1, 2, 30), seed=5))
    assert ChangeTool().run(after, before_image_id=before).metrics["index"] == "NDVI"
    # RGB pair with one changed block
    rgb_a = make_rgb_tif(tmp_path / "r1.tif", 64, 96)
    import rasterio

    with rasterio.open(rgb_a) as src:
        data, prof = src.read(), src.profile
    data = np.full_like(data, 100)
    data2 = data.copy()
    data2[:, :32, :48] = 230  # changed block = 32*48 px
    paths = []
    for name, d in (("r_before.tif", data), ("r_after.tif", data2)):
        pth = tmp_path / name
        with rasterio.open(pth, "w", **prof) as dst:
            dst.write(d)
        paths.append(add(pth))
    r = ChangeTool().run(paths[1], before_image_id=paths[0], index="rgb")
    assert r.metrics["changed_pixels"] == 32 * 48
    assert r.metrics["index"] == "RGB"


def test_change_requires_second_image_and_overlap(tmp_path):
    a = add(make_s2_tif(tmp_path / "a.tif", H, W))
    with pytest.raises(ToolError, match="two images"):
        ChangeTool().run(a)
    with pytest.raises(ToolError, match="same file"):
        ChangeTool().run(a, before_image_id=a)
    far = add(make_s2_tif(tmp_path / "far.tif", H, W, origin=(900000.0, 2900000.0)))
    with pytest.raises(ToolError, match="overlap"):
        ChangeTool().run(a, before_image_id=far)
    png1, png2 = add(make_png(tmp_path / "p1.png", 80, 120)), add(make_png(tmp_path / "p2.png", 120, 80))
    with pytest.raises(ToolError, match="aspect"):
        ChangeTool().run(png1, before_image_id=png2)


def test_change_warns_when_misaligned(tmp_path):
    rng = np.random.default_rng(0)
    base = rng.random((256, 256)).astype(np.float32)
    import rasterio
    from rasterio.transform import from_origin

    def write(name, arr):
        p = tmp_path / name
        data = np.stack([arr * 1000 + 200] * 4).astype(np.uint16)  # B02,B03,B04,B08 all equal -> ndvi ~ 0
        data[3] = (arr * 3000 + 500).astype(np.uint16)
        with rasterio.open(
            p, "w", driver="GTiff", height=256, width=256, count=4, dtype="uint16",
            crs="EPSG:32644", transform=from_origin(500000, 2500000, 10, 10),
        ) as dst:  # fmt: skip
            dst.write(data)
            for i, n in enumerate(["B02", "B03", "B04", "B08"], 1):
                dst.set_band_description(i, n)
        return add(p)

    a, b = write("a.tif", base), write("b.tif", np.roll(base, (12, 9), axis=(0, 1)))
    r = ChangeTool().run(a, before_image_id=b, index="ndvi")
    assert any("misaligned" in lim for lim in r.limitations)


# --- SAR flood -------------------------------------------------------------
def test_flood_baseline_otsu(tmp_path):
    sid = add(make_sar_tif(tmp_path / "s1.tif", 64, 96, water_cols=(0, 32)))
    r = FloodTool().run(sid)
    m = r.metrics
    assert m["threshold_method"] == "otsu" and -26 <= m["threshold_db"] <= -10
    assert m["percent_water"] == pytest.approx(100 * 32 / 96, abs=2.5)
    info = get_image_store().get(sid)
    assert m["water_hectares"] == pytest.approx(m["water_pixels"] * info.pixel_area_m2 / 10_000, abs=0.01)
    assert r.overlays[0].layer_type == "mask" and not r.used_finetuned
    assert any("pre-flood" in lim for lim in r.limitations)


def test_flood_accepts_db_input_and_manual_threshold(tmp_path):
    sid = add(make_sar_tif(tmp_path / "s1db.tif", 64, 96, water_cols=(0, 32), db=True))
    r = FloodTool().run(sid, threshold_db=-16.0)
    assert r.metrics["threshold_method"] == "user" and r.metrics["threshold_db"] == -16.0
    assert r.metrics["percent_water"] == pytest.approx(100 * 32 / 96, abs=2.5)


def test_flood_with_before_image_separates_new_flooding(tmp_path):
    before = add(make_sar_tif(tmp_path / "pre.tif", 64, 96, water_cols=(0, 16), seed=1))
    after = add(make_sar_tif(tmp_path / "post.tif", 64, 96, water_cols=(0, 48), seed=2))
    r = FloodTool().run(after, before_image_id=before)
    assert r.metrics["new_flood_pixels"] == pytest.approx(64 * 32, rel=0.12)
    assert r.metrics["before_water_pixels"] == pytest.approx(64 * 16, rel=0.15)
    assert "newly flooded" in r.summary


def test_flood_rejects_non_sar(tmp_path):
    with pytest.raises(ToolError, match="Sentinel-1"):
        FloodTool().run(add(make_rgb_tif(tmp_path / "rgb.tif")))
    with pytest.raises(ToolError, match="not found"):
        FloodTool().run("does-not-exist")
