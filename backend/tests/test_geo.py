from __future__ import annotations

import math

import numpy as np
import pytest

from app.geo.bands import band_index, canonical_band_name, infer_band_names
from app.geo.loader import ImageError, inspect_image, read_bands, read_rgb, to_db
from app.geo.tiling import (
    Detection,
    Tile,
    TileAccumulator,
    make_tiles,
    merge_tile_detections,
    nms_obb,
    obb_iou,
)
from app.geo.transform import detections_to_geojson, pixel_to_lonlat, pixels_to_hectares

from .helpers import make_png, make_rgb_tif, make_s2_tif, make_sar_tif


# --- bands ------------------------------------------------------------------
def test_canonical_names():
    assert canonical_band_name("B4") == "B04"
    assert canonical_band_name("b8a") == "B8A"
    assert canonical_band_name("NIR") == "B08"
    assert canonical_band_name("vv") == "VV"
    assert canonical_band_name("") is None


@pytest.mark.parametrize(
    ("count", "dtype", "kind", "sensor"),
    [(1, "uint8", "grayscale", "unknown"), (2, "float32", "sar", "sentinel-1"), (3, "uint8", "rgb", "unknown"),
     (4, "uint16", "multispectral", "sentinel-2"), (4, "uint8", "rgb", "unknown"),
     (12, "uint16", "multispectral", "sentinel-2"), (13, "uint16", "multispectral", "sentinel-2")],
)  # fmt: skip
def test_infer_band_names(count, dtype, kind, sensor):
    names, k, s = infer_band_names(count, None, dtype)
    assert len(names) == count and k == kind and s == sensor


def test_band_index_roles():
    names = ["B02", "B03", "B04", "B08", "B11"]
    assert band_index(names, "nir") == 3
    assert band_index(names, "swir") == 4
    assert band_index(["R", "G", "B"], "red") == 0
    assert band_index(["R", "G", "B"], "nir") is None


# --- loading ---------------------------------------------------------------
def test_inspect_s2_geotiff(tmp_path):
    p = make_s2_tif(tmp_path / "s2.tif")
    info = inspect_image(p)
    assert info.kind == "multispectral" and info.sensor == "sentinel-2"
    assert info.georeferenced and info.crs == "EPSG:32644"
    assert info.pixel_size_m == pytest.approx(10.0)
    assert info.pixel_area_m2 == pytest.approx(100.0)
    assert info.has("nir", "red", "green", "swir")
    w, s, e, n = info.bounds_wgs84
    assert w < e and s < n and 70 < w < 85  # UTM 44N is around 78E
    assert info.map_mode == "geo"


def test_inspect_geographic_pixel_size(tmp_path):
    info = inspect_image(make_sar_tif(tmp_path / "s1.tif"))
    assert info.kind == "sar" and info.band_names == ["VV", "VH"]
    # 0.0001 deg ~ 11 m in latitude
    assert 9 < info.pixel_size_m < 12


def test_plain_images_are_not_georeferenced(tmp_path):
    for info in (
        inspect_image(make_png(tmp_path / "a.png")),
        inspect_image(make_rgb_tif(tmp_path / "b.tif", crs=None)),
    ):
        assert not info.georeferenced and info.pixel_area_m2 is None
        assert info.map_mode == "pixel"
        assert info.map_bounds() == [[0.0, 0.0], [float(info.height), float(info.width)]]


def test_unsupported_and_corrupt(tmp_path):
    bad = tmp_path / "x.tif"
    bad.write_bytes(b"not a tiff")
    with pytest.raises(ImageError):
        inspect_image(bad)
    with pytest.raises(ImageError):
        inspect_image(tmp_path / "a.gif")


def test_read_bands_window_and_resample(tmp_path):
    info = inspect_image(make_s2_tif(tmp_path / "s2.tif", h=60, w=90))
    full = read_bands(info, [info.idx("nir")])
    assert full.shape == (1, 60, 90) and full.dtype == np.float32
    win = read_bands(info, [0, 1], window=(10, 5, 20, 10))
    assert win.shape == (2, 10, 20)
    small = read_bands(info, [0], out_shape=(30, 45))
    assert small.shape == (1, 30, 45)
    png = inspect_image(make_png(tmp_path / "a.png", 40, 50))
    assert read_bands(png, window=(0, 0, 10, 10)).shape == (3, 10, 10)


def test_rgb_preview_stretch_multispectral_and_sar(tmp_path):
    ms = inspect_image(make_s2_tif(tmp_path / "s2.tif"))
    rgb = read_rgb(ms)
    assert rgb.shape == (60, 90, 3) and rgb.dtype == np.uint8
    assert rgb.max() > 200 and rgb.min() < 60  # stretched to use the range
    sar = inspect_image(make_sar_tif(tmp_path / "s1.tif"))
    g = read_rgb(sar)
    assert g.shape[2] == 3 and np.array_equal(g[..., 0], g[..., 1])
    # water (dark) columns should be darker than land after the dB stretch
    assert g[:, :20].mean() < g[:, 60:].mean()


def test_to_db_handles_linear_and_db():
    assert to_db(np.array([0.1]))[0] == pytest.approx(-10.0)
    assert to_db(np.array([-12.0, -3.0])).tolist() == [-12.0, -3.0]


# --- transform ---------------------------------------------------------------
def test_pixel_to_lonlat_and_hectares(tmp_path):
    info = inspect_image(make_s2_tif(tmp_path / "s2.tif"))
    lon, lat = pixel_to_lonlat(info, np.array([0, 90]), np.array([0, 60]))
    assert lon[1] > lon[0] and lat[1] < lat[0]
    assert pixels_to_hectares(info, 10_000) == pytest.approx(100.0)  # 10k px x 100 m2 = 100 ha
    assert pixels_to_hectares(inspect_image(make_png(tmp_path / "a.png")), 5) is None


def test_geojson_modes(tmp_path):
    d = [Detection(50, 30, 20, 10, math.radians(30), 0.9, "ship")]
    geo = detections_to_geojson(inspect_image(make_s2_tif(tmp_path / "s2.tif")), d)
    f = geo["features"][0]
    assert f["properties"]["class"] == "ship" and f["properties"]["length_m"] == pytest.approx(200.0)
    lon, lat = f["geometry"]["coordinates"][0][0]
    assert 70 < lon < 85 and 20 < lat < 25
    plain = inspect_image(make_png(tmp_path / "a.png", 80, 120))
    ring = detections_to_geojson(plain, d)["features"][0]["geometry"]["coordinates"][0]
    assert ring[0] == ring[-1] and all(0 <= y <= 80 for _, y in ring)


# --- tiling ------------------------------------------------------------------
def test_make_tiles_cover_image():
    tiles = make_tiles(2500, 1800, tile=1024, overlap=0.2)
    covered = np.zeros((1800, 2500), dtype=bool)
    for t in tiles:
        assert t.x + t.w <= 2500 and t.y + t.h <= 1800
        covered[t.y : t.y + t.h, t.x : t.x + t.w] = True
    assert covered.all()
    assert len(make_tiles(500, 400, tile=1024)) == 1
    with pytest.raises(ValueError):
        make_tiles(10, 10, tile=0)


def test_obb_iou_and_nms():
    a = Detection(50, 50, 40, 20, 0.0, 0.9, "ship")
    assert obb_iou(a, a) == pytest.approx(1.0)
    far = Detection(200, 200, 40, 20, 0.0, 0.8, "ship")
    assert obb_iou(a, far) == 0.0
    rot = Detection(50, 50, 40, 20, math.pi / 2, 0.8, "ship")
    assert 0.2 < obb_iou(a, rot) < 0.5
    dup = Detection(51, 50, 40, 20, 0.0, 0.5, "ship")
    other_class = Detection(51, 50, 40, 20, 0.0, 0.5, "plane")
    kept = nms_obb([a, dup, far, other_class], 0.5)
    assert {(d.cls, round(d.cx)) for d in kept} == {("ship", 50), ("ship", 200), ("plane", 51)}


def test_merge_tile_detections_dedupes_overlap_and_drops_edge_cuts():
    W, H = 1500, 600
    t1, t2 = Tile(0, 0, 1024, 600), Tile(476, 0, 1024, 600)
    # one ship at global x=800 seen by both tiles (tile-local x=800 and x=324)
    s1 = Detection(800, 300, 40, 20, 0.0, 0.9, "ship")
    s2 = Detection(324, 300, 40, 20, 0.0, 0.85, "ship")
    cut = Detection(1010, 100, 30, 20, 0.0, 0.95, "ship")  # cut by t1's right border (interior)
    merged = merge_tile_detections([(t1, [s1, cut]), (t2, [s2])], W, H)
    assert len(merged) == 1 and merged[0].cx == pytest.approx(800)


def test_tile_accumulator_averages_overlap():
    acc = TileAccumulator(4, 6, channels=1)
    acc.add(Tile(0, 0, 4, 4), np.full((4, 4), 2.0, dtype=np.float32))
    acc.add(Tile(2, 0, 4, 4), np.full((4, 4), 4.0, dtype=np.float32))
    out = acc.result()[0]
    assert out[0, 0] == 2.0 and out[0, 5] == 4.0 and out[0, 3] == 3.0


# --- API ---------------------------------------------------------------------
def test_upload_metadata_preview_roundtrip(client, tmp_path):
    p = make_s2_tif(tmp_path / "scene.tif")
    with open(p, "rb") as f:
        r = client.post("/api/images", files={"file": ("scene.tif", f, "image/tiff")})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["kind"] == "multispectral" and body["map"]["mode"] == "geo" and "path" not in body
    iid = body["id"]
    assert client.get(f"/api/images/{iid}").json()["band_count"] == 12
    prev = client.get(f"/api/images/{iid}/preview")
    assert prev.status_code == 200 and prev.headers["content-type"] == "image/png"
    assert prev.content[:4] == b"\x89PNG"
    assert any(i["id"] == iid for i in client.get("/api/images").json())
    assert client.delete(f"/api/images/{iid}").status_code == 204
    assert client.get(f"/api/images/{iid}").status_code == 404


def test_upload_rejects_bad_files(client):
    r = client.post("/api/images", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_image"
    r = client.post("/api/images", files={"file": ("a.png", b"", "image/png")})
    assert r.status_code == 400
    r = client.post("/api/images", files={"file": ("a.png", b"junk-not-png", "image/png")})
    assert r.status_code == 415


def test_upload_size_limit(client, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 0)
    r = client.post("/api/images", files={"file": ("a.png", b"123", "image/png")})
    assert r.status_code == 413 and r.json()["error"]["code"] == "file_too_large"
