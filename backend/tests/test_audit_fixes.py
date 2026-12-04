"""Regression tests for the geospatial / security findings of the project audit (docs/PROJECT_AUDIT.md)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine, from_origin

from app.config import get_settings
from app.geo.loader import ImageError, inspect_image
from app.geo.store import get_image_store
from app.tools.spectral import SpectralIndexTool

from .helpers import make_png, make_s2_tif


def _write(path: Path, transform: Affine, crs: str = "EPSG:32644", h: int = 40, w: int = 50) -> Path:
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=3, dtype="uint8", crs=crs, transform=transform
    ) as dst:
        dst.write(np.full((3, h, w), 90, dtype=np.uint8))
    return path


def test_north_up_utm_raster_uses_geo_map(tmp_path):
    info = inspect_image(_write(tmp_path / "ok.tif", from_origin(500000, 2500000, 10, 10)))
    assert info.map_mode == "geo" and info.pixel_size_m == pytest.approx(10.0)


def test_rotated_raster_pixel_size_and_pixel_mode(tmp_path):
    tf = Affine.rotation(30) * Affine.scale(10, -10)  # rotated grid, 10 m pixels
    tf = Affine(tf.a, tf.b, 500000, tf.d, tf.e, 2500000)
    info = inspect_image(_write(tmp_path / "rot.tif", tf))
    assert info.pixel_size_m == pytest.approx(10.0, rel=1e-6)  # not 10*cos(30)
    assert info.georeferenced and info.map_mode == "pixel"  # overlays would drift on a north-up map
    assert info.extra["map_aligned"] is False


def test_south_up_raster_uses_pixel_mode(tmp_path):
    info = inspect_image(_write(tmp_path / "south.tif", Affine(10, 0, 500000, 0, 10, 2500000)))
    assert info.map_mode == "pixel"


def test_large_utm_scene_far_from_central_meridian_is_flagged_as_skewed(tmp_path):
    # 110 km scene (Sentinel-2 tile size) at the edge of a UTM zone: the footprint is visibly rotated in lon/lat
    tf = from_origin(300000, 3000000, 1100, 1100)  # 100 x 100 px of 1.1 km = the same 110 km extent
    info = inspect_image(_write(tmp_path / "tile.tif", tf, h=100, w=100))
    assert info.extra["map_alignment_error_pct"] > 0.5
    assert info.map_mode == "pixel"


def test_missing_crs_is_not_georeferenced(tmp_path):
    with rasterio.open(
        tmp_path / "nocrs.tif", "w", driver="GTiff", height=8, width=8, count=1, dtype="uint8"
    ) as d:
        d.write(np.zeros((1, 8, 8), dtype=np.uint8))
    info = inspect_image(tmp_path / "nocrs.tif")
    assert not info.georeferenced and info.map_mode == "pixel" and info.bounds_wgs84 is None


def test_plain_png_stays_in_pixel_coordinates(tmp_path):
    info = inspect_image(make_png(tmp_path / "a.png"))
    assert info.map_mode == "pixel" and info.pixel_size_m is None


def test_pixel_cap_rejects_huge_images(tmp_path, monkeypatch):
    p = make_png(tmp_path / "big.png", h=100, w=100)
    monkeypatch.setattr(get_settings(), "max_image_pixels", 5000)
    with pytest.raises(ImageError, match="megapixel"):
        inspect_image(p)


def test_corrupt_image_error_does_not_leak_paths(tmp_path):
    bad = tmp_path / "secret_dir" / "broken.tif"
    bad.parent.mkdir()
    bad.write_bytes(b"not a tiff at all")
    with pytest.raises(ImageError) as ei:
        inspect_image(bad, "broken.tif")
    assert "secret_dir" not in str(ei.value) and str(tmp_path) not in str(ei.value)


def test_inferred_band_names_are_flagged_as_limitation(tmp_path):
    p = make_s2_tif(tmp_path / "nodesc.tif", describe=False)
    iid = get_image_store().add_file(p).id
    assert get_image_store().get(iid).extra["bands_inferred"] is True
    r = SpectralIndexTool().run(iid, index="ndvi")
    assert any("assumed" in x for x in r.limitations)


def test_described_bands_have_no_inference_warning(tmp_path):
    iid = get_image_store().add_file(make_s2_tif(tmp_path / "desc.tif")).id
    r = SpectralIndexTool().run(iid, index="ndvi")
    assert not any("assumed" in x for x in r.limitations)


def test_chat_stream_error_has_no_exception_text(client, monkeypatch):
    iid = get_image_store().add_file(make_png(Path(get_settings().data_dir) / "e.png")).id

    def boom(*a, **k):
        raise RuntimeError("SECRET /home/private/file.tif")

    monkeypatch.setattr("app.core.orchestrator.route", boom)
    r = client.post("/api/chat", json={"question": "how many ships?", "image_id": iid})
    assert r.status_code == 200
    assert "SECRET" not in r.text and "private" not in r.text
    assert "event: error" in r.text
    data = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    assert data[-1]["detail"] == "RuntimeError"


def test_chat_unknown_image_message_is_clean(client):
    r = client.post("/api/chat", json={"question": "hi", "image_id": "nope"})
    assert r.status_code == 404
    assert "Image 'Image" not in r.json()["error"]["message"]


def test_ollama_default_url_uses_ipv4_loopback():
    """'localhost' costs about 2.5 s per request on Windows (IPv6 attempted first); Ollama listens on 127.0.0.1."""
    from app.config import Settings

    assert Settings.model_fields["ollama_url"].default == "http://127.0.0.1:11434"


# --- Pillow decodes by content, not extension: only the formats the app advertises may be opened ---------------
def _save(path: Path, fmt: str) -> Path:
    from PIL import Image

    Image.new("RGB" if fmt != "GIF" else "P", (8, 6)).save(path, format=fmt)
    return path


@pytest.mark.parametrize(
    ("fmt", "name"), [("PNG", "a.png"), ("JPEG", "a.jpg"), ("BMP", "a.bmp"), ("WEBP", "a.webp")]
)
def test_supported_image_formats_still_open(tmp_path, fmt, name):
    info = inspect_image(_save(tmp_path / name, fmt))
    assert (info.width, info.height) == (8, 6) and info.kind == "rgb"
    assert get_image_store().add_file(tmp_path / name).id  # also readable through the store (decode path)


@pytest.mark.parametrize(
    ("real_format", "disguised_as"),
    [("GIF", "innocent.png"), ("TIFF", "innocent.jpg"), ("GIF", "innocent.webp"), ("PPM", "innocent.bmp")],
)
def test_files_in_unsupported_formats_are_rejected_even_when_renamed(tmp_path, real_format, disguised_as):
    """GIF / TIFF / PPM decoders carry most of the Pillow advisories; they must not be reachable by renaming."""
    from PIL import Image

    p = tmp_path / disguised_as
    Image.new("RGB" if real_format != "GIF" else "P", (8, 6)).save(p, format=real_format)
    with pytest.raises(ImageError, match="Could not read"):
        inspect_image(p)


def test_xbm_text_disguised_as_png_is_rejected(tmp_path):
    p = tmp_path / "x.png"
    p.write_text("#define t_width 8\n#define t_height 8\nstatic char t_bits[] = {0x00};\n")
    with pytest.raises(ImageError):
        inspect_image(p)
