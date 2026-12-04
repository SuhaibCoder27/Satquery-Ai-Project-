"""The PDF's evidence image must show the change layer, not bury it under an index heatmap.

Found when the exported report of a Change Studio comparison was opened: the NDVI heatmap (added to the turn after the
change map) was drawn on top of it, so the changed area could not be seen in the report.
"""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app.geo.store import get_image_store
from app.reports.pdf import render_evidence

from .helpers import make_png


def _overlay(path, layer_type: str, rgba: tuple[int, int, int, int], opacity: float = 1.0):
    Image.fromarray(np.full((4, 4, 4), rgba, dtype=np.uint8)).save(path)
    return SimpleNamespace(path=str(path), kind="png", layer_type=layer_type, meta={"opacity": opacity})


def _centre_pixel(png: bytes) -> tuple[int, int, int]:
    im = Image.open(io.BytesIO(png)).convert("RGB")
    return im.getpixel((im.width // 2, im.height // 2))


def test_change_layer_is_drawn_above_a_heatmap_whatever_order_they_were_saved_in(tmp_path):
    info = get_image_store().add_file(make_png(tmp_path / "base.png", 40, 60))
    change = _overlay(tmp_path / "change.png", "change", (255, 0, 0, 255))  # opaque red
    heat = _overlay(tmp_path / "heat.png", "heatmap", (0, 255, 0, 255))  # opaque green

    # the real order: the change tool ran first, the spectral tool (heatmap) second
    assert _centre_pixel(render_evidence(info, [change, heat])) == (255, 0, 0)
    assert _centre_pixel(render_evidence(info, [heat, change])) == (255, 0, 0)


def test_masks_sit_between_heatmaps_and_change(tmp_path):
    info = get_image_store().add_file(make_png(tmp_path / "base2.png", 40, 60))
    heat = _overlay(tmp_path / "h.png", "heatmap", (0, 255, 0, 255))
    mask = _overlay(tmp_path / "m.png", "mask", (0, 0, 255, 255))
    assert _centre_pixel(render_evidence(info, [mask, heat])) == (0, 0, 255)  # mask above heatmap


def test_a_single_overlay_and_no_overlay_still_render(tmp_path):
    info = get_image_store().add_file(make_png(tmp_path / "base3.png", 40, 60))
    assert render_evidence(info, [])[:4] == b"\x89PNG"
    one = _overlay(tmp_path / "one.png", "heatmap", (9, 9, 9, 255))
    assert _centre_pixel(render_evidence(info, [one])) == (9, 9, 9)
