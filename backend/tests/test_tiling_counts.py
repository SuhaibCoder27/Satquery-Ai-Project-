"""Per-tile sums must count every pixel once: images larger than one tile and not a multiple of the tile size."""

from __future__ import annotations

import numpy as np
import pytest

from app.geo.store import get_image_store
from app.tools.change import ChangeTool
from app.tools.spectral import SpectralIndexTool

from .helpers import make_s2_tif, scene_layout

H, W = 1300, 1500  # both above 1024 and not multiples of it: the last tile used to overlap its neighbour


def add(path) -> str:
    return get_image_store().add_file(path).id


def test_spectral_counts_each_pixel_once_on_a_multi_tile_image(tmp_path):
    sid = add(make_s2_tif(tmp_path / "big.tif", H, W))
    m = SpectralIndexTool().run(sid, index="ndvi").metrics
    assert m["valid_pixels"] == H * W
    assert m["pixels_above_threshold"] == H * (W // 3)  # the middle third is vegetation
    assert m["percent_above_threshold"] == pytest.approx(100 * (W // 3) / W, abs=0.05)
    assert m["hectares_above_threshold"] == pytest.approx(H * (W // 3) * 100 / 10_000, abs=0.01)


def test_change_counts_each_pixel_once_on_a_multi_tile_image(tmp_path):
    cm = scene_layout(H, W)
    block = (cm == 1) & (np.arange(H)[:, None] < 700)  # vegetation turned built-up in the top 700 rows
    after_layout = cm.copy()
    after_layout[block] = 2
    before = add(make_s2_tif(tmp_path / "b.tif", H, W))
    after = add(make_s2_tif(tmp_path / "a.tif", H, W, layout=after_layout, seed=5))
    m = ChangeTool().run(after, before_image_id=before, index="ndvi").metrics
    n_block = int(block.sum())
    assert m["valid_pixels"] == m["total_pixels"] == H * W and m["valid_coverage_percent"] == 100.0
    assert m["changed_pixels"] == n_block
    assert m["percent_changed"] == pytest.approx(100 * n_block / (H * W), abs=0.01)
    veg_before, veg_after = H * (W // 3), H * (W // 3) - n_block
    assert (m["before_pixels"], m["after_pixels"]) == (veg_before, veg_after)
    assert m["valid_coverage_percent"] <= 100.0


def test_partition_tiles_cover_every_pixel_exactly_once():
    from app.geo.tiling import partition_tiles

    for w, h, t in [
        (4500, 4500, 1024),
        (1500, 1300, 1024),
        (1024, 1024, 1024),
        (10, 7, 1024),
        (2049, 1, 1024),
    ]:
        cover = np.zeros((h, w), dtype=np.int32)
        for tile in partition_tiles(w, h, t):
            cover[tile.y : tile.y + tile.h, tile.x : tile.x + tile.w] += 1
        assert (cover == 1).all(), (w, h, t)
