"""Plain data types of the live module."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Source = Literal["sentinel-2", "sentinel-1"]

# Band roles we stack (order = band order in the saved GeoTIFF) and the STAC asset that supplies each.
S2_STACK: list[tuple[str, str]] = [
    ("B02", "blue"),
    ("B03", "green"),
    ("B04", "red"),
    ("B08", "nir"),
    ("B11", "swir16"),
]
S1_STACK: list[tuple[str, str]] = [("VV", "vv"), ("VH", "vh")]
S2_COLLECTION = "sentinel-2-l2a"
S1_COLLECTION = "sentinel-1-rtc"


class BBox(BaseModel):
    """WGS84 box: west, south, east, north."""

    west: float = Field(ge=-180, le=180)
    south: float = Field(ge=-90, le=90)
    east: float = Field(ge=-180, le=180)
    north: float = Field(ge=-90, le=90)

    def as_list(self) -> list[float]:
        return [self.west, self.south, self.east, self.north]


class Scene(BaseModel):
    id: str
    source: Source
    collection: str
    datetime: str  # ISO 8601
    date: str  # YYYY-MM-DD
    cloud_cover: float | None = None  # whole-scene cloud percentage from the catalogue (S2 only)
    thumbnail_url: str | None = None
    footprint: list[float] | None = None  # [w, s, e, n]
    platform: str | None = None
    orbit_state: str | None = None  # S1 only
    # Not exposed to clients: hrefs are always re-resolved on the server.
    hrefs: dict[str, str] = Field(default_factory=dict, exclude=True)
    boa_offset_applied: bool | None = Field(default=None, exclude=True)
    processing_baseline: str | None = Field(default=None, exclude=True)

    def stack(self) -> list[tuple[str, str]]:
        return S2_STACK if self.source == "sentinel-2" else S1_STACK
