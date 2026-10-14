"""Band naming and mapping for Sentinel-2 (optical, multispectral) and Sentinel-1 (SAR).

The mapping is plain data so it can be changed in one place. ``infer_band_names`` is used when a
raster carries no band descriptions.
"""

from __future__ import annotations

import re

# Semantic role -> Sentinel-2 band id
S2_ROLES: dict[str, str] = {
    "blue": "B02",
    "green": "B03",
    "red": "B04",
    "nir": "B08",
    "swir": "B11",
}
# Semantic role -> Sentinel-1 polarisation
S1_ROLES: dict[str, str] = {"vv": "VV", "vh": "VH"}

# Standard Sentinel-2 band orders for common stack sizes
S2_ORDERS: dict[int, list[str]] = {
    13: ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"],
    12: ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"],
    10: ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"],
    4: ["B02", "B03", "B04", "B08"],
}

# Aliases found in band descriptions / filenames -> canonical id
_ALIASES: dict[str, str] = {
    "blue": "B02",
    "green": "B03",
    "red": "B04",
    "nir": "B08",
    "swir": "B11",
    "swir1": "B11",
    "swir2": "B12",
    "vv": "VV",
    "vh": "VH",
    "hh": "HH",
    "hv": "HV",
}

_S2_RE = re.compile(r"^b(\d{1,2})(a?)$", re.IGNORECASE)


def canonical_band_name(raw: str | None) -> str | None:
    """Map a free-text band description to ``B04`` / ``VV`` style names, or None."""
    if not raw:
        return None
    s = raw.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    s = s.replace("sentinel2", "").replace("s2", "")
    if s in _ALIASES:
        return _ALIASES[s]
    m = _S2_RE.match(s)
    if m:
        return f"B{int(m.group(1))}A" if m.group(2) else f"B{int(m.group(1)):02d}"
    return None


def infer_band_names(
    band_count: int,
    descriptions: list[str | None] | None = None,
    dtype: str = "uint8",
    filename_hint: str = "",
) -> tuple[list[str], str, str]:
    """Return ``(band_names, kind, sensor)``.

    ``kind`` is one of rgb | multispectral | sar | grayscale. Band descriptions win over heuristics.
    """
    hint = filename_hint.lower()
    if descriptions and any(descriptions):
        names = [
            canonical_band_name(d) or (d.strip() if d else f"band{i + 1}") for i, d in enumerate(descriptions)
        ]
        if set(names) & {"VV", "VH", "HH", "HV"}:
            return names, "sar", "sentinel-1"
        if any(re.fullmatch(r"B\d{2}A?", n) for n in names):
            return names, "multispectral", "sentinel-2"
        if [n.lower() for n in names[:3]] in (["red", "green", "blue"], ["r", "g", "b"]):
            return names, "rgb", "unknown"

    sar_hint = any(k in hint for k in ("s1", "sentinel1", "sentinel-1", "sar", "_vv", "grd"))
    if band_count == 1:
        if sar_hint:
            return ["VV"], "sar", "sentinel-1"
        return ["gray"], "grayscale", "unknown"
    if band_count == 2:
        return ["VV", "VH"], "sar", "sentinel-1"
    if band_count == 3:
        return ["R", "G", "B"], "rgb", "unknown"
    if band_count == 4:
        if dtype == "uint8":
            return ["R", "G", "B", "A"], "rgb", "unknown"
        return list(S2_ORDERS[4]), "multispectral", "sentinel-2"
    if band_count in S2_ORDERS:
        return list(S2_ORDERS[band_count]), "multispectral", "sentinel-2"
    return [f"band{i + 1}" for i in range(band_count)], "multispectral", "unknown"


def band_index(band_names: list[str], role_or_name: str) -> int | None:
    """Index of a band by semantic role (``nir``) or canonical name (``B08``); None if absent."""
    key = role_or_name.lower()
    target = S2_ROLES.get(key) or S1_ROLES.get(key) or role_or_name.upper()
    upper = [n.upper() for n in band_names]
    if target in upper:
        return upper.index(target)
    # RGB images: allow red/green/blue roles
    rgb = {"red": "R", "green": "G", "blue": "B"}
    if key in rgb and rgb[key] in upper:
        return upper.index(rgb[key])
    return None


def has_bands(band_names: list[str], *roles: str) -> bool:
    return all(band_index(band_names, r) is not None for r in roles)
