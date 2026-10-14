# Progress log

## Phase 0 - Scaffold (done)
- FastAPI app (`backend/app`): settings with `lite`/`gpu`/`auto` profile, structured logging, error envelope,
  SQLModel tables (images, sessions, turns, tool runs, overlays), `ModelManager` (lazy load, status, latency),
  tool contract + registry, `/health`.
- Frontend: Vite + React + TS + Tailwind with theme tokens and empty three-panel layout; builds, lints, type-checks.
- PowerShell scripts (setup/dev/test/lint/download_models) and Makefile; README with Windows + Linux + Ollama setup.
- Tests: 5 passing; ruff, mypy, eslint, tsc clean.

## Phase 1 - Geo and image pipeline (done)
- `geo/bands.py`: Sentinel-2 / Sentinel-1 band role mapping and name inference (descriptions first, then heuristics by band count/dtype/filename).
- `geo/loader.py`: PNG/JPG (Pillow) and GeoTIFF (rasterio) inspection - bands, CRS, affine transform, pixel size in metres (geographic CRS handled), WGS84 bounds; windowed/resampled reads (NaN for nodata); `read_rgb` with a global 2-98 percentile stretch (SAR via dB) so tiles of one image look consistent.
- `geo/tiling.py`: overlapped tiles aligned to the far edge, oriented-box IoU/NMS (Sutherland-Hodgman), merge of tile detections (drops boxes cut by interior tile borders, de-duplicates overlap), `TileAccumulator` for dense maps.
- `geo/transform.py`: pixel -> WGS84 and GeoJSON building; non-georeferenced images use image CRS `[x, H - y]`. `pixels_to_hectares`.
- `geo/render.py`, `geo/overlays.py`, `geo/store.py`: RGBA rasterisation, overlay store (files + SQLite), image store with cached previews.
- `/api/images`: upload (size limit, clear errors), list, metadata (incl. Leaflet map mode/bounds), preview, delete.
- Tests: 30 passing using synthetic GeoTIFF/PNG fixtures (`tests/helpers.py`).
