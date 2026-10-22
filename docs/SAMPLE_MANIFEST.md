# Sample manifest

State of `data/samples/` on 2026-10-22. Slots are defined in `backend/app/api/samples.py`; the files are git-ignored.
`GET /api/samples` reports the same availability live.

| Slot | Needs (stem, any of png/jpg/tif) | Present | Notes |
|---|---|---|---|
| Harbour | `harbour` | **yes** (`harbour.jpg`, 1920x1080) | plain JPG, image-coordinate map; used for the live end-to-end run |
| Airport | `airport` | no | aerial photo with parked aircraft |
| Farmland | `farmland` | no | aerial/satellite RGB, fields and roads |
| Flood area (aerial) | `flood_area` | no | RGB photo of an inundated area; answered by the water segmenter, not SAR |
| City growth pair | `city_after` + `city_before` | no | same footprint, same size, two dates |
| SAR flood | `sar_flood` (+ optional `sar_preflood`) | no | Sentinel-1 GeoTIFF with a **VV** band |
| Sentinel-2 scene | `sentinel2_scene` | no | GeoTIFF with band descriptions B02, B03, B04, B08, B11 (or a 12-band stack) |

Opening a slot with missing files returns `404 sample_files_missing` listing exactly which files to add, so a demo never
fails silently. The demo needs **no** external service for the harbour slot. Everything else needs files you add.

## Acquiring legally usable samples

* **Sentinel-2 and Sentinel-1 (free, open licence, attribution to Copernicus/ESA):** use the app's Live data tab (needs internet, free STAC catalogues, no key). Fetched windows are saved as GeoTIFFs with band descriptions. Copy one from `data/uploads/<id>/` into `data/samples/` as `sentinel2_scene.tif`, `sar_flood.tif` (and an earlier SAR date as `sar_preflood.tif`). Pick a flood event date from a public flood record for the SAR pair.
* **Urban change pair:** two Sentinel-2 RGB(+NIR) windows of the same bounding box from different years via the Live tab (the Compare button does this directly); export both and name them `city_before` / `city_after`.
* **Harbour / airport / farmland / flood aerial photos:** use images you have the right to use, for example your own photographs or datasets whose licence allows demonstration use (DOTA, xView, LoveDA and RSVQA state their own terms; check them before redistributing). `data/samples/sources.example.json` is a template for the download helper (see below); keep your own provenance notes next to the files.
* `scripts\prepare_demo.ps1` (wraps `scripts/prepare_demo.py`) does four things, each optional: `--status` lists present/missing files; `--sources data\samples\sources.json` downloads the URLs you listed (copy `sources.example.json`; give `"ext"` when the URL has no file extension; `"license"` is only for your records); `--local harbour=C:\pics\port.jpg ...` copies your own files into the expected names; `--synthetic` writes offline **stand-ins** (not real imagery) for the Sentinel-2, SAR and city-pair slots so those tools can be shown without downloads. It does not warm any model: use `scripts\dev.ps1 -Demo` for that.
* Synthetic stand-ins must be described as synthetic in any demo or report, and never used for evaluation.

Do not use images with unclear licences in the submission. Record the source of every sample in `sources.json`.
