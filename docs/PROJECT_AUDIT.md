# Project audit (Phase 9, second pass 2026-10-22)

Section 5 and the plan in section 8 were updated after the second pass; items marked **(second pass)** are new. The UI is still unvalidated in a browser (see [BROWSER_TEST_CHECKLIST.md](BROWSER_TEST_CHECKLIST.md)).

Audit date: 2026-10-22. Method: read the code paths, ran the quality gates ([VALIDATION_REPORT.md](VALIDATION_REPORT.md)),
probed the running API, and wrote regression tests for every defect fixed. "Verified" below means a test or a recorded
run exercised the behaviour, not merely that the code exists.

## 1. Implemented and verified

| Area | Evidence |
|---|---|
| Backend test suite, ruff, mypy, tsc, eslint, vitest, production build | all executed and green on 2026-10-22 (see validation report) |
| Image upload (PNG/JPG/GeoTIFF), size limit, bad-file rejection, filename flattening | API probes against the running server + `test_api.py`, `test_audit_fixes.py` |
| GeoTIFF inspection (CRS, affine, pixel size, WGS84 bounds), tiling, oriented-box NMS, GeoJSON | `test_geo.py` synthetic rasters |
| `spectral_index`, `detect_change`, `map_flood_sar` numerics on synthetic rasters with known layouts | `test_tools_raster.py` (areas match the constructed layout) |
| Router: rule fallback, plan validation/repair, executor, composer number guard | `test_router.py`, `test_composer.py`, `test_router_regression.py` (new) |
| SSE chat end to end with the **real stack** (Ollama `qwen2.5:3b` router and composer, YOLO11-OBB, harbour sample) | live run 2026-10-22: plan in 54 s (cold), detection 10.2 s, grounded answer, session saved, PDF report 200/`application/pdf` |
| Live STAC workflow logic (search, fetch, cache, compare, watch, offline errors, daily-interval logic) | `test_live.py` with a mocked catalogue serving local GeoTIFFs |
| Offline analysis unaffected when the catalogues are unreachable | `test_offline_does_not_affect_the_rest_of_the_app` |

## 2. Implemented but NOT verified

* **Any visual/browser behaviour.** The Chrome extension was not connected in either session (`list_connected_browsers` returned no browsers), so the Analyse, History,
  Model status, Evaluation, About, Live and Watch pages have only been type-checked, linted, unit-tested (13 vitest tests of
  SSE parsing/reducers/chart maths) and built. The dev servers were started and the Vite proxy returned the API, nothing
  more. Layout, map overlays alignment on screen, legends, swipe, responsive width and browser-console errors are unchecked.
* **Detection/segmentation/caption quality.** Only latency and plumbing have been exercised with real pretrained
  models. "172 ships" for the harbour sample was not compared with a ground-truth count, so nothing is known about its accuracy.
* **Real Sentinel downloads** were done manually in Phase 8 (not repeated here, not automated).
* **24 h scheduler run.** Only the interval logic (`due_watches`) is tested deterministically.
* **Training notebooks** are only syntax/structure/export-path tested (`test_notebooks.py`); never executed.
* **Fine-tuned model loading with real trained weights.** Tiny random U-Nets prove the loader path; no real checkpoint exists.
* **Dependency vulnerability scan**: `pip-audit` is not installed and the project is offline-first; not run.

## 3. Partially implemented

* **Florence-2 VQA** returns a scene caption flagged as unreliable (pretrained base model has no VQA head). Flagged correctly in the result, but the question is effectively unanswered until notebook 02 is trained.
* **Land cover** uses ADE20K SegFormer with a keyword mapping to LoveDA classes (rough, flagged in `limitations`). Not scientifically validated.
* **Change/flood fine-tuned paths** (Siamese U-Net, SAR U-Net) exist but have no weights.
* **Samples**: 1 of 7 slots can be opened (see [SAMPLE_MANIFEST.md](SAMPLE_MANIFEST.md)).
* **India evaluation**: scripts exist; there are zero images and zero labels, hence no results.
* **Evaluation suite** (second pass): `evaluation/scripts/eval_pipeline.py` now measures tool execution success, schema validity, invalid-input and invalid-plan handling, timeouts and end-to-end success, on **synthetic Sentinel rasters** and the harbour sample, so it proves the code paths run, not that answers are right. Memory usage is still unmeasured (benchmark not re-run).

## 4. Missing

* Real-browser validation (needs the Chrome extension or Playwright; manual checklist provided).
* Ground-truth quality metrics for any model (blocked on trained weights and labelled data).
* Retry/backoff on STAC network calls (a failed search surfaces a clear error; watches are retried at the next 30-minute poll).
* Authentication / per-user session isolation. The app is single-user and localhost-only by design; anyone who can reach port 8000 can read all sessions and images. Do not expose it beyond localhost.

## 5. Bugs, security issues, technical debt

Fixed in Phase 9 (each has a regression test in `backend/tests/test_audit_fixes.py` or `test_router_regression.py`):

| # | Finding | Fix |
|---|---|---|
| 1 | SSE `error` event returned the raw exception text (`detail: str(exc)`), and the same text was persisted on the turn and returned by `/api/sessions`. | Only the exception class name is sent/stored; full trace stays in the backend log (`core/orchestrator.py`). |
| 2 | Unexpected tool crashes put `{type}: {exc}` into the user-visible tool error. | Class name only plus "See the backend log" (`router/executor.py`). |
| 3 | Unreadable images returned rasterio/Pillow messages, which contain server file paths. | Generic message; detail logged (`geo/loader.py`). |
| 4 | `Image.MAX_IMAGE_PIXELS = None` with only a byte limit on upload allowed a small PNG to decode to gigapixels (decompression bomb). | New `max_image_pixels` setting (default 250 MP, about 2x a Sentinel-2 tile), enforced in `inspect_image`. |
| 5 | **Rotated GeoTIFFs**: pixel size used `abs(a), abs(e)` (wrong for rotated grids), and the north-up preview/mask PNGs were stretched onto the lon/lat bounding box while GeoJSON used true coordinates, so overlays and boxes drifted apart. | Pixel size uses `hypot`. Rotated, south-up, or visibly skewed rasters (corner error > 0.5 % of the extent, typical of a full Sentinel-2 tile far from the UTM central meridian) now use image coordinates (`map.mode = "pixel"`); hectares are still computed correctly. `ImageInfo.map_mode`, `extra.map_alignment_error_pct`. |
| 6 | Band names guessed from band count (no band descriptions) were never disclosed, yet NDVI/NDWI/NDBI, change and flood depend on them. | `extra.bands_inferred` is recorded; `spectral_index`, `detect_change`, `map_flood_sar` add a limitation saying the order was assumed. |
| 7 | Rule router silently ignored an explicit confidence threshold ("aircraft with confidence above 0.9"). | `_confidence_in` extracts it (also "60% confidence") and never invents one. |
| 8 | `POST /api/chat` with an unknown image produced the message "Image 'Image 'x' was not found...' was not found". | Clean 404 message. |
| 9 | `ruff format --check` failed on 10 files although Phase 7 notes said ruff was clean (the lint script runs `ruff format --check`). | Formatted (13 files incl. tests); no behaviour change. |
| 10 | About page showed unfilled team placeholders. | Replaced by neutral project text (team details are not in the repo). |

Fixed in the second pass (tests in `test_cancel.py`, `test_migrate.py`, `test_verify_models.py`, `test_eval_pipeline.py`, `test_audit_fixes.py`):

| # | Finding | Fix |
|---|---|---|
| 11 | **(second pass)** A timed-out tool kept running and held one of two pool workers, so repeated timeouts could block every later request. | `app/core/cancel.py`: bounded runner whose slots are released only when work really stops, cooperative cancellation at every raster read (so every tile of every tool), clear "busy" error instead of unbounded queueing, cancel-all at shutdown. Residual: one uninterruptible model call (Florence-2 about 20 s) keeps its slot until it returns. |
| 12 | **(second pass)** `create_all` never upgrades an existing database. | `app/db/migrate.py`: versioned, additive upgrades with backup; existing databases adopted in place; risky changes refused. Verified on a copy of the real database (16 images, 3 sessions, 80 overlays unchanged) and on the real file at app start-up. |
| 13 | **(second pass)** `http://localhost:11434` cost about 2.5 s per Ollama request on this Windows machine (IPv6 tried first), including every status check and every router/composer call. | Default `ollama_url` is `http://127.0.0.1:11434`; `/api/models/status` went from about 2.6 s to about 0.55 s. |
| 14 | **(second pass)** `prepare_demo` saved an extensionless download URL as `.jpg` (would corrupt a GeoTIFF) and our docs claimed it warmed models (it does not). | Extension from explicit `ext`, URL, or Content-Type, else a clear error; docs corrected. |
| 15 | **(second pass)** No way to detect changed model files or to pin Hugging Face revisions. | Optional `SATQUERY_FLORENCE_REVISION` / `SATQUERY_SEGFORMER_REVISION`; `python -m app.scripts.verify_models` (trust-on-first-use manifest of SHA-256 and cached revisions). No hashes were invented. |

Open (not fixed, documented):

* **(second pass)** The LLM composer can word a true number wrongly: in one real run it described the *average* confidence 0.762 as "a confidence score of 0.762 or higher". The number guard checks that numbers come from tools, not what they mean. The template composer does not do this.
* **(second pass)** `uvicorn --reload` (as started by `dev.ps1`) shut the backend down on a source change and did not bring it back when `dev.ps1` was launched as a hidden background process from the tool shell. Not reproduced when running the server directly, and not tested in a normal terminal, so the cause is unknown.
* **(second pass)** `migrate.py` does not detect changed column types, renames or drops (documented); `schema_info` version is 1.
* Upload reads the whole file into memory (up to `max_upload_mb`, joined = about 2x). Fine for 200 MB on 16 GB; stream to disk if the limit is raised.
* `GET /api/images/{id}/preview` cache files and uploads are never garbage-collected except on image delete.
* Overlay PNGs for non-WGS84 north-up rasters are placed on the lon/lat bounding box; the residual skew is below 0.5 % of the extent by construction but is not zero.
* Rule router limitations: negation ("cars that are *not* parked"), classification questions ("port or airport?") route to a detector; a compound that mixes two change indices is merged into one `detect_change`; "Is there any flooding?" on an RGB image routes to `map_flood_sar`, which then returns a clear "needs SAR" error instead of using the water segmenter. Changing this alters tool selection and would invalidate the recorded 200-query result, so it was left unchanged.
* CORS is restricted to the two Vite dev origins (verified an unknown origin gets no `Access-Control-Allow-Origin`).

## 6. Model and dataset limitations

* `models/` holds only `yolo11n-obb.pt` (nano, pretrained on DOTAv1). No fine-tuned weights exist for any model, so every result carries the "pretrained" badge. Nothing in this repo claims fine-tuning has happened.
* Florence-2-base cannot answer arbitrary questions; the tool says so.
* ADE20K to LoveDA mapping is a keyword heuristic on ground-level-photo labels.
* Band-name inference by band count (S2 stacks of 4/10/12/13 bands) is an assumption, now disclosed.
* L2A processing-baseline reflectance offsets are not corrected (disclosed in the spectral tool limitations).
* SAR flood uses Lee filter + Otsu threshold clamped to a plausible dB range. It needs a Sentinel-1 image with a **VV** band (linear or dB; VH-only input is rejected with a clear error) and maps open water, which is only "new flooding" when a pre-flood scene is supplied. The threshold is clamped to -26 to -10 dB and the result says when the clamp was applied.
* The 200-query router set was **authored by the project team** (`evaluation/scripts/build_router_queries.py`), not independently labelled, so the 92.5 % / 82 % figures describe agreement with the team's own labels, not independent validation.
* No India-specific data exists in the repo.

## 7. Performance bottlenecks (CPU, `lite`, from `evaluation/results/latency_benchmark_lite.json` and the live run)

* Florence-2 tools: about 18 to 23 s warm, 42 s cold.
* LLM router: about 10.5 s mean over the 200-query run; the first call after start-up was 54 s in the live run (model load). Demo mode warm-up hides this.
* YOLO11n-OBB sliced detection: about 4 s warm, about 10 s on the 1920x1080 sample.
* The Ollama default URL fix removed about 2 s from each LLM call and status check on this machine (the 54 s / 49 s router times in the live runs are dominated by the cold model load and prompt processing, not by this).
* Peak memory per tool has **not** been measured; `benchmark_latency.py` now records whole-process RSS after each tool (`process_rss_mb_after`), but the benchmark has not been re-run since that change, so no memory numbers exist yet.

## 8. Prioritised remediation plan

1. Browser walkthrough of all seven pages (needs the extension) and fix whatever it finds. **High**
2. Add the missing sample images and re-run `prepare_demo`, so six more slots open. **High**
3. Train notebooks 01 to 05 on Kaggle/Colab; drop weights in `models/`; re-run `eval_routed_vs_florence.py`. **High**
4. Build the India set (20 to 40 images) and run `label_india.py` / `score_india.py`. **Medium**
5. Re-run `benchmark_latency.py` to populate memory figures. **Medium**
6. ~~Add an end-to-end success-rate script~~ done (`eval_pipeline.py`); extend it with real labelled scenes once they exist. **Medium**
7. ~~Make tool execution cancellable~~ done cooperatively (second pass); a subprocess would only be needed to interrupt a single model call.
8. Optional: retry/backoff for STAC. **Low**
9. Run `pip-audit` (command in VALIDATION_REPORT) when you approve installing it. **Medium**
10. Run `verify_models --write` after the models are downloaded, and optionally pin the two Hugging Face revisions. **Low**

## 9. Files to modify for the open items

* Browser fixes: `frontend/src/components/*`, `frontend/src/pages/*`.
* Samples: drop files into `data/samples/` (git-ignored), `scripts/prepare_demo.py` for download recipes.
* Success-rate / schema script: done, `evaluation/scripts/eval_pipeline.py` writes `evaluation/results/pipeline_reliability.json`.
* Cancellable tools: done, `backend/app/core/cancel.py`, `backend/app/router/executor.py`, `backend/app/geo/loader.py`.
* STAC retries: `backend/app/live/stac.py`.

## 10. Acceptance criteria for "project complete"

1. All gates green: pytest, ruff check, ruff format --check, mypy, tsc, eslint, vitest, build.
2. Every page opened in a real browser with no console errors; overlays visibly aligned on at least one plain image and one georeferenced GeoTIFF.
3. All seven sample slots open and each suggested question returns an answer or a clear, honest error.
4. At least the YOLO and SegFormer notebooks trained, weights in `models/`, badges switch to "fine-tuned" and `evaluation/results/` contains the corresponding JSON written by the scripts.
5. India set labelled by the team and scored by script; no number in any document that is not in a results file.
6. Documentation matches the implementation (this file, validation report, PROGRESS, TRAINING).
