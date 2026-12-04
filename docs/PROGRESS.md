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

## Phase 2 - Specialist tools (done)
Seven tools behind the registry contract (`ToolResult` with latency, model name/version, `used_finetuned`, limitations):
- `describe_scene`, `answer_visual_question` - Florence-2-base (native transformers port `florence-community/Florence-2-base`, remote-code fallback), optional LoRA from `models/florence2_lora/`. Plain-text prompt for VQA; phrase grounding via `<CAPTION_TO_PHRASE_GROUNDING>`. The pretrained model cannot answer questions reliably, so the tool returns a scene caption and flags this.
- `detect_objects` - YOLO11-OBB, sliced inference with overlap, tile merge and OBB-NMS, class synonyms, resolution warning for coarse imagery.
- `segment_land_cover` - SegFormer; fine-tuned LoveDA weights from `models/segformer_loveda/`, otherwise ADE20K SegFormer mapped to LoveDA classes (flagged as rough).
- `spectral_index` - NDVI/NDWI/NDBI, exact full-resolution tile statistics, heatmap + threshold mask, hectares from the geotransform; explains missing bands.
- `detect_change` - co-registration checks (footprint overlap, aspect ratio, phase-correlation shift), index differencing (or standardised RGB difference with Otsu), before/after class areas; optional Siamese U-Net.
- `map_flood_sar` - Lee speckle filter, dB, Otsu (clamped to a plausible range), morphological clean-up, optional pre-flood image to separate new flooding; optional U-Net.
- `ModelManager` loads each model once; `python -m app.scripts.download_models` fetches pretrained weights.
- Finding: with transformers 5 the HF models must be loaded with `dtype=torch.float32` on CPU (fp16 default was ~10x slower).
- Smoke test with real pretrained models on a public aerial harbour photo ran end to end (detect ~19 s, segment ~34 s incl. load, caption ~15 s on a 12-thread laptop CPU).
- Tests: 53 passing (synthetic rasters for spectral/change/flood, fake models for detect/segment/Florence, tiny random U-Nets prove fine-tuned weights are detected and used).

## Phase 3 - LLM router and composer (done)
- `router/`: Ollama client (JSON mode, streaming, availability cache, `keep_alive`), prompt built from registry descriptions + 8 few-shot examples + image metadata, plan validation/repair (fuzzy tool names, schema coercion, required-arg filling, duplicate/step-limit handling, removal of invented optional args such as thresholds and hallucinated classes), rule-based fallback router (keywords + regex, compound questions via clause splitting), executor with per-tool timeout and progress events.
- `composer/`: LLM composer streams from Ollama, an incremental number guard aborts the stream if any number is not in the tool results or the question (then the deterministic template answer replaces it); a deterministic "Sources" footer lists tools and pretrained/fine-tuned badges. Template composer is the fallback.
- `core/orchestrator.py`: one turn = route -> execute -> compose; persists Turn, plan, ToolRun results/latency and overlay links in SQLite; emits the stream events used by Phase 4.
- Verified against real `qwen2.5:3b` (Ollama): the router produced valid plans for 8 of 9 trial questions on CPU in roughly 12 s each; the first call after start-up can exceed 60 s (cold model load), hence `ollama_timeout_s=120` and the demo-mode warm-up. The 9th (cold start) fell back to rules as designed.
- Tests: 105 passing, including fallback routing cases, plan validation, mocked-Ollama routing, number-grounding guard and a persistence test.

## Phase 4 - API with live streaming (done)
- `POST /api/chat` (SSE): `turn_started`, `plan_created`, `tool_started`, `tool_finished` (with overlay refs/URLs, metrics, model, fine-tuned flag), `answer_token`, optional `answer_replace` (when the number guard swaps in the template answer), `answer_done` (answer, composer, `numbers_grounded`, latencies) or `error`. Requests are validated before streaming starts so errors are normal JSON.
- `GET /api/sessions`, `GET/DELETE /api/sessions/{id}` (turns, plan, tool runs, overlays), `GET /api/overlays/{id}` (GeoJSON or RGBA PNG), `GET /api/models/status` (+LLM availability, tool specs), `POST /api/models/warmup`, `GET /api/samples` and `POST /api/samples/{id}/open` (slots for harbour, airport, farmland, flood area, city growth pair, SAR flood, Sentinel-2), `POST /api/reports/{session_id}` (ReportLab PDF: question, answer, evidence image with overlays, tool table with timings and model versions, metrics).
- Images now return `suggested_questions` by image type. Error envelope `{error:{code,message,details}}` is used everywhere; OpenAPI documents all paths.
- Tests: 117 passing (SSE ordering, session continuation, error cases, before-image flow, SAR flood, samples, PDF with box evidence, OpenAPI).

## Phase 5 - Frontend (done)
- React + Vite + TS + Tailwind + react-leaflet + Zustand; teal/amber "geospatial workstation" theme with light/dark tokens, keyboard-visible focus, loading/empty/error states, laid out for 1280 px+.
- Analyse page: left chat (upload, before-image slot, sample gallery, suggested questions per image type, streaming answers, stop button), centre Leaflet map (CRS.Simple for plain images, EPSG:3857 for georeferenced; boxes/masks/heatmaps with toggles, opacity, legend; click a box for class/confidence; before/after swipe), right "How this answer was made" trace (router plan and fallback reason, per-tool live status, latency bars, model/version, pretrained/fine-tuned badge, limitations, raw metrics, composer + number-grounding badge).
- History (reopen, PDF report, delete), Model status (LLM + per-model table, warm-up, tool registry), Evaluation dashboard (reads `/api/evaluation/results`; charts derived only from numbers in the JSON files), About (architecture diagram, base paper, team placeholders).
- Verified: tsc, eslint, 9 vitest tests (SSE parsing, event reducer, chart derivation), production build. A live API run (real Ollama router + YOLO) streamed a correct, grounded answer.
- Not verified: visual inspection in a browser (the Chrome extension was not connected in this session), so layout polish has only been checked by type-check/build, not by eye.

## Phase 6 - Training notebooks (done)
- `scripts/make_notebooks.py` generates five notebooks (YOLO11-OBB/DOTAv1, Florence-2 LoRA/RSICD+RSVQA-LR, SegFormer/LoveDA, Siamese U-Net/LEVIR-CD, U-Net/Sen1Floods11) with install, dataset download, per-epoch checkpoints with automatic resume, evaluation cell writing `training_*.json`, and an export zip laid out like the repo. The U-Net and Otsu/Lee code in notebooks 04/05 is embedded from the app source so exported weights load unchanged.
- `docs/TRAINING.md`: where to put weights and how the app detects them.
- Verified locally: JSON validity, syntax of every code cell, export paths match the app probes, LoRA target regex matches 96 modules of the real native Florence-2 (3.2 M trainable parameters).
- NOT verified: end-to-end execution (needs GPU and dataset downloads). Dataset field names (RSICD/RSVQA/TorchGeo/Sen1Floods11 splits) follow the published formats; each notebook prints what it loaded so mismatches are easy to spot.

## Phase 7 - Evaluation, documentation and demo preparation (done)
- `evaluation/scripts/`: router-query set builder, router accuracy, latency benchmark, routed-vs-Florence comparison, QA eval, India sample labelling/scoring. Every script writes `evaluation/results/*.json`; the dashboard and docs read numbers only from those files.
- Results currently produced by running scripts: `router_accuracy.json`, `latency_benchmark_lite.json` (plus charts). Training-dependent and India-set results are NOT yet available (need the Kaggle/Colab notebooks and labelled images).
- Docs: `API.md`, `ARCHITECTURE.md`, `USER_GUIDE.md`, `VIVA_NOTES.md`; README refreshed.
- `scripts/prepare_demo.{ps1,py}` for demo set-up/warm-up; frontend `ErrorBoundary`; hardening fixes in orchestrator, executor, fallback router, loader and segment tool, with new tests (`test_demo_paths.py`, `test_evaluation.py`).
- Gates: pytest 150 passed, mypy clean, ruff clean (notebooks excluded), tsc/eslint clean, vitest 9 passed.
- Still open: visual check of the UI in a browser; running the training notebooks; India test-set evaluation.

## Phase 8 - Live satellite data, optional online mode (done)
- `backend/app/live/`: STAC search (Element84 Earth Search Sentinel-2 L2A, Planetary Computer Sentinel-1 RTC via `pystac-client`; asset names `blue/green/red/nir/swir16/scl` and `vv/vh` verified against fetched items), bbox-only window reads from cloud-optimised GeoTIFFs (rasterio `WarpedVRT` onto a 10 m UTM grid, bands read in parallel), stacked B02/B03/B04/B08/B11 or VV/VH GeoTIFF saved in the image store with scene id, date, cloud and catalogue in metadata, in-box cloud % from the SCL layer, on-disk window cache, latest-clear-scene search, two-date compare (`detect_change`; Sentinel-1 uses `map_flood_sar`), watch areas (rule + baseline + alerts) and a daily asyncio scheduler.
- API: `/api/live/{status,search,fetch,compare,watch,alerts}`; clear errors for offline (503), no cloud-free scene, area too large, partial coverage. Clients send scene ids, never URLs.
- Frontend: "Live data" tab (draw-box tool, dates, cloud slider, scene list with thumbnails, Latest image, Compare, Watch this area) and "Watch areas" page; alert badge in the header.
- Tests: 24 new backend tests with a mocked STAC catalogue serving local GeoTIFFs (no network), 4 new vitest tests.
- Manual check against the real catalogues (not part of the automated suite): search, Sentinel-2 and Sentinel-1 fetches, repeat from cache, a watch baseline check on a 2 km box near Bengaluru all worked. First Sentinel-2 download of a 2 km box took roughly 20 s after parallelising band reads (about 67 s before); Sentinel-1 about 10 s.
- Not verified: the Live and Watch pages have only been type-checked, linted and built, not looked at in a browser (the Chrome extension is not connected); the daily scheduler has not been observed over a real 24 h period.

## Phase 9 - Repository audit and hardening (done)
- Full audit in `docs/PROJECT_AUDIT.md`; every command and result in `docs/VALIDATION_REPORT.md`; sample status in `docs/SAMPLE_MANIFEST.md`.
- Baseline found green except `ruff format --check` (10 files failed although earlier notes said ruff was clean); formatted.
- Fixed: raw exception text in the SSE `error` event and stored turns; file paths in image-read errors; no decoded-pixel cap (decompression bomb); rotated / south-up / skewed GeoTIFFs mis-sized and drifting overlays (now image-coordinate map mode, correct pixel size); undisclosed guessed band names (now a limitation on spectral/change/flood results); rule router ignoring a stated detection confidence; malformed "image not found" message; About-page team placeholders.
- New tests: `test_audit_fixes.py` (12), `test_router_regression.py` (23). Gates: pytest 209 passed, ruff check/format, mypy, tsc, eslint, vitest 13, build all green.
- Real-stack API run (Ollama router + composer, YOLO11-OBB, harbour sample, PDF report) succeeded; accuracy of the answer was not checked against ground truth.
- Still NOT done: real-browser validation (extension not connected), trained weights, six of seven sample slots, India set, memory benchmark re-run, 24 h scheduler observation.

## Phase 9 (audit, hardening, second pass) - done except browser validation and dependency audit
- Browser validation: still blocked (Chrome extension not connected; `list_connected_browsers` empty). `docs/BROWSER_TEST_CHECKLIST.md` is the manual procedure; the UI is NOT validated.
- Execution: `core/cancel.py` bounded runner + cooperative cancellation (checked in `read_bands`), `tool_slots` / `tool_queue_wait_s` settings, cancel-all at shutdown, "busy" / "timed out and was asked to stop" tool errors. `test_cancel.py` (9 tests) covers timeout, repeated timeouts, uninterruptible jobs, concurrency cap, shutdown and recovery.
- Database: `db/migrate.py` (versioned additive upgrades, backup, adoption of existing databases, refusal of risky changes), `test_migrate.py` (7). Upgrade checked on a copy of the real database; the real file was adopted at version 1 at app start-up.
- Evaluation: `evaluation/scripts/eval_pipeline.py` -> `evaluation/results/pipeline_reliability.json` (synthetic Sentinel rasters + harbour sample + team-authored router queries; rule router and template composer). First run scored 18/20 end to end because my fixture used the same file as before and after; fixed the fixture, re-ran: 20/20. These measure code-path reliability, not accuracy.
- Integrity: optional Hugging Face revision pins, `app.scripts.verify_models` (observed SHA-256 manifest). `pip-audit` not installed; not run.
- Other fixes: Ollama default URL `127.0.0.1` (about 2 s per call faster on Windows), `prepare_demo` extension handling, docs corrected (`API`, `ARCHITECTURE`, `TRAINING`, `USER_GUIDE`, `SAMPLE_MANIFEST`; earlier note that `prepare_demo` warms models was wrong: `dev.ps1 -Demo` does).
- Gates: pytest 237 passed, ruff check (backend, scripts, evaluation), ruff format 91 files, mypy 71 files, tsc 0 errors, eslint clean, vitest 15 passed, build OK.

## Phase 10 - Stabilisation and Change Intelligence Studio
- Baseline: the uncommitted Phase 9 work (semantic number guard, Pillow format allow-list, YOLO predict lock, their tests) was left as written. Two defects in it were fixed: a variable-name clash in `orchestrator.py` that failed mypy, and one unformatted test file.
- New `geo/compat.py` + `GET /api/change/compatibility`: read-only pre-flight (same image, SAR/optical mix, georeferenced vs plain, footprint overlap, CRS/size differences, index bands, cloud-mask caveat). Alignment itself is unchanged (`read_aligned` warps the before image onto the after grid).
- New `POST /api/change/compare` (SSE, same events as chat) using a fixed plan via `run_turn(..., fixed_plan=...)`: no router, same persistence, composer, number guard, History and PDF. Optional second step maps the after-image spectral index.
- `detect_change` metrics extended (additive): total/valid/excluded pixels, valid coverage %, CRS, pixel size, bounds, area basis, input names and dates (null unless a live-catalogue image), plus limitations ("observed change, not a confirmed event"; "approximate" for geographic CRS).
- Frontend: Change studio page (`/change`), `lib/change.ts` (pure logic, tested), store `runStream`/`compare` (the chat stream code was extracted, behaviour unchanged).
- Scoring: `evaluation/scripts/eval_change.py` -> `evaluation/results/change_synthetic.json` (precision/recall/F1/IoU on SYNTHETIC rasters with exactly known changes; `real_world_accuracy` is null on purpose).
- Tests: `test_change_studio.py` (22), `test_eval_change.py` (6), `lib/change.test.ts` (7).
- Known limits: no cloud/shadow mask is applied (only nodata is excluded) and the Studio says so; geographic-CRS areas use the existing centre-latitude approximation; SAR pairs are redirected to flood mapping; no real-pair accuracy has been measured; the UI has NOT been inspected in a browser (extension not connected) and the new page was only type-checked, linted, unit-tested and built.

### Phase 10 browser validation and pre-commit audit
- Validated in a real headless Chrome driven over the DevTools protocol (extension not connected; no dependency added): rendering, console, upload, compatibility panel, settings, streamed progress, metrics, overlays, layer toggles, swipe, cancellation, PDF, History, reopening a session, chat. Not covered: a visual check at phone width, other browsers, keyboard-only use beyond native controls.
- Defects found by that run and fixed, each with a regression test:
  1. **Per-tile sums double-counted edge strips.** `make_tiles(..., 0.0)` still aligns the last tile to the far edge, so `spectral_index` and `detect_change` counted overlapping pixels twice on any image above 1024 px that is not a multiple of 1024 (a 1500x1300 image reported 4,194,304 valid pixels instead of 1,950,000; valid coverage showed 124%). New `partition_tiles`; used by the summing loops only. Existing numbers for larger images were affected before this fix.
  2. **Cancelling did not stop the server.** A dropped stream let the job run to completion (about 22 s of CPU on a 20-megapixel pair) while holding a tool slot, and left the turn `running` forever. Now: `BoundedRunner.run(cancel=...)`, `api/streaming.py` (cancels the job when the response task is cancelled), turn status `cancelled`, and start-up closes turns an earlier server left running (`abandon_stale_turns`). Measured after the fix: CPU +0.0 s immediately after the drop.
  3. The Studio's form controls used a CSS class that does not exist (`input`, the real one is `field`).
  4. An index chosen for one pair (e.g. NDBI) stayed selected invisibly after switching to a pair without SWIR.
  5. The NDVI heatmap hid the change map on screen and in the PDF evidence image (heatmaps now start hidden when a change layer exists; the PDF draws heatmap, mask, change, boxes in that order).
  6. A doubled "was not found" message on the change endpoints.
- `pip-audit` (run from a throw-away venv against `pip freeze`, nothing in the project environment changed): 3 of 126 packages have advisories (pillow 12.3.0: 37, fix 13.0.0; filelock 3.32.3: 3, fix 4.2.1; certifi 2026.7.22: 1, fix 2026.10.19); torch/torchvision (local CPU builds) cannot be audited. No dependency was upgraded.

- Gates at commit time (Phases 10 and 11 together, 2026-12-04): pytest 378 passed, ruff check clean, ruff format 102 files already formatted, mypy 75 files no issues, tsc 0 errors, eslint clean, vitest 26 passed (6 files), production build OK.

## Phase 11 - India Geo-Intelligence (specification and tooling; no real data yet)
- Reviewed the repository first: 40 changed or new paths preserved, `before.tif` / `after.tif` and their History session left untouched, and both earlier regressions confirmed covered (`test_tiling_counts.py` 3 tests, `test_disconnect.py` 9 tests).
- `docs/INDIA_DATASET.md`: categories, manifest schema, validation and leakage rules, labelling protocol, split and pre-registration workflow, minimum design (3 held-out pairs per category, 10 in total, 16 pairs at least), provenance and licence status (what was verified and what was not), what is needed from the team.
- `evaluation/scripts/india_change.py` extends the `eval_change.py` workflow (reuses `mask_scores` and `predicted_mask`): `status`, `validate`, `scaffold`, `rasterize`, `tune` (dev only), `freeze`, `evaluate`. Writes `evaluation/results/india_change_*.json`.
- Real Indian results: **none**. `data/india_change/` is empty; `status` reports 0 pairs and `evaluate` exits 2 without writing results. Nothing was downloaded or invented.
- Tests: `backend/tests/test_india_change.py` (44) on synthetic fixtures that the validator rejects as real data unless a test-only switch is passed.
- Licence facts checked on the web: Copernicus Sentinel data licence (verified); OSCD change maps CC BY-NC-SA (verified), its city list not verified; Sen1Floods11 licence and Indian coverage not verified.
- Gates: see the Phase 10 gates line (both phases were checked together before committing).
