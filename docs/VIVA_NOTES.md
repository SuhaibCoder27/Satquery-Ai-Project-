# Viva notes - likely questions and answers (based on this codebase)

Numbers in the report must come from `evaluation/results/*.json`; where a question needs a figure, the answer says which file.

## Problem and idea
**1. What problem does SatQuery AI solve?** Remote-sensing analysis normally needs GIS expertise and separate tools. SatQuery AI lets a user ask in plain English ("how many ships?", "how much vegetation was lost since 2022?") and returns an answer *with visual evidence* (boxes, masks, heatmaps, change maps) on a map.

**2. What is the base paper and what did you change?** *Remote Sensing ChatGPT* (Guo et al., IGARSS 2024): ChatGPT plans calls to visual models. We replace paid ChatGPT with a **local open-source router (Ollama, qwen2.5)**, add **specialist tools** for precise counting/measurement, **multispectral Sentinel-2 and SAR Sentinel-1** support, a **number-grounding guard**, offline operation, and evaluate on a custom **Indian test set**.

**3. Why not just ask a vision-language model (Florence-2) directly?** VLMs are weak at exact counting and area measurement and cannot read spectral bands or SAR. Our key experiment (`eval_routed_vs_florence.py`, result `routed_vs_florence.json`) compares the routed system against Florence-2 alone on counting, presence and area questions.

## Architecture
**4. Explain the pipeline.** Question -> router (LLM JSON plan, validated; rule-based fallback) -> executor runs tools -> composer writes the answer from tool results -> number guard -> UI shows answer, map layers and a trace. See `docs/ARCHITECTURE.md`.

**5. What is the tool contract?** Each tool has `name`, a router-facing `description`, a JSON `input_schema`, and `run(image_ref, **args) -> ToolResult{summary, metrics, overlays, latency_ms, model_name, model_version, used_finetuned, limitations}` (`backend/app/tools/base.py`). New tools register themselves; the router prompt is generated from the registry.

**6. How do you stop the LLM from hallucinating numbers?** The composer only sees structured tool results and is told to copy numbers. `composer/numcheck.py` extracts every number from the streamed text and rejects any that is not in the tool results or the question (rounding down is allowed). Violations abort the stream and the deterministic template answer replaces it (event `answer_replace`). Tests in `tests/test_composer.py` cover this.

**7. What if the router LLM returns garbage or Ollama is down?** `router/llm_router.py` falls back to `router/fallback.py` (keywords + regex) on unavailable server, timeout, invalid JSON or an unusable plan; the trace shows the reason. The plan validator (`router/validate.py`) repairs tool names, coerces argument types and removes arguments the user never asked for (e.g. invented thresholds).

**8. Why SSE and not WebSockets?** One-directional token and progress streaming over plain HTTP is simpler, works through proxies, and fits `fetch` streaming; the client sends one POST per question.

## Models
**9. Why YOLO11-OBB for detection?** Satellite objects are rotated; oriented boxes give tight boxes and accurate sizes. Pretrained on DOTA, fast on CPU in the nano size. Large images are processed with overlapped 1024 px tiles; boxes are merged with oriented-box NMS and edge-cut boxes are dropped (`geo/tiling.py`).

**10. How does segmentation work without fine-tuned LoveDA weights?** Falls back to an ADE20K SegFormer whose labels are mapped to LoveDA classes by keywords. This is rough on aerial imagery and the tool says so; notebook 03 trains the real LoveDA model, which the app then loads from `models/segformer_loveda/`.

**11. How are areas in hectares computed?** From the GeoTIFF geotransform: pixel size in metres (degrees converted at the image centre latitude for geographic CRSs) -> pixel area -> `pixels × area / 10 000`. For non-georeferenced images only pixels/percentages are reported (`geo/loader.py`, `geo/transform.py`).

**12. How do NDVI/NDWI/NDBI work?** Normalised differences of NIR/Red, Green/NIR and SWIR/NIR bands, found through the band-role mapping (Sentinel-2: B04 red, B03 green, B08 NIR, B11 SWIR). Statistics are computed tile-by-tile at full resolution; the heatmap is rendered from a decimated read. If a band is missing the tool says what is needed (e.g. NDVI on RGB).

**13. Explain the SAR flood method.** Lee speckle filter in linear intensity, convert to dB, Otsu threshold on the VV histogram (clamped to a plausible range, with a note if it was clamped), 3×3 morphological opening. With a pre-flood SAR image, new flooding = water now ∧ not water before. Limitation: smooth surfaces and radar shadow can look like water. Optional U-Net trained on Sen1Floods11 replaces the baseline when its weights exist.

**14. How does change detection work?** Co-registration checks first (footprint overlap, aspect ratio, a phase-correlation shift estimate), then index differencing with a threshold (NDVI/NDWI/NDBI) or standardised RGB difference with Otsu; before/after class areas give net change in hectares. Optional Siamese U-Net (LEVIR-CD) when weights exist.

**15. What is fine-tuned vs pretrained in your system?** Every `ToolResult` has `used_finetuned`. Weights are detected by probes in `models/` (documented in `docs/TRAINING.md`); otherwise public weights are used and the UI shows a **pretrained** badge. Nothing crashes if weights are missing.

**16. Why LoRA for Florence-2?** The base model is ~230 M parameters; LoRA trains a few million adapter parameters, which fits free Kaggle/Colab GPUs and keeps the adapter small (merged into the base at load time). Prompt formats are fixed between the notebook and the app (captions via task tokens, VQA via plain question text).

## Engineering
**17. How do you run on a 16 GB RAM laptop without GPU?** Small models (yolo11n-obb, Florence-2-base, SegFormer-B0, qwen2.5:3b), lazy single load via `ModelManager`, tile-wise processing so memory is bounded by tile size, float32 on CPU (we measured fp16 on CPU to be roughly an order of magnitude slower with transformers 5). CUDA is used automatically when present.

**18. Why is the first answer slow?** Lazy loading of models and the Ollama model. `-Demo` / `SATQUERY_DEMO_MODE=true` warms everything at start-up.

**19. How is the project tested?** `pytest` backend suite (synthetic GeoTIFF fixtures, fake models for detection/segmentation/Florence, tiny random U-Nets to prove fine-tuned weights are detected, mocked Ollama, SSE integration tests, an end-to-end run of every demo slot and suggested question), `vitest` for the SSE parser/reducer/chart derivation, ruff + mypy, ESLint + tsc.

**20. What would you do with more time?** Train and evaluate the fine-tuned models, extend the labelled Indian test set, shadow-aware cloud compositing and full multi-date time series (we already fetch single dates, cloud-check them and compare two), and region-of-interest questions (draw a polygon, ask about it).

## Live data
**L1. Does the app still work offline?** Yes. Live data is an optional module (`backend/app/live`) behind its own endpoints and a tab; the offline pipeline never imports it. Offline, the live endpoints return a clear 503 `offline` message and nothing else is affected. It can be switched off with `SATQUERY_LIVE_ENABLED=false`. It does not break the "zero cost" rule: the catalogues are free and need no account.

**L2. Where does the imagery come from and how do you avoid downloading whole scenes?** Sentinel-2 L2A from Element84 Earth Search (STAC, no auth) and Sentinel-1 RTC from Microsoft Planetary Computer (STAC, URLs signed with the `planetary-computer` package). Both store cloud-optimised GeoTIFFs, so `rasterio` issues HTTP range requests for just the internal tiles that overlap the box (through a `WarpedVRT` that also reprojects to a 10 m UTM grid). A 2 x 2 km box is a few hundred pixels per side instead of a full 10 980 x 10 980 px Sentinel-2 tile.

**L3. How do you know a scene is cloud-free over *your* area?** The catalogue's `eo:cloud_cover` is for the whole tile and can be misleading for a small box. We read the 20 m scene classification layer (SCL) inside the box and count cloud shadow, medium/high-probability cloud and thin cirrus over valid pixels. "Latest image" walks the scenes newest-first and reports which newer ones it skipped and why. Sentinel-1 has no cloud filter because radar sees through clouds.

**L4. Why are two dates directly comparable?** Every window is warped onto the same grid (UTM zone of the box centre, 10 m pixels snapped to multiples of 10 m), so both dates are pixel-aligned even across different tiles or orbits. Then the existing `detect_change` (or `map_flood_sar` with a pre-flood image) runs unchanged, so the "every number comes from a tool" rule still holds.

**L5. How do watch areas work and what is the weak point?** A watch stores a box plus a rule (index, direction, percentage). A background task checks daily while the app runs: scene newer than the last one, first one that is clear in the box, `spectral_index` gives hectares, and the change versus the baseline scene is computed arithmetically; if the rule fires, an alert is stored and shown in the header and on the Watch page. Limits: it only runs while the laptop and the app are on, the baseline is a single scene (seasonal changes can trigger it, hence "reset baseline"), and index thresholds are generic rather than calibrated per site.

**L6. How is it tested without internet?** The STAC client is replaced by a fake that serves items whose asset URLs point to tiny local GeoTIFFs, so the real windowing, warping, cloud measurement, caching, comparison and watch logic run end to end. The same pipeline was also exercised manually once against the real catalogues (search, Sentinel-2 and Sentinel-1 fetches, a watch check); that is not part of the automated suite.

**L7. Security considerations?** Clients send scene ids, never URLs, and the server re-resolves the asset links from the catalogue, so the API cannot be used to make the server fetch arbitrary addresses. The box area is capped.

## Evaluation
**21. How did you evaluate the router?** 200 team-authored questions (simple, compound, tricky, unanswerable) with expected tool sets (`evaluation/router_queries.jsonl`); `eval_router.py` reports tool-set accuracy, exact-plan accuracy, argument accuracy, unanswerable detection and latency for the LLM router and the rule-based fallback -> `router_accuracy.json`. Caveat: the labels were written by us, and the rule-based router was refined once after inspecting its first run (the first run's tool-set accuracy was 0.85), so its score on this set is optimistic; the LLM router was not tuned on the set.

**22. How is the Indian test set built?** Put images in `data/india_samples/`, label counts/presence/area percentages with `label_india.py`, score with `score_india.py` and `eval_routed_vs_florence.py`. Area answers count as correct within ±10 percentage points; counts must match exactly. Results are written, never typed.

**23. What are the limitations?** Detection is unreliable at 10 m/px; the pretrained segmentation fallback is rough; the baseline change/flood methods are sensitive to season, clouds and radar artefacts; the 3B router is slower and less reliable than a large LLM; the LLM composer can only rephrase, so answers are terse; no cloud masking or atmospheric correction.

**24. Is it really free and offline?** Yes: Ollama, open weights, SQLite, localhost. Internet is only needed once for downloading models/datasets (and for training in Kaggle/Colab).
