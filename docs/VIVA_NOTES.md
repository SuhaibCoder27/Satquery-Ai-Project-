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

**20. What would you do with more time?** Train and evaluate the fine-tuned models, extend the labelled Indian test set, add cloud masking and multi-date time series, and region-of-interest questions (draw a polygon, ask about it).

## Evaluation
**21. How did you evaluate the router?** 200 team-authored questions (simple, compound, tricky, unanswerable) with expected tool sets (`evaluation/router_queries.jsonl`); `eval_router.py` reports tool-set accuracy, exact-plan accuracy, argument accuracy, unanswerable detection and latency for the LLM router and the rule-based fallback -> `router_accuracy.json`. Caveat: the labels were written by us, and the rule-based router was refined once after inspecting its first run (the first run's tool-set accuracy was 0.85), so its score on this set is optimistic; the LLM router was not tuned on the set.

**22. How is the Indian test set built?** Put images in `data/india_samples/`, label counts/presence/area percentages with `label_india.py`, score with `score_india.py` and `eval_routed_vs_florence.py`. Area answers count as correct within ±10 percentage points; counts must match exactly. Results are written, never typed.

**23. What are the limitations?** Detection is unreliable at 10 m/px; the pretrained segmentation fallback is rough; the baseline change/flood methods are sensitive to season, clouds and radar artefacts; the 3B router is slower and less reliable than a large LLM; the LLM composer can only rephrase, so answers are terse; no cloud masking or atmospheric correction.

**24. Is it really free and offline?** Yes: Ollama, open weights, SQLite, localhost. Internet is only needed once for downloading models/datasets (and for training in Kaggle/Colab).
