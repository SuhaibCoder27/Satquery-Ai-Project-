# SatQuery AI - project rules for Claude

**SatQuery AI** is a college engineering major project: *An Interactive Vision-Language Assistant for
Multimodal Remote Sensing Image Analysis through Text Queries.* A user uploads a satellite image
(PNG/JPG/GeoTIFF) or opens a saved Sentinel scene, asks a question in plain English, and gets an answer
with visual evidence (oriented boxes, masks, index heatmaps, change maps) on an interactive map.
A local LLM **router** plans which specialist **tools** to call, an executor runs them, and a
**composer** writes one grounded answer.

Base paper: "Remote Sensing ChatGPT: Solving Remote Sensing Tasks with ChatGPT and Visual Models"
(Guo et al., IGARSS 2024). Our improvements: open-source local router (no paid ChatGPT), fully offline,
specialist models for precise counting/measurement, Sentinel-2 multispectral + Sentinel-1 SAR support,
evaluation on a custom Indian test set.

## Hard constraints (never break)
- **Zero cost.** No paid APIs, no cloud hosting. Localhost only; fully offline after setup. The one exception is the
  optional **Live data** module (`backend/app/live`): free, keyless STAC catalogues, never required, never imported by the
  offline pipeline, and it must fail with a clear message when offline.
- Must run on a **16 GB RAM laptop, no GPU** (`lite` profile). Use CUDA automatically if present (`gpu`).
- Load models **once** (lazy on first use, via `ModelManager`), never per request. Warm up in demo mode.
- If fine-tuned weights are missing in `models/`, fall back to pretrained and show a **"pretrained" badge**.
  Never crash on missing weights.
- **Every number in an answer must come from a tool output, never from the LLM.** The composer copies
  numbers verbatim and cites the tool; a guard test enforces this.
- **Never invent metrics, results or sample numbers** in code, docs or UI. Evaluation numbers come only
  from running `evaluation/scripts/*` which write `evaluation/results/*.json`.
- **Training does not run locally.** It happens in Kaggle/Colab notebooks (`notebooks/`) the user uploads.

## Stack
Backend: Python 3.11, FastAPI, Uvicorn, Pydantic v2, pydantic-settings, SQLModel + SQLite, SSE.
Router/composer LLM: Ollama `qwen2.5:3b` (configurable), JSON-structured plans; rule-based fallback.
Vision-language: Florence-2-base (+optional LoRA). Detection: Ultralytics YOLO11-OBB (sliced inference).
Segmentation: SegFormer (LoveDA classes when fine-tuned). Spectral: rasterio+numpy (NDVI/NDWI/NDBI).
Change: index differencing (+optional Siamese U-Net). SAR flood: speckle filter + Otsu (+optional U-Net).
Frontend: React + Vite + TypeScript + Tailwind + react-leaflet + Zustand. Reports: ReportLab.
Quality: pytest, ruff, mypy (backend); ESLint, tsc (frontend).

## Layout
```
backend/app/{main.py, config.py, api/, core/, router/, tools/, composer/, geo/, db/, reports/}
backend/tests/          frontend/          models/ (git-ignored weights)
data/samples/  data/india_samples/         notebooks/ (Kaggle/Colab training)
evaluation/{router_queries.jsonl, scripts/, results/}        docs/        scripts/ (PowerShell)
```

## Tool contract
Every tool is a class in the registry (`app/tools/base.py`) with `name`, `description` (used verbatim in
the router prompt), JSON `input_schema`, and `run(image_ref, **args) -> ToolResult`.
`ToolResult = {summary, metrics: dict, overlays: [OverlayRef], latency_ms, model_name, model_version,
used_finetuned: bool}` (plus `limitations`). Subclasses implement `_execute`; `run` measures latency.
Tools raise `ToolError` with a helpful message when the input does not fit (e.g. NDVI needs NIR).

## Conventions
- Overlays are stored by `OverlayStore` (GeoJSON or PNG) and referenced by id; GeoJSON is lon/lat for
  georeferenced images, or image-pixel coordinates `[x, height - y]` for plain images (Leaflet `CRS.Simple`).
- Heavy imports (torch, transformers, ultralytics) are lazy; tests mock models and never need them.
- Fine-tuned weight locations are documented in `docs/TRAINING.md` and probed by each model spec.
- After each phase: tests + ruff + mypy + eslint + tsc green, note in `docs/PROGRESS.md`, git commit.
- Windows is the primary dev platform: keep PowerShell scripts working alongside the Makefile.
