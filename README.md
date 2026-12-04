# SatQuery AI

**An Interactive Vision-Language Assistant for Multimodal Remote Sensing Image Analysis through Text Queries**
(college engineering major project).

> **Status: under development.** Research/academic prototype. See [Status and limitations](#status-and-limitations)
> before relying on any output.

## What it does
Upload a satellite image (PNG / JPG / GeoTIFF) or open a saved Sentinel-2 / Sentinel-1 scene, ask a question in plain
English ("how many ships are in the harbour?", "how much vegetation is there?", "what changed between these two
dates?"), and get one written answer with **visual evidence** on an interactive map: oriented bounding boxes,
segmentation masks, spectral-index heatmaps and change maps. Sessions are saved to History and can be exported
as a PDF report.

Everything runs on `localhost`, at zero cost, and offline after setup. It needs a 16 GB RAM laptop and no GPU
(CUDA is used automatically if present).

Based on *Remote Sensing ChatGPT: Solving Remote Sensing Tasks with ChatGPT and Visual Models* (Guo et al.,
IGARSS 2024). Differences from that paper: an open-source local router instead of paid ChatGPT, fully offline
operation, specialist models for counting and measurement, Sentinel-2 multispectral and Sentinel-1 SAR support,
and tooling for an Indian test set (not yet collected; see Status).

## Architecture: router -> executor -> composer

```
 question + image
        |
        v
 +-------------+   JSON plan (which tools, which args)
 |   Router    |   local LLM via Ollama (qwen2.5:3b); rule-based fallback if Ollama is unavailable
 +-------------+
        |
        v
 +-------------+   runs the planned tools with time/concurrency limits and cancellation;
 |  Executor   |   each tool returns a ToolResult (summary, metrics, overlays, latency, model, fine-tuned flag)
 +-------------+
        |
        v
 +-------------+   writes one grounded answer; every number is copied verbatim from a tool's
 |  Composer   |   metrics and cited (enforced by a number-guard test)
 +-------------+
        |
        v
 answer + overlays (GeoJSON / PNG) streamed to the browser over SSE, shown on a Leaflet map
```

Models are loaded once, lazily, by a `ModelManager`. If fine-tuned weights are missing in `models/`, the
pretrained model is used and the UI shows a **pretrained** badge.

## The seven tools
| Tool | What it does | Model / method |
|---|---|---|
| `describe_scene` | Caption the image | Florence-2-base (+ optional LoRA) |
| `answer_visual_question` | Free-form visual Q&A | Florence-2-base (+ optional LoRA) |
| `detect_objects` | Detect and count objects (ships, planes, vehicles, ...) with oriented boxes | YOLO11-OBB, sliced inference |
| `segment_land_cover` | Land-cover segmentation and class areas | SegFormer (LoveDA classes when fine-tuned) |
| `spectral_index` | NDVI / NDWI / NDBI maps and statistics (needs the right bands) | rasterio + numpy |
| `detect_change` | Change between two dates | Index differencing (+ optional Siamese U-Net) |
| `map_flood_sar` | Flood/water mapping from Sentinel-1 SAR | Speckle filter + Otsu (+ optional U-Net) |

The **Change studio** page (`/change`) runs a fixed before/after comparison with a compatibility pre-check.
An optional **Live data** module can search free, keyless STAC catalogues for a Sentinel window over a drawn box;
the offline pipeline never depends on it.

## Tech stack
- **Backend:** Python 3.11, FastAPI, Uvicorn, Pydantic v2, pydantic-settings, SQLModel + SQLite, Server-Sent Events, ReportLab (PDF)
- **LLM:** Ollama running `qwen2.5:3b` (configurable) for routing and composing
- **Vision / geo:** Florence-2, Ultralytics YOLO11-OBB, SegFormer (transformers), PyTorch (CPU or CUDA), rasterio, numpy
- **Frontend:** React, Vite, TypeScript, Tailwind CSS, react-leaflet, Zustand
- **Quality:** pytest, ruff, mypy, ESLint, tsc, vitest
- **Training:** Kaggle/Colab notebooks in `notebooks/` (training does not run locally)

## Requirements
- Python 3.11, Node.js 20+, Git
- [Ollama](https://ollama.com/download) (the app still works without it using rule-based fallbacks)
- 16 GB RAM; no GPU required

## Setup and run - Windows (PowerShell)
```powershell
# 1. Backend + frontend dependencies (venv, CPU PyTorch, transformers, ultralytics, npm install)
.\scripts\setup.ps1 -WithML

# 2. Local LLM: install Ollama from https://ollama.com/download, then
ollama pull qwen2.5:3b               # router + composer LLM (about 2 GB)

# 3. One-time download of the pretrained vision models (needs internet)
.\scripts\download_models.ps1

# 4. Run backend (:8000) and frontend (:5173) together
.\scripts\dev.ps1                    # add -Demo to warm up all models at start-up
```
Open <http://localhost:5173>. API docs: <http://127.0.0.1:8000/docs>.

To run the parts separately:
```powershell
# backend
cd backend; ..\.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000
# frontend (second terminal)
cd frontend; npm run dev
```

## Setup and run - Linux / macOS
```bash
make setup-ml
curl -fsSL https://ollama.com/install.sh | sh   # install Ollama
ollama pull qwen2.5:3b
make models
make dev          # or: make demo
```

Without `-WithML` / `setup-ml` only the lightweight stack is installed (enough for the tests, the spectral/SAR/change
tools and the UI); captioning, detection and segmentation need the ML extras.

## Configuration
Copy `.env.example` to `.env` (all settings optional). Useful settings: `SATQUERY_PROFILE` (`auto|lite|gpu`),
`SATQUERY_OLLAMA_MODEL` (`qwen2.5:1.5b`, `qwen2.5:3b`, `qwen2.5:7b`), `SATQUERY_DEMO_MODE`.
Live data: `SATQUERY_LIVE_ENABLED`, `SATQUERY_LIVE_MAX_AREA_KM2`, `SATQUERY_LIVE_SCHEDULER_ENABLED`, `SATQUERY_LIVE_CHECK_INTERVAL_H`.

## Demo mode
```powershell
.\scripts\prepare_demo.ps1 --status       # which sample images are present
.\scripts\prepare_demo.ps1 --synthetic    # offline stand-ins for the sample slots (not real imagery)
.\scripts\dev.ps1 -Demo
```
Sample imagery is not committed; see `docs/USER_GUIDE.md` for providing your own public images.

## Tests and quality
```powershell
.\scripts\test.ps1     # pytest + frontend type-check
.\scripts\lint.ps1     # ruff, mypy, eslint, tsc
cd frontend; npm test  # vitest
```

## Status and limitations
- **Under development.** This is an academic prototype, not a finished product.
- **Only pretrained weights.** No fine-tuned weights are included or have been trained yet; every model runs with
  its public pretrained weights and the UI shows the *pretrained* badge. Training notebooks exist in `notebooks/`
  (see `docs/TRAINING.md`).
- **No Indian test set yet.** The tooling and protocol for the Indian change-detection test set exist
  (`docs/INDIA_DATASET.md`, `evaluation/scripts/india_change.py`), but **0 image pairs** have been collected, so
  there are no Indian evaluation results.
- **No accuracy claims on real imagery.** The results in `evaluation/results/` cover router behaviour, latency,
  pipeline reliability and a check on *synthetic* rasters with known changes. None of them measures accuracy on
  real satellite imagery, and they must not be quoted as such.
- **Not validated for real-world flood prediction or disaster response.** Flood and change outputs show
  *observed* differences between images, not confirmed events. No cloud/shadow mask is applied. Do not use this
  software for emergency, safety or operational decisions.
- Weights, imagery, databases and other large or licensed files are not in this repository (see `.gitignore`).

## Documentation
`docs/ARCHITECTURE.md`, `docs/API.md`, `docs/USER_GUIDE.md`, `docs/TRAINING.md`, `docs/INDIA_DATASET.md`,
`docs/INDIA_EVALUATION.md`, `docs/VIVA_NOTES.md`, `docs/PROGRESS.md`. Rules for AI coding assistants: `CLAUDE.md`.

## Trained weights
Training runs in Kaggle/Colab (`notebooks/`, `docs/TRAINING.md`). Put the exported weights in `models/`; the app
detects them automatically and switches the badge from *pretrained* to *fine-tuned*.
