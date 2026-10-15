# SatQuery AI

An interactive vision-language assistant for multimodal remote sensing image analysis through text queries.
Upload a satellite image (PNG / JPG / GeoTIFF) or open a sample Sentinel scene, ask a question in plain
English, and get an answer with visual evidence on an interactive map: oriented boxes, segmentation
masks, index heatmaps and change maps.

A **local LLM router** (Ollama) plans which specialist tools to run, the tools produce measured results, and a
**composer** writes one answer that only uses numbers returned by tools. Everything runs on `localhost`,
for free, and offline after setup.

**Optional online mode (Live data):** draw a box on a map, fetch the latest cloud-free Sentinel-2 / Sentinel-1 window
(only your box is downloaded), compare two dates, and set up watch areas with alert rules. Without internet the rest of the
app works exactly as before.

Based on *Remote Sensing ChatGPT* (Guo et al., IGARSS 2024), with a fully local router, specialist
detection/segmentation/spectral/change/SAR tools, and evaluation on an Indian test set.

## Requirements
- Python 3.11, Node.js 20+, Git
- [Ollama](https://ollama.com/download) (for the router/composer LLM; the app still works without it using rule-based fallbacks)
- 16 GB RAM; no GPU required (CUDA is used automatically if present)

## Setup - Windows (PowerShell)
```powershell
.\scripts\setup.ps1 -WithML          # venv, backend deps incl. CPU PyTorch + transformers + ultralytics, npm install
# Install Ollama from https://ollama.com/download, then:
ollama pull qwen2.5:3b               # router + composer LLM (about 2 GB)
.\scripts\download_models.ps1        # one-time download of pretrained vision models (needs internet)
.\scripts\dev.ps1                    # backend :8000 + frontend :5173
.\scripts\dev.ps1 -Demo              # same, warming up all models at start-up
```
Open <http://localhost:5173>. API docs: <http://127.0.0.1:8000/docs>.

## Setup - Linux / macOS
```bash
make setup-ml
# install Ollama: curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5:3b
make models
make dev          # or: make demo
```

Without `-WithML` only the lightweight stack is installed (enough to run the tests, the spectral/SAR/change
tools and the UI); detection, captioning and segmentation need the ML extras.

## Demo mode
```powershell
.\scripts\prepare_demo.ps1 --status       # which sample images are present
.\scripts\prepare_demo.ps1 --synthetic    # offline stand-ins for the Sentinel / before-after slots (not real imagery)
.\scripts\dev.ps1 -Demo                   # warm up all models and the Ollama model at start-up
```
See `docs/USER_GUIDE.md` for providing your own public sample images.

## Configuration
Copy `.env.example` to `.env`. Useful settings: `SATQUERY_PROFILE` (`auto|lite|gpu`),
`SATQUERY_OLLAMA_MODEL` (`qwen2.5:1.5b`, `qwen2.5:3b`, `qwen2.5:7b`), `SATQUERY_DEMO_MODE`.
Live data: `SATQUERY_LIVE_ENABLED`, `SATQUERY_LIVE_MAX_AREA_KM2` (400), `SATQUERY_LIVE_SCHEDULER_ENABLED`, `SATQUERY_LIVE_CHECK_INTERVAL_H` (24).

## Tests and quality
```powershell
.\scripts\test.ps1     # pytest + frontend type-check
.\scripts\lint.ps1     # ruff, mypy, eslint, tsc
```

## Documentation
`docs/ARCHITECTURE.md`, `docs/API.md`, `docs/USER_GUIDE.md`, `docs/TRAINING.md`, `docs/VIVA_NOTES.md`,
`docs/PROGRESS.md`. Evaluation scripts: `evaluation/scripts/` (results in `evaluation/results/`). Project rules for AI assistants: `CLAUDE.md`.

## Trained weights
Training runs in Kaggle/Colab (see `notebooks/` and `docs/TRAINING.md`). Place the exported weights in
`models/`; the app detects them automatically and switches the badge from *pretrained* to *fine-tuned*.
