# User guide

## 1. Start the app
```powershell
.\scripts\dev.ps1            # backend :8000 + frontend :5173
.\scripts\dev.ps1 -Demo      # same, and pre-load every model (and the Ollama model) at start-up
```
Open <http://localhost:5173>. Make sure Ollama is running (`ollama serve`; the Windows app does this for you). If it is not,
the header shows **LLM offline: rule router** and the app still works with the keyword router and template answers.

## 2. Load an image
* **Upload image** (PNG, JPG, GeoTIFF) or drag a file onto the upload box.
* **Sample scenes**: harbour, airport, farmland, flood area, city growth (before/after), SAR flood, Sentinel-2 scene.
  A grey sample means its file is missing: run `.\scripts\prepare_demo.ps1 --status` to see which, then
  * `.\scripts\prepare_demo.ps1 --sources data\samples\sources.json` (copy `sources.example.json`, fill in public image URLs you may use), or
  * `.\scripts\prepare_demo.ps1 --local harbour=C:\pics\port.jpg city_before=a.tif city_after=b.tif`, or
  * `.\scripts\prepare_demo.ps1 --synthetic` for offline *stand-ins* of the Sentinel / before-after slots (clearly synthetic; for UI demos only).
* **Add before image** (change detection, or new-flooding vs permanent water on SAR).

What works with which image:

| Image | Good questions | Needs |
|-------|----------------|-------|
| RGB aerial / satellite (high resolution) | counting objects, land-cover percentages and hectares, describe | - |
| Sentinel-2 multispectral GeoTIFF | NDVI / NDWI / NDBI, areas in hectares, change between dates | NIR (B08), SWIR (B11) for NDBI |
| Sentinel-1 SAR GeoTIFF (VV, VH) | flooded / open-water area | VV band |
| Two images of the same area | "what changed", "how much vegetation was lost" | same footprint (the app checks overlap and alignment) |

Detection is trained for sub-metre imagery; on 10 m Sentinel pixels counts are unreliable and the answer says so.

## 3. Ask
Type a question or click a suggestion. Examples:
* "How many ships are in the harbour?"
* "What percentage of the image is water and forest?"
* "How healthy is the vegetation?" (Sentinel-2)
* "Count the ships and check if the water area changed since 2022" (two tools in one question)
* "Which areas are flooded?" (SAR)

## 4. Read the evidence
* **Map (centre):** oriented boxes (click one for class, confidence, size), segmentation masks, index heatmaps, change maps.
  The **Layers** panel has toggles, an opacity slider and the legend. With a before image, drag the **swipe** line.
* **Trace (right):** the router plan (and why the rule router was used, if so), every tool with live status, latency, model and
  version, a **pretrained / fine-tuned** badge, limitations, and raw metrics. Click an earlier answer in the chat to see its trace and layers.
* **Answer (left):** the sentence numbers come from tool results; the badge "every number came from a tool" confirms the guard passed.
  A *template answer* means the LLM was unavailable or wrote a number no tool produced.

## 5. Pages
* **Live data** (needs internet): choose Sentinel-2 (optical) or Sentinel-1 (radar, sees through clouds), press **Draw box on map** and drag a rectangle (max about 20 x 20 km), set the date range and the cloud slider.
  * **Latest image** downloads only your box from the newest scene that is clear *inside the box* and shows it; **Analyse this image** opens it in the normal Analyse page, where every tool and question works.
  * **List scenes in date range** shows scenes with thumbnails, dates and cloud; **Use** downloads that one.
  * **Compare latest with this date** fetches the latest and the scene nearest your chosen past date and runs change detection (Sentinel-1: flood mapping with the earlier scene as reference); **Open in Analyse** lets you ask follow-up questions with the before/after swipe.
  * **Watch this area** saves the box with a rule such as "alert if water area (NDWI) grows by more than 20%".
  * Messages tell you when you are offline, when no cloud-free scene exists (try a higher cloud limit or Sentinel-1), or when the box is too large. Repeat requests are served from a local cache. The background map uses OpenStreetMap tiles, which also need internet.
* **Watch areas**: alerts at the top (dismiss when handled), each area's baseline, last scene, status and history, **Check now**, pause, reset baseline, delete. The app checks once a day *while it is running*; a badge in the header shows open alerts.
* **History**: reopen a conversation, export a **PDF report** (question, answer, evidence image, tool table with timings and model versions), delete.
* **Model status**: loaded models, device, pretrained vs fine-tuned, latency, Ollama status, tool list; "Load all models now" warms them up.
* **Evaluation**: charts of the results written by `evaluation/scripts` (empty until you run them).
* **About**: architecture, base paper and a short project statement (add your team and guide names to `frontend/src/pages/About.tsx` if your institution requires them).

## 6. Troubleshooting
| Symptom | Fix |
|---------|-----|
| "backend offline" badge | start the backend (`.\scripts\dev.ps1`), check port 8000 |
| "LLM offline" | start Ollama and `ollama pull qwen2.5:3b`; the app keeps working with rules |
| First question takes a minute | models and the LLM load lazily; use `-Demo` or "Load all models now" |
| `NDVI needs a near-infrared band` | the image is RGB; use a Sentinel-2 GeoTIFF |
| "Flood mapping needs a Sentinel-1 SAR image" | upload a VV/VH GeoTIFF or open the SAR sample |
| Upload rejected (413) | file larger than `SATQUERY_MAX_UPLOAD_MB` (default 200) |
| Detection/segmentation errors about missing packages | install the ML extras: `.\scripts\setup.ps1 -WithML` and `.\scripts\download_models.ps1` |
| Live data: "You are probably offline" | no internet or the catalogue is down; everything else still works offline |
| Live data: "No scene ... less than X% cloud" | raise the cloud slider, widen the dates, or use Sentinel-1 |
| Live data: box too large | draw a smaller box (limit `SATQUERY_LIVE_MAX_AREA_KM2`) |
| Tool says "server is busy" or "timed out ... asked to stop" | another analysis is still running (a timed-out model call keeps its slot until it returns); wait a moment and retry, or restart the backend |
| A GeoTIFF shows in image coordinates instead of on the map | it is rotated, south-up or very large in a projected CRS, so overlays could not be placed exactly; results and hectares are still correct |
| Slow on CPU | try `SATQUERY_OLLAMA_MODEL=qwen2.5:1.5b`, or smaller images |

## 7. Evaluation (for the report)
```powershell
.venv\Scripts\python evaluation\scripts\eval_router.py            # LLM router vs rule router on 200 labelled questions
.venv\Scripts\python evaluation\scripts\benchmark_latency.py      # per-tool latency for this hardware profile
.venv\Scripts\python evaluation\scripts\eval_pipeline.py      # tool success, schema validity, invalid input/plan handling, timeouts, end to end (--llm for the Ollama router)
.venv\Scripts\python evaluation\scripts\label_india.py            # label your Indian test images (data\india_samples)
.venv\Scripts\python evaluation\scripts\eval_routed_vs_florence.py   # routed system vs Florence-2 alone
.venv\Scripts\python evaluation\scripts\score_india.py            # routed system on the India set
```
Results land in `evaluation/results/` and appear on the Evaluation page. Never type numbers into the report by hand; cite these files.

**What `eval_pipeline.py` does and does not show.** It runs the real tools, orchestrator and models, but on **synthetic inputs**:
generated 512x512 Sentinel-2 and Sentinel-1 rasters, a darkened copy of the harbour sample as the "before" image, and the
**team-authored** questions in `evaluation/router_queries.jsonl` (answerable ones; not independently labelled). It therefore measures
whether the pipeline runs and returns well-formed output (execution success, schema validity, error handling, timeouts, end-to-end
completion). It does **not** measure whether answers are correct and must not be cited as accuracy. Pass/fail counts are repeatable;
the timestamp and latencies in the file change on every run. Failures are counted, never dropped, and each failed tool step lists its error.

## 8. Database safety
The SQLite file is `data\satquery.db` (git-ignored). On every start the app checks it: missing tables or columns are added automatically,
and before the first column change it copies the file to `data\satquery.db.bak-<timestamp>`. Existing data is never dropped or recreated.
If the backend refuses to start with a `SchemaMismatch` message, the database was written by a newer version or needs a manual change;
nothing was modified. To go back: stop the app and copy the newest `.bak-*` file over `satquery.db`. Back up the file yourself before
big upgrades (stop the app first, then copy `satquery.db`; the `-wal` and `-shm` files next to it are temporary). Details: `docs/ARCHITECTURE.md`.
