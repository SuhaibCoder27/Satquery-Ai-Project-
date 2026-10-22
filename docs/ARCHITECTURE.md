# Architecture

SatQuery AI answers plain-English questions about satellite imagery with **visual evidence**. A local LLM only *plans* which
specialist tools to run; the tools *measure*; a composer *rephrases* the tool results. Every number in an answer comes from a
tool output.

```mermaid
flowchart LR
    U[User: image + question] --> UI[React UI<br/>chat · Leaflet map · trace]
    UI -- "POST /api/chat (SSE)" --> API[FastAPI]
    API --> R{Router}
    R -- "Ollama qwen2.5 JSON plan" --> V[Plan validator<br/>repair / reject]
    R -. "Ollama down / invalid JSON / timeout" .-> F[Rule-based fallback<br/>keywords + regex]
    V --> X[Executor<br/>timeouts · progress events]
    F --> X
    X --> T1[describe_scene / answer_visual_question<br/>Florence-2 + optional LoRA]
    X --> T2[detect_objects<br/>YOLO11-OBB sliced]
    X --> T3[segment_land_cover<br/>SegFormer LoveDA]
    X --> T4[spectral_index<br/>NDVI NDWI NDBI]
    X --> T5[detect_change<br/>index diff / Siamese U-Net]
    X --> T6[map_flood_sar<br/>Lee + Otsu / U-Net]
    T1 & T2 & T3 & T4 & T5 & T6 --> RES[ToolResult<br/>summary · metrics · overlays · latency · model · fine-tuned flag]
    RES --> C[Composer<br/>LLM from tool results only]
    C --> G{Number guard}
    G -- ok --> A[Answer + sources]
    G -- "ungrounded number" --> TC[Template composer]
    TC --> A
    RES --> O[(Overlay store<br/>GeoJSON · PNG)]
    API --> DB[(SQLite<br/>images · sessions · turns · tool runs)]
    A --> UI
    O --> UI
```

## Layers

| Layer | Where | Responsibility |
|-------|-------|----------------|
| Geo / image | `backend/app/geo` | Read PNG/JPG/GeoTIFF, band roles (Sentinel-2 B02/B03/B04/B08/B11, Sentinel-1 VV/VH), CRS and pixel size, overlapped tiling and merging, pixel -> WGS84, overlay rasterisation/storage, previews |
| Tools | `backend/app/tools` | One class per specialist with `name`, router-facing `description`, JSON `input_schema`, `run(image_ref, **args) -> ToolResult` |
| Models | `backend/app/core/model_manager.py` | Lazy, thread-safe, load-once model cache; status (loaded, device, fine-tuned vs pretrained, latency); weight probes for `models/` |
| Router | `backend/app/router` | Prompt from registry + few-shot + image metadata; Ollama JSON plan; validation/repair; rule-based fallback; executor |
| Composer | `backend/app/composer` | LLM answer from tool results only; incremental number guard; deterministic template fallback and sources footer |
| Orchestrator | `backend/app/core/orchestrator.py` | One turn = route -> execute -> compose; persists everything; emits the stream events |
| API | `backend/app/api` | images, chat (SSE), sessions, overlays, models, samples, reports, evaluation |
| Live (optional) | `backend/app/live` | STAC search, bbox-only COG window reads, cloud check from the scene classification layer, window cache, date comparison, watch areas + daily scheduler. Never imported by the offline pipeline |
| UI | `frontend/src` | Map-first workstation, trace panel, history, model status, evaluation dashboard |

## Data flow of one question

1. `POST /api/chat` creates (or continues) a session bound to an image (and optional *before* image) and returns an SSE stream.
2. **Router**: builds a prompt from the tool registry and image metadata (bands, georeferenced?, second image?). Ollama returns a JSON plan. The validator fixes tool names, coerces arguments to the schema, removes invented optional arguments (e.g. thresholds the user never mentioned), caps the plan at four steps. On any failure the rule-based router plans instead and the trace says why. `plan_created` is sent.
3. **Executor**: runs steps in order, each in a short-lived worker thread managed by a bounded runner (see *Execution limits and cancellation*); a failing tool does not stop later tools. Context such as the *before* image is injected. `tool_started` / `tool_finished` (with overlay references) are sent.
4. **Composer**: the LLM sees only structured tool results and must copy numbers and cite tools. Tokens stream as `answer_token`. A guard checks each number against the numbers present in tool results (and the question); on violation the stream is replaced (`answer_replace`) by the template composer, which is built from the tools' own summaries.
5. Everything is persisted (turn, plan, tool results, latency, overlays) for History and PDF reports.

## Key design decisions

* **Local router instead of a paid API.** Free, private and offline; the cost is latency and weaker planning, handled by validation and a deterministic fallback.
* **Tools own the numbers.** Counts, areas (hectares from the geotransform), thresholds come from code, never from the LLM.
* **Graceful degradation everywhere.** Missing weights -> pretrained badge; Ollama down -> rules; tool error -> explained in the answer; oversized upload -> clear 413.
* **Assumed bands are disclosed.** A multispectral GeoTIFF without band descriptions gets band names guessed from its band count; spectral, change and flood results then carry a limitation saying so.
* **Honest limits.** Each `ToolResult` carries `limitations` (coarse resolution for detection, pretrained models, non-georeferenced input), which are shown in the trace and cited in answers.
* **Overlay coordinates.** Georeferenced north-up images use WGS84 lon/lat and Leaflet's EPSG:3857; plain images, and rotated / south-up / projection-skewed rasters (footprint corners more than 0.5 % of the extent away from their lon/lat bounding box), use an image CRS `[x, height - y]` with `CRS.Simple` so overlays always line up with the picture.
* **Large images.** Detection runs on overlapped 1024 px tiles with box merging (oriented-box NMS, edge-cut removal); segmentation on 512 px tiles with core-region stitching; spectral/change/flood statistics are computed tile by tile at full resolution.

## Execution limits and cancellation

Python cannot kill a running thread, so a timeout cannot forcibly stop a tool. `backend/app/core/cancel.py` therefore:

* runs every tool call through a `BoundedRunner` with `SATQUERY_TOOL_SLOTS` slots (default 2). A slot is released only when the work has **really stopped**, so timed-out jobs that are still running keep counting and can never pile up beyond the limit;
* on timeout sets a cancel token. `read_bands` (every tile of every tool reads through it) calls `check_cancelled()`, so tiled tools stop at the next tile. A single model forward pass cannot be interrupted: it finishes, then the next read stops the job;
* when all slots are busy, a new job waits up to `SATQUERY_TOOL_QUEUE_WAIT_S` (30 s) and then gets a clear "server busy" tool error instead of queueing without limit;
* on shutdown the app lifespan cancels all running jobs; worker threads are daemons so the process can exit.

Remaining limit: one long model call (for example Florence-2 generation, about 20 s on CPU) keeps its slot until it returns. With the default 2 slots, two such stuck calls make new requests wait, then fail with "busy". Tools run in threads, not subprocesses; a subprocess would add per-call model loading, which the 16 GB laptop budget does not allow.

## Database schema upgrades

SQLite file `data/satquery.db`. `app/db/migrate.py` replaces bare `create_all`: it creates missing tables, adds **missing columns** that are nullable or have a plain default (after copying the file to `satquery.db.bak-<timestamp>`), and records `schema_info.version` (currently 1). A database from before versioning is adopted in place, never recreated. A new NOT NULL column without a default, or a database written by a newer app, stops start-up with an explanatory `SchemaMismatch` and leaves the file untouched. It does **not** detect changed column types, renames or drops; if the schema needs those, adopt Alembic at that point (stamp version 1 as the base). Recovery: stop the app, copy the newest `.bak-*` file over `satquery.db`.

## Model files and integrity

Weights live in `models/` (YOLO and fine-tuned weights, git-ignored) and the Hugging Face cache (Florence-2, SegFormer). `download_models` fetches the pretrained ones (needs internet); without it, a missing pretrained model fails with a clear tool error, never a crash. Optionally pin Hugging Face models with `SATQUERY_FLORENCE_REVISION` / `SATQUERY_SEGFORMER_REVISION` (commit hash). `python -m app.scripts.verify_models --write` (from `backend/`) records the SHA-256 of every weight file and the cached Hugging Face revisions in `models/model_manifest.json`; running it without `--write` later reports any change. These hashes are observed on your machine (trust on first use), not published checksums.

## Live satellite data (optional online mode)

```
Live tab -> /api/live/search -> pystac-client -> Element84 Earth Search (Sentinel-2 L2A) / Planetary Computer (Sentinel-1 RTC)
         -> /api/live/fetch  -> scene id re-resolved on the server -> rasterio WarpedVRT reads ONLY the box
                              -> 5-band (B02,B03,B04,B08,B11) or 2-band (VV,VH) GeoTIFF -> ImageStore -> normal tools
```
* **Asset names** were checked against fetched STAC items: Sentinel-2 `blue, green, red, nir` (10 m), `swir16`, `scl` (20 m), `thumbnail`; Sentinel-1 RTC `vv, vh` (linear gamma0 power, URLs signed with the `planetary-computer` package). All bands are warped onto one 10 m UTM grid snapped to multiples of 10 m, so two dates of the same box are pixel-aligned and the existing change/flood tools work unchanged.
* **Clouds** are measured inside the box from the scene classification layer (classes 3, 8, 9, 10 over valid pixels), not taken from the whole-tile figure; "Latest image" walks scenes newest-first until one passes. Radar has no cloud filter.
* **Cache**: window GeoTIFF + stats under `data/cache/live/`, keyed by scene and grid; repeats (even after the image record is deleted) download nothing.
* **Safety**: clients send scene ids, never URLs (no server-side request forgery); box area is capped (`SATQUERY_LIVE_MAX_AREA_KM2`, default 400); one watch analysis at a time.
* **Watch areas**: tables `watch_areas` and `watch_checks`. An asyncio task started in the app lifespan polls every 30 min and checks watches whose last check is older than `SATQUERY_LIVE_CHECK_INTERVAL_H` (24). A check finds scenes newer than the last one, takes the first clear one, runs `spectral_index`, and compares its hectares with the stored baseline scene. The percentage change is plain arithmetic on two tool numbers; the rule decides alert or not. Offline or API failures are logged and retried; they never crash the app.
* Disable everything with `SATQUERY_LIVE_ENABLED=false`; disable only the scheduler with `SATQUERY_LIVE_SCHEDULER_ENABLED=false`.

## Tool contract

```python
class Tool:
    name: str; description: str; input_schema: dict
    def run(self, image_ref: str, **args) -> ToolResult: ...

ToolResult = {summary, metrics, overlays, latency_ms, model_name, model_version, used_finetuned, limitations}
```

## Hardware profiles

`lite` (default without CUDA): `yolo11n-obb`, Florence-2-base with greedy decoding, `qwen2.5:3b` router, float32 on CPU.
`gpu` (CUDA detected): `yolo11s-obb`, fp16 Florence-2 with beam search. `SATQUERY_PROFILE=auto|lite|gpu`.
