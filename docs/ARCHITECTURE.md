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
| UI | `frontend/src` | Map-first workstation, trace panel, history, model status, evaluation dashboard |

## Data flow of one question

1. `POST /api/chat` creates (or continues) a session bound to an image (and optional *before* image) and returns an SSE stream.
2. **Router**: builds a prompt from the tool registry and image metadata (bands, georeferenced?, second image?). Ollama returns a JSON plan. The validator fixes tool names, coerces arguments to the schema, removes invented optional arguments (e.g. thresholds the user never mentioned), caps the plan at four steps. On any failure the rule-based router plans instead and the trace says why. `plan_created` is sent.
3. **Executor**: runs steps in order inside a worker thread with a timeout; a failing tool does not stop later tools. Context such as the *before* image is injected. `tool_started` / `tool_finished` (with overlay references) are sent.
4. **Composer**: the LLM sees only structured tool results and must copy numbers and cite tools. Tokens stream as `answer_token`. A guard checks each number against the numbers present in tool results (and the question); on violation the stream is replaced (`answer_replace`) by the template composer, which is built from the tools' own summaries.
5. Everything is persisted (turn, plan, tool results, latency, overlays) for History and PDF reports.

## Key design decisions

* **Local router instead of a paid API.** Free, private and offline; the cost is latency and weaker planning, handled by validation and a deterministic fallback.
* **Tools own the numbers.** Counts, areas (hectares from the geotransform), thresholds come from code, never from the LLM.
* **Graceful degradation everywhere.** Missing weights -> pretrained badge; Ollama down -> rules; tool error -> explained in the answer; oversized upload -> clear 413.
* **Honest limits.** Each `ToolResult` carries `limitations` (coarse resolution for detection, pretrained models, non-georeferenced input), which are shown in the trace and cited in answers.
* **Overlay coordinates.** Georeferenced images use WGS84 lon/lat and Leaflet's EPSG:3857; plain images use an image CRS `[x, height - y]` with `CRS.Simple`.
* **Large images.** Detection runs on overlapped 1024 px tiles with box merging (oriented-box NMS, edge-cut removal); segmentation on 512 px tiles with core-region stitching; spectral/change/flood statistics are computed tile by tile at full resolution.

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
