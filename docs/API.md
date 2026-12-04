# API reference

Base URL `http://127.0.0.1:8000`. Interactive docs: `/docs` (Swagger) and `/redoc`; schema: `/openapi.json`.
All errors share one envelope:

```json
{"error": {"code": "not_found", "message": "Session 'x' was not found.", "details": null}}
```

Codes you will meet: `validation_error` (422), `not_found` (404), `image_required` (400), `empty_file` (400),
`file_too_large` (413), `unsupported_image` (415; also used for corrupt files and for images above `SATQUERY_MAX_IMAGE_PIXELS`, default 250 megapixels), `sample_files_missing` (404), `http_error`, `internal_error` (500).

## Images
| Method | Path | Notes |
|--------|------|-------|
| POST | `/api/images` | multipart `file` (PNG/JPG/GeoTIFF, up to `SATQUERY_MAX_UPLOAD_MB`). Returns metadata incl. `kind` (rgb/multispectral/sar/grayscale), `band_names`, `crs`, `pixel_size_m`, `map` (`mode` and Leaflet bounds: `geo` = WGS84 lon/lat on the web map; `pixel` = image coordinates, used for plain PNG/JPG and also for georeferenced rasters that are rotated, south-up or visibly skewed in lon/lat, where overlays could not be placed faithfully; hectares are still computed for those), `suggested_questions` |
| GET | `/api/images` / `/api/images/{id}` | list / metadata |
| GET | `/api/images/{id}/preview?max_px=` | percentile-stretched PNG for display |
| DELETE | `/api/images/{id}` | |

## Chat (Server-Sent Events)
`POST /api/chat` with
```json
{"question": "How many ships are in the harbour?", "image_id": "…", "before_image_id": null, "session_id": null}
```
Provide `image_id` to start a session or `session_id` to continue one. Response `text/event-stream`:

| Event | Data |
|-------|------|
| `turn_started` | `turn_id`, `session_id` |
| `plan_created` | `router` (`llm`/`fallback`), `fallback_reason`, `issues`, `unanswerable`, `steps[{step,tool,args}]`, `latency_ms` |
| `tool_started` | `step`, `tool`, `args` |
| `tool_finished` | `status` (`ok`/`error`), `summary`, `metrics`, `overlays[{id,kind,layer_type,label,legend,opacity,url}]`, `model_name`, `model_version`, `used_finetuned`, `limitations`, `latency_ms`, `error` |
| `answer_token` | `text` |
| `answer_replace` | `text` - the number guard replaced the streamed text with the template answer |
| `answer_done` | `answer`, `composer` (`llm`/`template`), `composer_note`, `numbers_grounded`, `latency_ms`, `composer_ms`, `turn_id` |
| `error` | `message`, `detail` (the exception class name only; the full trace is in the backend log, never in the response) |

A failed tool does not stop the stream: its `tool_finished` has `status: "error"` and a plain-language `error`. Besides tool-specific
messages, these come from the executor: *timed out after N s and was asked to stop* (`SATQUERY_TOOL_TIMEOUT_S`, default 300),
*server is busy* (all `SATQUERY_TOOL_SLOTS` execution slots, default 2, are occupied, including by timed-out jobs that have not stopped yet;
a new job waits up to `SATQUERY_TOOL_QUEUE_WAIT_S`, default 30 s), *was cancelled* (server shutting down).

## Sessions, overlays, reports
| Method | Path | Notes |
|--------|------|-------|
| GET | `/api/sessions` | newest first, with image info and turn count |
| GET | `/api/sessions/{id}` | turns with plan, tool runs (full results) and overlays |
| DELETE | `/api/sessions/{id}` | |
| GET | `/api/overlays/{id}` | `application/geo+json` or RGBA `image/png` (covers the whole image extent) |
| POST | `/api/reports/{session_id}?turn_id=` | PDF: question, answer, evidence image with overlays, tool table (timings, model versions, weights), metrics |

## Models, samples, evaluation
| Method | Path | Notes |
|--------|------|-------|
| GET | `/api/models/status` | profile, CUDA, per-model `loaded`, `device`, `weights` (fine-tuned/pretrained), `avg_latency_ms`, LLM availability, tool specs |
| POST | `/api/models/warmup` | `{"keys": [...]}` or empty body for all |
| GET | `/api/samples` | demo slots, `available`, `missing`, `hint` |
| POST | `/api/samples/{id}/open` | registers the sample image(s) and returns them with suggested questions |
| GET | `/api/evaluation/results` | contents of `evaluation/results/*.json` and chart PNG names |
| GET | `/api/evaluation/charts/{name}` | chart PNG |
| GET | `/health` | liveness, profile, version |

There is no authentication or per-user isolation: every client that can reach the port sees every image and session. Run it on localhost only.

## Change Intelligence Studio (two-image comparison)
- `GET /api/change/compatibility?before_image_id=&after_image_id=&index=auto|ndvi|ndwi|ndbi|rgb` - read-only pre-flight
  (no pixels read). Returns `can_run`, `status` (`compatible` / `compatible_with_warnings` / `incompatible`), a list of
  `checks` (`{id, level: ok|warn|error, message}`: same image, SAR/optical mix, georeferenced vs plain, footprint overlap,
  CRS and size differences, index bands, cloud-mask caveat), `available_indices`, `recommended_index` and a summary of both
  images (CRS, pixel size, bounds, bands, acquisition date when known).
- `POST /api/change/compare` body `{before_image_id, after_image_id, index?, threshold?, method?, include_index_overlay?}` -
  refuses incompatible pairs with `422 incompatible_images` (the report is in `error.details`), otherwise streams the same
  events as `/api/chat`. The plan is fixed (`detect_change`, plus `spectral_index` on the after image for NDVI/NDWI/NDBI),
  so no LLM router is involved; the answer is still composed and number-checked, and the session appears in History and
  can be exported with `POST /api/reports/{session_id}`.
- Turn `status` is now `running | done | error | cancelled`. Closing the stream (the Cancel / Stop button) stops the running tool at its
  next raster read and saves the turn as `cancelled`; turns an earlier server left `running` are closed as `error` ("Interrupted") at start-up.
- `detect_change` metrics now also carry `total_pixels`, `valid_coverage_percent`, `excluded_pixels`, `crs`, `pixel_size_m`,
  `bounds_wgs84`, `area_basis`, `before_image`, `after_image`, `before_date`, `after_date` (null when unknown).

## Live satellite data (optional online mode)
Needs internet; every other endpoint works offline. Errors use the usual envelope with codes `offline` (503),
`area_too_large` (422), `no_scenes` (404), `no_cloud_free_scene` (404), `partial_coverage` (422),
`invalid_live_request` (422), `live_disabled` (403). Boxes are WGS84 `{west, south, east, north}`; `source` is
`sentinel-2` or `sentinel-1`.

| Method | Path | Notes |
|--------|------|-------|
| GET | `/api/live/status` | enabled, max box area, catalogue URLs, scheduler (no network call) |
| POST | `/api/live/search` | `{source, bbox, start?, end?, max_cloud, limit}` -> scenes newest first (id, date, scene cloud %, thumbnail URL). Asset URLs are never returned |
| POST | `/api/live/fetch` | `{source, bbox, scene_id?, end?, max_cloud}`; without `scene_id` = latest scene that is clear **inside the box**. Downloads only the box, returns the registered image, `cloud_pct_bbox`, `valid_pct_bbox`, `from_cache`, and any newer scenes skipped (with the reason) |
| POST | `/api/live/compare` | `{source, bbox, before_date or before_scene_id, after_scene_id?, max_cloud, index}` -> fetches both dates on the same 10 m grid, runs `detect_change` (Sentinel-2) or `map_flood_sar` with the earlier image as pre-flood reference (Sentinel-1); returns the tool result, overlays and a chat `session_id` holding both images |
| GET, POST | `/api/live/watch` | list / create watch areas `{name, bbox, index: ndvi/ndwi/ndbi, direction: increase/decrease/either, threshold_pct, max_cloud}` |
| PATCH, DELETE | `/api/live/watch/{id}` | edit (name, direction, threshold, cloud, enabled) / delete with history |
| POST | `/api/live/watch/{id}/check` | check now (the scheduler does this daily) -> `{watch, check}`; `check` is null when there is no new or no clear scene |
| POST | `/api/live/watch/{id}/reset-baseline` | next clear scene becomes the reference |
| GET | `/api/live/watch/{id}/checks` | history |
| GET, POST | `/api/live/alerts`, `/api/live/alerts/{check_id}/ack` | unacknowledged triggered checks / dismiss one |

Image objects fetched this way carry a `live` field: source, scene id, acquisition date, platform, scene and in-box
cloud %, coverage, catalogue, bbox.

## Example
```bash
curl -N -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
     -d '{"question":"Compute NDVI","image_id":"<id>"}'
```
