# API reference

Base URL `http://127.0.0.1:8000`. Interactive docs: `/docs` (Swagger) and `/redoc`; schema: `/openapi.json`.
All errors share one envelope:

```json
{"error": {"code": "not_found", "message": "Session 'x' was not found.", "details": null}}
```

Codes you will meet: `validation_error` (422), `not_found` (404), `image_required` (400), `empty_file` (400),
`file_too_large` (413), `unsupported_image` (415), `sample_files_missing` (404), `http_error`, `internal_error` (500).

## Images
| Method | Path | Notes |
|--------|------|-------|
| POST | `/api/images` | multipart `file` (PNG/JPG/GeoTIFF, up to `SATQUERY_MAX_UPLOAD_MB`). Returns metadata incl. `kind` (rgb/multispectral/sar/grayscale), `band_names`, `crs`, `pixel_size_m`, `map` (`mode` geo/pixel and Leaflet bounds), `suggested_questions` |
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
| `error` | `message`, `detail` |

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

## Example
```bash
curl -N -X POST http://127.0.0.1:8000/api/chat -H "Content-Type: application/json" \
     -d '{"question":"Compute NDVI","image_id":"<id>"}'
```
