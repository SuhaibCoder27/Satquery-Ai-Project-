# Validation report (Phase 9, second pass)

Date: 2026-10-22. Machine: Windows 11, CPU only (`lite` profile), Python 3.11.9, Node 24, Ollama with `qwen2.5:3b`
installed, 42 GB free on C:. Everything below was executed in this session. Results from the first pass are kept only
where they were not invalidated by later changes.

## Quality gates (final run, after all changes)

| Check | Command (from `backend/` or `frontend/`) | Result |
|---|---|---|
| Backend tests | `..\.venv\Scripts\python -m pytest` | **237 passed**, 0 failed, 0 skipped, 151 warnings (rasterio `Affine *` PendingDeprecation from library code) |
| Lint, backend | `python -m ruff check .` | All checks passed |
| Lint, scripts + evaluation | `python -m ruff check ../evaluation ../scripts` | All checks passed |
| Format | `python -m ruff format --check .` | 91 files already formatted |
| Types | `python -m mypy app` | Success, 71 source files |
| TypeScript | `npm run typecheck` | 0 errors |
| ESLint | `npm run lint` | no problems |
| Vitest | `npx vitest run` | 4 files, **15 passed** |
| Production build | `npm run build` | built |

History: before this phase the suite had 150 tests (Phase 7) plus 24 (Phase 8). First pass: 209 passed. Second pass added
`test_cancel.py` 9, `test_migrate.py` 7, `test_verify_models.py` 5, `test_eval_pipeline.py` 6, one more audit test, = 237.
Failures seen and fixed during this pass, all caused by my own new code and none by existing code:

* `test_registry_has_all_tools` failed once in the full suite (passed alone). Cause: a new test of mine used an RGB PNG as its "SAR" fixture, so `segment_land_cover` really loaded SegFormer and left it loaded for later tests. Fixed the fixture and added an assertion that the section loads no model.
* mypy rejected `revision=None` / `**dict[str, str]` arguments to `from_pretrained`; fixed with typed kwargs that are only passed when a pin is set.
* The first end-to-end evaluation run scored 18/20 because my fixture used the same image as "before" and "after", which `detect_change` correctly refuses. Fixture fixed (distinct darkened copy), run repeated.

No existing test was modified or weakened.

## Evaluation script results (`evaluation/results/pipeline_reliability.json`)

Reproducibility: the counts below come from the same code and inputs every run (two runs of the tool, invalid-input, plan and timeout
sections gave identical counts; the end-to-end section has been run once since the fixture fix). Timestamps and latencies in the file
differ per run. The file is committed as a project artifact like the other `evaluation/results/*.json` files. It uses **synthetic
rasters and team-authored test cases** and is not an accuracy measurement.

Command: `.venv\Scripts\python evaluation\scripts\eval_pipeline.py --per-group 4` (rule router, template composer, real tools and
real pretrained models, isolated temporary database). Generated 2026-10-22T07:28:39Z.

| Section | Cases | Result |
|---|---|---|
| Tool execution (7 tools, 10 cases) | 10 | 10 executed, 0 failed |
| Output schema validity of executed results | 10 | 10 valid (ToolResult model, JSON-serialisable, overlays exist, GeoJSON FeatureCollection with finite coordinates, PNG overlays RGBA) |
| Invalid input (must raise a clear ToolError) | 9 | 9 handled |
| Invalid / repaired LLM plans | 10 | 10 as expected |
| Timeout handling (real tool, 1 ms budget) | 3 checks | timeout reported, slot freed, next request ok |
| End to end through the orchestrator | 20 queries | 20 completed, 20 without stream error, 22 tool steps ok / 0 failed, 20/20 numbers grounded |

Limits of these numbers (also stored in the file): the Sentinel-2/Sentinel-1 inputs are **generated synthetic 512x512 rasters**,
the "before" optical image is a darkened copy of the harbour sample, the questions come from the team-authored
`router_queries.jsonl` (answerable ones, first 4 per image-kind group, so 20 queries, not 24, because some groups are smaller),
and the rule router is used. A 100 % here means the pipeline runs and returns well-formed output, **not** that answers are
correct. Failures are counted (none occurred in the final run); the script lists the error for every failed tool step.

Not re-run: `eval_router.py` (needs about 35 min of Ollama time; `router_accuracy.json` from 2026-10-14 is untouched, so prior
comparability is preserved; the new rule-router confidence extraction only affects questions containing an explicit confidence
value and its effect on that file was not re-measured) and `benchmark_latency.py` (its new memory field has not been exercised).

## Line endings and the commit diff (final review)

Several of my scripted edits had converted LF files to CRLF, which would have produced whole-file diffs for one-line changes (1478
insertions / 1073 deletions). Detected with `git ls-files --eol`; restored each file's original style (the repository mixes 87 LF and 61 CRLF
files), leaving 556 insertions / 151 deletions. The ten files that were only reformatted were proven unchanged by comparing their syntax trees
with `HEAD` (all identical). `backend/app/db/models.py` was mixed-ending in `HEAD`; ruff only accepts it normalised, so it carries a
line-ending-only change (no content difference).

## Database migration checks

| Check | Result |
|---|---|
| Fresh database gets all 7 tables and `schema_info.version = 1` | pass (`test_migrate.py`) |
| Upgrade is idempotent | pass |
| Existing unversioned database adopted with data intact | pass |
| Missing column added, backup created, data preserved, backup lacks the column | pass (column dropped in the test to simulate an older database) |
| New NOT NULL column without default refused, file byte-identical, no backup created | pass |
| Database from a newer app refused | pass |
| **Copy of the real `data/satquery.db`** (16 images, 3 sessions, 4 turns, 4 tool runs, 80 overlays) | adopted at version 1, row counts identical before/after, second run changes nothing |
| Real database at app start-up via `dev.ps1` | log: `database schema upgraded version_before=None version_after=1 adopted_existing_database=True columns_added=[]`; a pre-change copy is at `%TEMP%\claude\satquery.db.before-phase9b` |

Not tested: column type changes, renames, drops (the module does not detect them), an interrupted upgrade, rollback beyond restoring the `.bak-*` file.

## Execution timeout checks (`test_cancel.py`, 9 tests, plus the evaluation timeout section and a real chat turn)

Cooperative job stopped after timeout and its slot freed; 8 consecutive timeouts did not exhaust 2 slots; two uninterruptible jobs hold both slots, a third is rejected as "busy" after the short wait without starting a thread, capacity returns when they finish; concurrency never exceeded the slot count (8 threads, 2 slots); `cancel_all` stops running jobs; through the real executor a tiled-style tool reading real raster windows is told to stop and the next request succeeds; "busy" is reported when slots are exhausted. A real chat turn on the harbour sample (YOLO11-OBB through the bounded runner) succeeded (172 detections in 8.3 s).

## Startup and demo commands

| Command | Result |
|---|---|
| `scripts\prepare_demo.ps1 --status` | works; shows 1 of 7 required files present (harbour) |
| `scripts\dev.ps1` | backend up on 8000 (`/health` ok); frontend up at **http://localhost:5173** (200). `http://127.0.0.1:5173` does **not** answer because Vite binds the IPv6 loopback; the docs now say to use `localhost`. |
| `/api/models/status` | about 2.6 s before, about 0.55 s after the Ollama URL fix |
| `scripts\dev.ps1 -Demo`, `scripts\setup.ps1`, `Makefile` targets | **not run** |
| `uvicorn --reload` restart after a source change | the backend stopped and did not come back when `dev.ps1` was started as a hidden background process; not reproduced running uvicorn directly; not tested in a normal terminal |

## Live end-to-end run against the real stack (API level, not browser)

First pass and repeated in the second pass (with the bounded executor): `POST /api/samples/harbour/open`, then `POST /api/chat`
"How many ships are in the harbour?": LLM router (about 49 to 54 s, cold), `detect_objects` 8 to 10 s, "172 ship", LLM composer, numbers grounded,
session saved, PDF report 200 `application/pdf` 1.37 MB (content not visually inspected). The count 172 was **not compared with a
human count**. In the second run the composer worded the average confidence 0.762 as "0.762 or higher": a numeric-guard blind spot, listed in the audit.

## Security and error probes (first pass, code paths unchanged since except where noted)

| Probe | Result |
|---|---|
| Junk bytes as `.tif` | 415 `unsupported_image`; message names only the error class, no path |
| `.exe` upload | 415 |
| Filename `../../../evil.jpg` | stored as `data/uploads/<id>/evil.jpg` only |
| `GET /api/evaluation/charts/..%2f..%2fsatquery.db` | 404 |
| `GET /api/overlays/../../etc/passwd` | 404 |
| `Origin: http://evil.com` | no `Access-Control-Allow-Origin` |
| Whitespace-only question | 422 |
| Exception inside the chat pipeline (unit test) | SSE `error` carries only the exception class name |
| Image above `max_image_pixels` (unit test) | rejected with a megapixel message |

## Dependency and model integrity

* **Dependency audit: not run.** No scanner is installed (`pip-audit`, `safety`, `osv-scanner`, `trivy`, `bandit` all absent). Installing one and running it sends the dependency names and versions to external services (PyPI/OSV; `npm audit` sends the lockfile to the npm registry), which conflicts with the offline-first rule, so I did not do it without your approval. To run it later:
  ```powershell
  .venv\Scripts\python -m pip install pip-audit
  .venv\Scripts\python -m pip_audit            # audits the installed environment
  cd frontend; npm audit --omit=dev
  ```
* **Model integrity:** Hugging Face revisions can now be pinned (`SATQUERY_FLORENCE_REVISION`, `SATQUERY_SEGFORMER_REVISION`), and `python -m app.scripts.verify_models` lists/records/compares SHA-256 of weight files and cached revisions. Current state: `models/yolo11n-obb.pt` (5,795,654 bytes, sha256 starts `b62898ebf38940ca`), **no manifest recorded yet** (I did not run `--write` so as not to create state you did not ask for). No hashes were invented; the values are observed locally.

## Browser validation: NOT DONE

`tabs_context_mcp` returned "Browser extension is not connected" and `list_connected_browsers` returned `[]`, in both sessions. No Playwright or other automation is installed in the project. The UI is therefore **not validated**: no console log, network log, layout, overlay alignment, responsive or interaction evidence exists. Use [BROWSER_TEST_CHECKLIST.md](BROWSER_TEST_CHECKLIST.md) and fill in its result table.

## Per-tool validation summary

| Tool | Validated by | Findings |
|---|---|---|
| `describe_scene` | pipeline evaluation (real Florence-2, schema valid), tests with a fake runner | runs on CPU; 22.6 s in the saved evaluation run (includes lazy model load); caption quality not measured |
| `answer_visual_question` | same; empty question rejected with a clear error | pretrained model cannot answer questions; returns a flagged caption |
| `detect_objects` | live runs + tests | works; accuracy against ground truth unmeasured |
| `segment_land_cover` | pipeline evaluation (real SegFormer), tests; SAR input rejected | ADE20K-to-LoveDA mapping is rough and flagged |
| `spectral_index` | synthetic raster with known layout (areas exact), RGB and unknown-index rejection | assumed band names now disclosed |
| `detect_change` | synthetic pair, co-registration checks, missing and non-overlapping second image rejected | same disclosure |
| `map_flood_sar` | synthetic SAR (with and without pre-flood), RGB and Sentinel-2 rejected | needs a VV band; same disclosure |

Geospatial: rotated grid, south-up, projection-skewed 110 km tile, missing CRS and plain PNG cases are tested (`test_audit_fixes.py`).

## Environment limitations that affect confidence

* No GPU: the `gpu` profile is untested here. Windows only: the Makefile/Linux path was not executed.
* Models other than `yolo11n-obb.pt` come from the Hugging Face cache; the app does not verify their checksums beyond what `huggingface_hub` does.
* Real Sentinel downloads, a 24 h scheduler observation, training notebooks and the 200-query router evaluation were not run.
