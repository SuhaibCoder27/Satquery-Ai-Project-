# India change-detection dataset: specification

Status: **specification and tooling only. No Indian sample has been acquired, labelled or invented.** `data/india_change/`
is empty; `python evaluation/scripts/india_change.py status` reports the gap. Evaluation numbers on real Indian imagery
therefore do not exist yet (see `docs/INDIA_EVALUATION.md`).

## 1. Purpose and what a result will mean
Measure how well the existing change tools (`detect_change`, `map_flood_sar`, unchanged and with no fine-tuned weights)
find change on a **small, hand-selected set of real Indian pairs**, against reference masks that this project did not
produce. Scores are descriptive of those pairs. They are not a general accuracy claim for India, and they are never
mixed with the synthetic study in `evaluation/results/change_synthetic.json`.

## 2. Categories and tools
| Category | ID prefix | Sensor | Tool and measure (fixed in the protocol) | Reference mask means |
|---|---|---|---|---|
| urban_expansion | `IN-URB-nnn` | Sentinel-2 L2A | `detect_change`, NDBI | pixels newly built up between the dates |
| vegetation_change | `IN-VEG-nnn` | Sentinel-2 L2A | `detect_change`, NDVI | pixels where vegetation was gained or lost |
| water_change | `IN-WAT-nnn` | Sentinel-2 L2A | `detect_change`, NDWI | pixels where open water appeared or disappeared |
| flood | `IN-FLD-nnn` | Sentinel-1 RTC (VV) | `map_flood_sar` on the after image | pixels under water (flood plus permanent water) in the after image |

For the first three, the reference is "pixels that changed" and the score compares it with every changed pixel the tool
paints (increase and decrease together). For flood the reference is the water extent, because the tool's mask without a
pre-flood image cannot separate permanent water. Both definitions are stated in each result file.

## 3. Directory structure
```
data/india_change/
  README.md                    tracked
  manifest.jsonl               tracked: one record per pair (hashes and provenance, no imagery)
  pairs/<ID>/                  git-ignored (imagery and labels keep their own licences)
    before.tif  after.tif      georeferenced GeoTIFFs; reference is defined on the AFTER grid
    reference.tif              uint8: 0 no change, 1 change, 255 unlabelled
    reference_template.tif     blank (all 255) grid made by `scaffold`, to be painted
    draft_record.json          made by `scaffold`; every human-only field is null
evaluation/results/
  india_change_status.json     counts and gap
  india_change_tuning.json     dev-only threshold trials
  india_change_protocol.json   the frozen protocol (written before held-out scoring)
  india_change_dev.json  india_change_heldout.json    scores
```

## 4. Manifest record (one JSON object per line)
Every field is required; use the string `"unknown"` when a limitation is genuinely not known, never leave it out.

| Field | Content |
|---|---|
| `id`, `category`, `split` | stable id (`IN-URB-001`); category; `dev` or `heldout` |
| `control` | `true` only for a deliberate no-change control (its reference may be empty) |
| `synthetic` | must be `false`; synthetic samples are rejected as real data |
| `region` | `state`, `place` (**city or district level only**), `bbox_wgs84` `[west, south, east, north]` |
| `sensor` | `sentinel-2` or `sentinel-1` |
| `before`, `after` | `path`, `date` (ISO), `product_id`, `sha256` |
| `reference` | `path`, `sha256`, `kind` (`human_annotation` or `published_dataset`), `source`, `annotators`, `protocol`, `labelled_on`; optional `second_annotator_path` and `agreement` |
| `imagery_licence`, `attribution`, `reference_licence` | licence text and the attribution string required by it |
| `preprocessing` | `level` (e.g. L2A), `bands`, `resampling`, `coregistration` |
| `limitations` | `cloud_before_pct`, `cloud_after_pct`, `shadows`, `registration`, `seasonal` |

CRS, pixel size and footprint are **read from the rasters** by the validator (not typed), and recorded in each result row.

## 5. Validation rules (`india_change.py validate`)
Id pattern and prefix match the category; ids unique; split and sensor in the allowed sets; `synthetic` false;
reference kind is a human annotation or a published dataset (a mask produced by this project's tools is rejected);
annotators named for human labels; dates ISO with before earlier than after (a different-season warning above 45 days);
bbox inside India's bounding box and intersecting the image; both dates' images georeferenced, located in India, and
comparable (`check_compatibility`); sha256 of every file equal to the manifest (so a changed file is noticed); the
reference has one band, the after image's grid, only values 0/1/255, at least one changed pixel unless `control`; a
warning when under 90 % of the reference is labelled.
**Leakage:** no file may appear in both splits, and no dev footprint may overlap a held-out footprint.

## 6. Provenance and licences (what is verified, what is not)
| Item | Status |
|---|---|
| Sentinel-1 / Sentinel-2 imagery | **Verified.** Copernicus Sentinel data licence: free, full and open; attribution "Copernicus Sentinel data [year]" is required when redistributing; no warranty. Source: <https://ecds.ecmwf.int/licences/ec-sentinel> |
| OSCD (Sentinel-2 urban change, 24 pairs) | Change maps reported as **CC BY-NC-SA** (non-commercial, share-alike) on <https://ieee-dataport.org/open-access/oscd-onera-satellite-change-detection>. **Which cities it contains, and whether any is in India, is UNVERIFIED** (check the paper, arXiv 1810.08468). |
| Sen1Floods11 (flood extents; 446 hand-labelled chips, about 14 GB in total) | <https://github.com/cloudtostreet/Sen1Floods11>. **Licence UNVERIFIED and whether it contains Indian events UNVERIFIED** (check its LICENSE file and metadata GeoJSON). It is also the training set of notebook 05, so any fine-tuned flood model has seen it: do not use it as held-out data for a model trained on it. |
| Copernicus EMS rapid-mapping flood extents | Not checked. Verify licence and the existence of a suitable Indian activation before use. |
| ESA WorldCover / Dynamic World | **Not accepted as change truth.** Differences between two land-cover products mix real change with classification error; they can be context, not labels. |
| Google Earth / commercial basemaps | Do not use to create distributed labels unless their terms allow it (not verified here). |

The team's own annotations are a legitimate reference when produced under the protocol below and recorded as such.

## 7. Labelling protocol (human annotation)
1. Annotators label **change polygons** in QGIS (free) on the after image's grid, using both Sentinel-2 dates (and, where
   its terms permit, other imagery the team may lawfully use), then export GeoJSON. `india_change.py rasterize` burns it onto the
   grid, with an optional "labelled area" polygon so unreviewed parts are 255, not 0.
2. **No pre-labelling from this project's tools** (anchoring bias). Annotators do not see tool output for held-out pairs.
3. Held-out pairs are labelled before any tool is run on them.
4. At least 4 pairs get a second, independent annotator; `annotator_agreement` (IoU and Cohen's kappa) is reported as the
   practical ceiling for any model.
5. Record annotators, date and protocol version in the manifest. The protocol version string is bumped when the rules change.

## 8. Splits and the pre-registration workflow
* `dev` pairs may be used freely, including to tune a threshold (`tune`: dev only, it never opens a held-out file).
* `heldout` pairs are scored once the protocol is **frozen** (`freeze`). The protocol file stores the per-category tool,
  measure and threshold, the dev and held-out ids, a digest of the held-out images and labels, and a digest of the
  tool and evaluation code. `evaluate --split heldout` refuses to run if any of these differ from disk, and records
  `run_index`, so repeated looks are visible. Changing a held-out label after seeing a score voids the result and requires
  a new freeze.
* Dev and held-out pairs must not share a footprint, so different dates of the same place cannot sit on both sides.

## 9. Minimum design
Minimum to *report* (design choices, not statistical guarantees): **3 held-out pairs per reported category and 10 held-out
pairs in total**, plus at least 1 dev pair per category. The smallest dataset meeting this is 12 held-out + 4 dev = **16 pairs**
(about 2 x 2 km windows, 200 x 200 pixels at 10 m). Below the minimum the report says "not reportable" per category.
With few samples the 95 % bootstrap interval of the mean per-sample F1 (resampling samples) is wide and is only given from 5 samples.

## 10. What is measured
Per sample, per category and overall: precision, recall, F1, IoU (pooled over pixels and averaged over samples, undefined
ratios reported as null), false-positive and false-negative area in hectares, the tool's valid-pixel coverage, labelled
fraction, tool latency, failures (counted, never dropped), and counts grouped by sensor, pixel size and CRS.
Pixels the tool had no valid data for count as "no change". The tools apply no cloud or shadow mask.

## 11. Acquisition: what is needed from you (nothing has been downloaded)
1. **Approval to fetch** candidate Sentinel-2 / Sentinel-1 windows through the existing Live data module (internet, free STAC
   catalogues; a 2 km box took about 20 s in the Phase 8 manual check). The places and dates must be chosen by the team
   from public records (for example a cited flood event) so no event or date is invented.
2. Selection criteria: city or district level places only (no defence or sensitive installations); in-box cloud under
   about 10 % in both images (the Live module reports it); dates within about 45 days of the same season except flood;
   at least a year apart for urban change; a pre- and post-flood Sentinel-1 pair for flood.
3. **Who annotates** and with what tool (QGIS), and time for the double-annotated subset.
4. For published references, a **licence check** by you of Sen1Floods11 and OSCD (and whether they contain Indian scenes) before anything is downloaded.

## 12. Reproducing
```
python evaluation/scripts/india_change.py scaffold --id IN-URB-001 --category urban_expansion --split dev \
   --before b.tif --after a.tif --before-date 2023-02-01 --after-date 2024-02-01 --sensor sentinel-2 --state <State> --place <City>
python evaluation/scripts/india_change.py rasterize --geojson changes.geojson --like data/india_change/pairs/IN-URB-001/after.tif --out .../reference.tif
# fill draft_record.json, append it to manifest.jsonl
python evaluation/scripts/india_change.py validate
python evaluation/scripts/india_change.py tune                 # dev only (optional)
python evaluation/scripts/india_change.py freeze [--settings s.json --tuned]
python evaluation/scripts/india_change.py evaluate --split heldout
```
