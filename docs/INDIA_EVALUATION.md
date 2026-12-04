# India change evaluation: report

Date of this report: 2026-10-24. Companion to `docs/INDIA_DATASET.md`.

## Result in one sentence
**No real Indian result exists.** The dataset is empty, so no precision, recall, F1 or IoU on Indian imagery has been
measured, and none is claimed. What was built and measured is the machinery that will produce those numbers defensibly.

## Real Indian satellite results
| Item | Value |
|---|---|
| Pairs in `data/india_change/manifest.jsonl` | **0** |
| Held-out pairs (needed: 3 per category, 10 in total) | **0** (urban 0, vegetation 0, water 0, flood 0) |
| Precision / recall / F1 / IoU | **not measured** |
| `evaluate --split heldout` | exits 2: "No samples ... no accuracy can be reported"; writes no results file |

Measured by running the command line on the empty dataset (`evaluation/results/india_change_status.json` holds the output).

## What was measured: the evaluation machinery (synthetic fixtures, not Indian data)
These are properties of the code, checked in `backend/tests/test_india_change.py` (44 tests, all passing) on generated
rasters whose records are marked `synthetic: true` and are only accepted by the test-only `allow_synthetic` switch.
They show the checks work; they say nothing about accuracy on real imagery.

* Metric arithmetic is checked against hand-computed confusion counts: pooled and per-sample scores, undefined ratios kept as null, annotator IoU and kappa (a hand-checked kappa of 0.3), failed samples counted and listed.
* A known change is recovered exactly (900 changed pixels, 0.00 ha false positives and false negatives) and 50 deliberately unlabelled-by-the-tool pixels are reported as 0.5 ha of false negatives.
* Unlabelled reference pixels (255) are excluded from scoring.
* On the fixture, the tool's default threshold on the NDBI measure produced 183 false-alarm pixels (1.83 ha) from sensor-like noise, and a threshold of 0.4 removed them; the dev-only tuner finds 0.4. This is a property of the synthetic noise, noted because it is the kind of effect the dev split exists to calibrate.
* Safeguards enforced and tested: synthetic data and tool-made labels are rejected as real data; the rules in section 5 of the specification are tested except two warnings (different-season dates, under 90 % labelled), which are not; a file shared across splits, or a dev and held-out footprint that overlap, is rejected as leakage; tuning never opens a held-out file (the test deletes them); a held-out run is refused without a frozen protocol, and also after any change to the settings, the dev or held-out sample set, a held-out label or the evaluation code.
* `scaffold` copies and hashes a pair and leaves every human field null, so a draft cannot pass validation; `rasterize` burns polygons onto the after grid.
* Reportability gate: below 3 scored pairs in a category or 10 in total the category or the whole result is marked not reportable.

Earlier, separate synthetic results (`evaluation/results/change_synthetic.json`) remain labelled synthetic and are not
combined with anything above.

## Limitations that will apply to the first real results
Pixel-level scores at 10 m; no cloud or shadow mask in the tools; pixels without valid tool data count as "no change";
reference masks carry their own error (annotator agreement is the practical ceiling); the sample is small and hand-selected;
Sen1Floods11, if used, is the flood model's training data; licences of OSCD and Sen1Floods11 and their Indian coverage are unverified.

## What is needed to get real numbers
See section 11 of `docs/INDIA_DATASET.md`: approval to fetch Sentinel windows for team-chosen places and dates, annotators
(with a double-annotated subset), and your licence check of any published reference dataset. Not run: nothing was downloaded.
