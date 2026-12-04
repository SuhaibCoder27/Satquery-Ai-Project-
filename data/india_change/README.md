# India change-detection dataset (empty)

Real Indian satellite pairs with reference change masks go here. **No sample is present yet**: nothing in this folder
has been downloaded, labelled or invented. The specification, rules and workflow are in `docs/INDIA_DATASET.md`.

```
data/india_change/
  README.md            this file (tracked)
  manifest.jsonl       one JSON record per pair, written once a pair is complete (tracked: it holds hashes, not imagery)
  pairs/<ID>/          before.tif, after.tif, reference.tif, notes (git-ignored: imagery and labels follow their own licences)
```

Check the state at any time with `python evaluation/scripts/india_change.py status` and `... validate`.
