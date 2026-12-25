# outputs/

Everything the web application reads. Written by the pipeline, never by hand.

## What is in here

The numbers and the per-run records come from a **real run** of the whole pipeline on
nuScenes v1.0-mini, produced by the team's Task 1-4 modules and converted by
`scripts/convert_outputs.py`. `index.json` lists 40 runs (10 scenes x 4 primary cameras),
1616 frames, every one stamped `provenance: real`, with no stub stages.

```
outputs/
├── index.json                     the 40 runs the app can open
├── metrics.csv                    Task 4 metrics: 34 rows (dev/test x group x model)
├── ablations/                     the real ablation and breakdown tables
├── masks/                         segmentation masks (not committed, several MB)
└── <scene>/<camera>/
    ├── view.json                  per frame: detections, tracks, masks, ground truth
    ├── tracks.json                TrackedTarget per frame (the app's main input)
    ├── warnings.json              WarningDecision per frame
    ├── overlay_frames/NNN.jpg     annotated camera frames (not committed, ~250 KB each)
    ├── bev/NNN.png                bird's-eye view (not committed)
    └── scene3d.*                  the 3D export (not committed)
```

Committed: `index.json`, `metrics.csv`, `ablations/*.csv`, and the three JSON files of every
run - they are what the pages need and they are small. Not committed: the per-frame images,
the masks and the rendered 3D files. They are regenerated, they are large, and the
`.gitignore` in this repository excludes them on purpose.

## Regenerating

The real pipeline is one command, but it needs the nuScenes mini dataset and the detector
weights:

```bash
python scripts/run_all.py          # Task 1 -> oracle -> Task 3 -> Task 4 -> convert_outputs
```

The fixture demo path is separate and writes a stamped `provenance: fixture` run:

```bash
python scripts/run_pipeline.py --synthetic --frames 12
```

**Do not run `scripts/run_pipeline.py` against this folder**: it would overwrite
`index.json` and `metrics.csv` with a fixture run. Use `--synthetic`, which writes below
`outputs/synthetic_runs/`.

## Known gaps in these numbers

* **TTC has no samples.** `ttc_samples` is 0 in all 34 rows, `ttc_mae_s` and
  `ttc_lt3_recall` are empty, and in the inspected run 93 of 97 targets carry
  `ttc_sec = null`. The zone is not confirmed for most targets, so the TTC condition is
  never met. This is a real result, not a formatting problem: the third output has no
  measurement behind it yet.
* **No CRITICAL frame exists in the ground truth**, so the warning model's top state is
  never exercised; the warning numbers describe the other three states.
* `metrics.csv` follows Task 4's own header, not the frozen `METRICS_COLUMNS` order in
  `scripts/run_pipeline.py`. The two share only four columns. Page 4 reads by name, so it
  works, but a report must not present the two as the same table.
* `docs/RESULTS_AR.md` holds older numbers from a previous Task 3 version and says so
  itself. Quote `metrics.csv`, not that file.
