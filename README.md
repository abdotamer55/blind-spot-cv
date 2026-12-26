## التشغيل على الداتا الحقيقية

```bash
pip install -r requirements.txt
python scripts/run_all.py --shared <project folder> --raw <nuScenes mini>
streamlit run app/app.py
```

مين عمل إيه: [TEAM.md](TEAM.md). الموديل المتدرّب (`models/yolov8n_seg_truck.pt`) ونتايج `outputs/` النصية جوه الريبو. الداتا (`nuScenes`) وصور الـ frames مش جوه الريبو: كل واحد ينزّل `v1.0-mini` من nuscenes.org ويحطها في `data/nuscenes_local/`. بعد ما تجيب النتايج تقدر ترسم صور `bird's-eye` بـ `python scripts/render_bev.py`. الجزء اللي تحت هو `README` بتاع تاسك 5.

---

# blind-spot-cv

Vision-only blind-spot monitoring for a heavy truck, built on public driving data
(nuScenes v1.0-mini). From the four side and rear-quarter cameras the system estimates where
surrounding vehicles are in a common **Virtual Truck Frame**, decides whether they sit in the
truck's blind-spot zones, estimates relative speed and time-to-collision, produces a
stabilized warning level, and shows all of it in a 3D scene and a five-page web application.

Computer Vision course project, five-member team. Schema **2.0** (frozen).

> **State of this repository.** All five lanes are here. The Task 1-4 modules, scripts and
> tests were imported from the team's integrated copy, so detection, geometry, tracking and
> the warning model are the real implementations and `outputs/` holds a real run (40 runs,
> `provenance: real`). The fine-tuned detector weights are included. The dataset
> (`data/`, gitignored) is not. Pages 1 and 2 need the adapted dataset; pages 3, 4 and 5 work from
> `outputs/`. See [What is real and what is missing](#7-what-is-real-and-what-is-missing).

---

## 1. What the system produces

Five outputs, each with a defined contract in `src/schemas.py`:

| # | Output | Meaning |
|---|--------|---------|
| 1 | Truck-frame position `(X, Y, Z)` | Origin on the road under the rear axle, `+X` forward, `+Y` left, `+Z` up. Ground contact assumed at `Z = 0`. |
| 2 | Blind-spot zone membership | Left / right polygon overlap, scored only on the part of each polygon the cameras can actually see. |
| 3 | Relative speed and TTC | Kalman-smoothed relative velocity; lateral and longitudinal TTC combined into a risk TTC clamped to 0.5-10 s, with a stated reason whenever it is undefined. |
| 4 | Warning state | `CLEAR` / `MONITOR` / `WARNING` / `CRITICAL` from a Markov (HMM) model, compared with a plain rule-based state machine. |
| 5 | 3D scene and web application | Open3D scene (truck, zones, vehicle boxes, trails) and a Streamlit app that reads precomputed outputs only. |

Virtual truck envelope: **10.0 × 2.55 × 3.8 m**. Blind-spot polygons: `X ∈ [-6, +4] m`,
`|Y| ∈ [1.3, 4.8] m` (`configs/system_config.yaml`).

## 2. Architecture

```
adapt_dataset.py ──► detector_tracker.py ──► morphology_geometry.py ──► detector_tracker.py ──► warning_model.py
 (M1, AdaptedFrame)      (M3, Detection)          (M2, MorphGeometryOutput)      (M3, TrackedTarget)     (M4, WarningDecision)
                                                                                                        │
                                                                                          scene_3d_open3d.py (M5)
                                                                                                        │
                                                                          outputs/  ──►  Streamlit app (five pages)
```

Every stage hands over a dataclass from `src/schemas.py`, and every stage writes files under
`outputs/`, so a page never calls a model and the demo needs no GPU and no dataset.

```
blind-spot-cv/
├── README.md
├── CONTRIBUTING.md                branch and pull-request rules
├── requirements.txt
├── configs/
│   └── system_config.yaml         frozen: truck envelope, polygons, thresholds, splits
├── data/
│   ├── raw/                       gitignored: nuScenes downloads
│   └── adapted/                   gitignored: AdaptedFrame records, calibration, split manifest
├── fixtures/                      frozen mock fixtures, one per schema
├── src/
│   ├── schemas.py                 frozen data contracts (schema 2.0)
│   ├── app_io.py                  M5  ← shared app state: loaders, sidebar, frame merge
│   ├── adapt_dataset.py           M1
│   ├── baseline_keypoints.py      M1
│   ├── morphology_geometry.py     M2
│   ├── detector_tracker.py        M3
│   ├── warning_model.py           M4
│   └── scene_3d_open3d.py         M5  ← implemented here
├── scripts/
│   ├── run_pipeline.py            M5  ← implemented here (stub stages until M1-M4 land)
│   ├── run_oracle_experiment.py   M1
│   └── evaluate_baselines.py      M3 / M4
├── app/
│   ├── app.py                     M5  ← implemented here: shell, sidebar, cached loaders
│   └── pages/
│       ├── 1_Data_Explorer.py        M1  (placeholder here)
│       ├── 2_Geometry_BEV.py         M2  (placeholder here)
│       ├── 3_Detection_Tracking.py   M3  (placeholder here)
│       ├── 4_Warning_Evaluation.py   M4  (placeholder here)
│       └── 5_Scene_3D.py             M5  ← implemented here
├── tests/
└── outputs/                       generated, gitignored except its README
```

## 3. Frozen contracts

**`src/schemas.py`** (schema 2.0) is the interface between members and is copied here
**verbatim** from the team's frozen `code/` folder, together with **`configs/system_config.yaml`**
and the **`fixtures/`**. Do not edit them: a change needs the agreement of all five members
and is announced in the team channel.

Records: `AdaptedFrame`, `GTObject`, `Detection`, `MorphGeometryOutput`, `TrackedTarget`,
`WarningDecision`, `Box3D`. Every record has `to_dict()` and every fixture is a JSON copy of
one.

**Output layout** (read by the web app):

```
outputs/
├── index.json                     runs the app can open
├── metrics.csv                    per scene / range bin / condition (Member 4)
├── ablations/a1..a6*.csv          ablation tables (Members 1-4)
└── <scene>/<camera>/
    ├── overlay_frames/NNN.jpg     annotated camera frames
    ├── bev/NNN.png                bird's-eye view per frame
    ├── tracks.json                TrackedTarget per frame (Member 3)
    ├── warnings.json              WarningDecision per frame (Member 4)
    ├── scene3d.html               interactive 3D scene, whole sequence (Member 5)
    ├── scene3d_last_frame.ply     geometry export, no display needed (Member 5)
    └── scene3d.mp4                rendered 3D video (Member 5)
```

## 4. Install and run

Python 3.10+. Tested on Linux with Python 3.10 and Streamlit 1.65.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Run the pipeline** (writes the whole `outputs/` layout for one scene and camera):

```bash
python scripts/run_pipeline.py                       # fixture defaults: 12 frames, MP4 + HTML
python scripts/run_pipeline.py --frames 24 --fps 10  # longer demo sequence
python scripts/run_pipeline.py --scene scene-0916 --camera CAM_FRONT_RIGHT
python scripts/run_pipeline.py --no-video            # skip the MP4 (fastest)
python scripts/run_pipeline.py --synthetic           # write below outputs/synthetic_runs/
```

**Run the web application:**

```bash
streamlit run app/app.py
```

The app opens on the shell page; the five pages are in the sidebar. A single page also runs
on its own while you are developing it:

```bash
streamlit run app/pages/5_Scene_3D.py
```

The app reads `outputs/` by default. Point it elsewhere with the `CV2_OUTPUTS_DIR`
environment variable or with the "Outputs folder" field in the sidebar - no path is hard-coded.

**Tests:**

```bash
pytest -q
```

## 5. The five pages

| Page | Owner | Content |
|------|-------|---------|
| 1 · Data Explorer | Member 1 | Scene/camera browser, dev/test split, ground truth on the image and in the BEV, event counts, coordinate sanity view |
| 2 · Geometry & BEV | Member 2 | BEV with truck, polygons, camera visibility and footprints; raw vs refined masks |
| 3 · Detection & Tracking | Member 3 | Masks and track ids, raw vs Kalman trajectories and speeds, keypoint baseline |
| 4 · Warning & Evaluation | Member 4 | Warning timeline (ground truth vs rule FSM vs Markov), TTC curve, metric tables, ablations |
| 5 · Scene 3D | Member 5 | Interactive 3D view and the rendered Open3D video, synchronized with the frame slider |

Pages 1-4 are **placeholders** in this repository: they run, they use the shared sidebar and
loaders, they show what exists in `outputs/`, and they say whose page it is. Each owner
replaces their own file; nothing else has to change.

## 6. Member 5's part (implemented here)

* **`src/scene_3d_open3d.py`** - `build_scene(frame_state)` turns one frame record into a
  renderer-independent `SceneState` (truck envelope + body + cab, blind-spot polygons, target
  boxes coloured by warning state, trails, ground grid, axes). Renders with
  `Open3D OffscreenRenderer` to PNG (`render_png`, matplotlib fallback when Open3D cannot start
  a renderer), exports geometry as ASCII PLY (`export_ply`), exports an interactive Plotly
  figure (`plotly_figure`) and a whole-sequence HTML with slider and play button
  (`export_plotly_html`), and stitches frames into an MP4 with OpenCV (`render_video`).
* **`scripts/run_pipeline.py`** - the end-to-end runner: stages, CLI (`--scene`, `--camera`,
  `--frames`, `--fps`, `--no-video`, `--no-html`, `--out-dir`, `--synthetic`), the `outputs/`
  layout, `index.json`, and the provenance stamp on every artifact.
* **`app/app.py`** - the Streamlit shell: `st.navigation` over the six entries (Overview plus
  the five pages), so the sidebar reads like a product and not like a folder listing.
* **`src/app_io.py`** - the shared state every page imports: the `st.cache_data` loaders, the
  scene/camera/frame sidebar kept in `st.session_state`, the page directory and the frame
  merge. It lives in `src/` on purpose: when Streamlit runs `app/app.py` the module name
  `app` belongs to that running script, so a page could not import `app.app`.
* **`app/pages/5_Scene_3D.py`** - Page 5: the Plotly 3D view synchronized with the frame
  slider, the per-frame readout and vehicle table, the warning timeline and the rendered MP4.
* **Repository scaffolding** - `README.md`, `CONTRIBUTING.md`, `requirements.txt`,
  `.gitignore`, `tests/`.

## 7. What is real and what is missing

| Piece | State |
|-------|-------|
| Repository layout, schemas, config, fixtures | Real (the team's frozen contracts, copied verbatim) |
| Task 1 - data adaptation, ground truth, splits, keypoint baseline, oracle | Real: `src/adapt_dataset.py`, `splits.py`, `scenarios.py`, `oracle.py`, `baseline_keypoints.py` and the rest |
| Task 2 - morphology, geometry, zones | Real: `src/morphology_geometry.py`, `zones.py`, `truck_frame.py` |
| Task 3 - detection, tracking, Kalman | Real: `src/detector_tracker.py`, `tracking.py` |
| Task 4 - TTC, Markov warning model, metrics | Real: `src/warning_model.py` |
| Task 5 - runner, 3D scene, shell, Page 5 | Real: `scripts/run_pipeline.py`, `src/scene_3d_open3d.py`, `app/app.py`, Page 5 |
| `outputs/` | A real run: 40 runs (10 scenes x 4 cameras), 1616 frames, `provenance: real` |
| Pages 1-4 | Real pages, imported from the team copy, with a clear message when their data is absent |
| `models/yolov8n_seg_truck.pt` | Included: the fine-tuned detector used for the results in `outputs/` |
| `data/adapted/nuscenes_mini/` | **Not in the repository**: nuScenes needs a free academic registration and is never committed. Pages 1 and 2 need it; `python scripts/adapt_nuscenes.py` builds it |
| `outputs/*/overlay_frames/`, `masks/`, `bev/`, `scene3d.*` | Not committed: heavy per-frame media. Regenerated by the pipeline; `outputs/README.md` says how |
| TTC measurement | **Weak evidence**: the TTC metrics rest on very few samples (`ttc_samples` in `outputs/metrics.csv` is at most 2) |

Two pipeline entry points, and they do not overlap:

```bash
python scripts/run_all.py        # the real pipeline: Task 1 -> oracle -> Task 3 -> Task 4 -> outputs/
python scripts/run_pipeline.py --synthetic   # the fixture demo, stamped provenance: fixture
```

Never point `run_pipeline.py` at `outputs/`: it would overwrite the real `index.json` and
`metrics.csv`. Use `--synthetic`, which writes below `outputs/synthetic_runs/`.

## 8. Limitations (from the blueprint, and they apply to any number reported here)

* **Monocular scale and a flat-ground assumption.** One camera plus a known mounting height
  and a locally flat road: pitch or bumps shift the projected ground point. Quantified by the
  pitch/height sensitivity analysis (A6).
* **Virtual truck cab.** The dataset is recorded from passenger cars and sensor rigs, not from
  a semi-truck cab. The chassis and the zones are simulated around the ego/camera frame.
* **Visibility and truncation.** The area directly beside the vehicle is where monocular
  detection is weakest. Only the camera-visible part of each zone is scored, and truncated
  detections are reported separately.
* **Box jitter.** Pixel-level detector noise enters frame-to-frame speed unless it is smoothed
  temporally; the Kalman filter exists for that and the ablation A1 measures it.
* **Weather and night.** Low contrast, glare and occlusion reduce detector recall and mask
  quality; night and rain are reported separately.
* **Small evaluation set.** nuScenes mini has 10 scenes of about 20 s with annotations at 2 Hz,
  so blind-spot events are few. Results are per scene with instance counts, and **no claim of
  statistical significance is made anywhere**.
* **Rule-defined warning labels.** No public dataset labels warning levels; the ground truth is
  defined by transparent rules, so warning metrics measure agreement with those rules.
* **No ready-made model.** Models from Hugging Face are prohibited. A pre-trained model may
  only be used when it is fine-tuned or customised on the `dev` scenes, never on `test`.

## 9. Credits

`src/schemas.py`, `configs/system_config.yaml` and everything in `fixtures/` are the team's
frozen contracts (schema 2.0), copied here unmodified so the interfaces match. The project
plan is `Blind_Spot_CV_Project_Blueprint_v3.docx`. The truck envelope, the blind-spot
polygons, the TTC definitions and the warning-state rules are the team's, not this
repository's.
