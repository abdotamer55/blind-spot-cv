"""Generate notebooks 01, 02 and 03 from the cell definitions below.

    python scripts/build_notebooks.py

The notebooks run on Google Colab (real data) and, with CV2_USE_FIXTURE=1, on the synthetic fixture
(everything is then written below a synthetic_runs folder and stamped 'synthetic').
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "notebooks"

SETUP = '''import json
import os
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    os.environ.setdefault("CV2_PROJECT_ROOT", "/content/drive/MyDrive/CV2_Project")
sys.path.insert(0, str(Path(os.environ.get("CV2_PROJECT_ROOT", "CV2_Project")).resolve() / "code"))

from src.notebook_support import install_missing, setup, using_fixture
install_missing()
paths, CODE_DIR = setup()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from src.adapt_dataset import iter_frames, read_json, write_json
from src.config import load_config
from src.notebook_support import dataset_root

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
cfg = load_config(CODE_DIR / "configs" / "system_config.yaml")
ADAPTED = paths.adapted_nuscenes
FIGURES = paths.member1_outputs / "figures"
TABLES = paths.member1_outputs / "tables"
print("Project root:", paths.root)
print("Running on the synthetic fixture:" , using_fixture())'''

PROV = '''PROVENANCE = read_json(ADAPTED / "manifest.json")["provenance"]
print("Provenance of the adapted data:", PROVENANCE)
if PROVENANCE == "synthetic":
    print("These numbers come from a synthetic test fixture and say nothing about the real dataset.")'''


def md(t):
    return nbf.v4.new_markdown_cell(t.strip("\n"))


def code(t):
    return nbf.v4.new_code_cell(t.strip("\n"))


def save(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}}
    nbf.write(nb, OUT / name)


def nb01():
    c = [md("""
# Member 1 (schema v2): data adaptation, ground truth, scenario table and split

This notebook builds everything the other members start from. Compared with v1 it adds motion states, a two-part TTC
(lateral and longitudinal) with a reason when it is undefined, auxiliary cameras, cross-camera track continuity,
the scenario table (Step 0), a new dev/test split with a false-alarm subset and the range calibration of the contact-point
geometry. Every table carries a provenance column: `real` for the nuScenes data, `synthetic` for the test fixture.

Project policy: no ready-made Hugging Face models. A pre-trained detector may only be fine-tuned or customised on `dev`
scenes (never on `test`); that work belongs to the detector stage. The `AdaptedFrame` fields `split`, `bbox_2d`,
`class_name` and `visible_in_camera` support this directly.
"""),
         md("## 1. Setup"), code(SETUP),
         md("""
## 2. Dataset

Real run: the archive is downloaded once and stored on Drive. Fixture run: a small synthetic dataset is generated.
Outputs of v1 are moved to `archive_v1` before anything is written (they are marked `preliminary (superseded)`).
"""),
         code('''from src.archive import archive_v1_outputs
from src.nuscenes_tables import NuScenesTables
from src.pipeline import describe_outputs, run_adaptation

for moved in archive_v1_outputs(paths):
    print("Archived v1 outputs to", moved)
nusc_root = dataset_root(cfg, paths, CODE_DIR)
tables = NuScenesTables(nusc_root, cfg["dataset"]["version"])
print("Scenes found:", len(tables.scenes()))'''),
         md("""
## 3. Road height in the ego frame

The truck frame needs the road at z = 0. The height of the road in the dataset ego frame is estimated from the bottom
faces of annotated vehicles near the ego car.
"""),
         code('''from src.adapt_dataset import estimate_ground_offset
ground = estimate_ground_offset(tables, cfg)
print("Vehicles used: %d | median road height %.3f m | quartiles %.3f to %.3f m"
      % (ground["n"], ground["median_m"], ground["q25_m"], ground["q75_m"]))'''),
         md("""
## 4. Adaptation, scenario table, split v2, oracle calibration and tracking tables

`run_adaptation` runs in this order: ground-truth generation for the six cameras (four primary, two auxiliary) ->
scenario table -> split v2 -> split assignment -> oracle geometry and range reliability -> cross-camera tables.
A frozen split is never changed. Frozen artifacts (`split_manifest.json`, `range_reliability.*`,
`measurement_noise_model.json`) are only written from real data; on the fixture the code writes `*.synthetic` previews.
"""),
         code('''# True recomputes everything from the dataset. With False, existing outputs are reused and code changes
# since the last run (ground-truth rules, relative velocity, tracking) do not reach the files. The frozen split is kept either way.
FORCE_RECOMPUTE = True
summary = run_adaptation(tables, cfg, ADAPTED, force=FORCE_RECOMPUTE)
display(summary.drop(columns=["description"], errors="ignore"))'''),
         code(PROV),
         md("""
## 5. Scenario table (Step 0)

Counts are vehicle instances (track events), never records. Categories with fewer events than `scenarios.min_events`
are flagged as data gaps and cannot support a statistical statement. Numbers in reports must be read from these tables.
"""),
         code('''scen = pd.read_csv(ADAPTED / "tables" / "scenario_table.csv")
display(scen)
display(pd.read_csv(ADAPTED / "tables" / "scenario_matrix.csv"))
display(pd.read_csv(ADAPTED / "tables" / "moving_vehicles_per_scene.csv"))
from IPython.display import Image
display(Image(str(ADAPTED / "figures" / "scenario_heatmap.png")))'''),
         md("""
## 6. Split v2

The split is chosen by a deterministic search: maximise the minimum category coverage in both dev and test, night scenes
on both sides, no test scene with more than half of the test event frames, and a parked-dominant test scene that forms
the false-alarm subset (`fa_subset`). Constraints that cannot be met with the available scenes are reported as infeasible.
"""),
         code('''from src.splits import load_split
split = load_split(ADAPTED)
print("Provenance:", split["provenance"], "| method:", split["method"])
print("Dev :", ", ".join(split["dev"]))
print("Test:", ", ".join(split["test"]))
print("False-alarm subset (reported separately):", ", ".join(split["fa_subset"]) or "none")
print(json.dumps(split["constraints"], indent=2))
display(pd.DataFrame(split["coverage"]))'''),
         md("""
## 7. Motion state and TTC v2

`motion_state` comes from the dataset attributes (parked, stopped, moving) and from the world speed for classes without them.
`parked` and `stopped` stay separate everywhere. `risk_ttc_sec` is the smaller of the lateral and the longitudinal TTC,
not clamped; when it is undefined `ttc_na_reason` says why. Parked vehicles never exceed MONITOR in `warning_state`
(`warning_state_uncapped` keeps the stationary-vehicle view).
"""),
         code('''rows = []
for scene in read_json(ADAPTED / "manifest.json")["scenes"]:
    for cam in read_json(ADAPTED / "manifest.json")["cameras"]:
        for fr in iter_frames(ADAPTED, scene, cam):
            if fr["is_keyframe"]:
                for o in fr["gt_objects"]:
                    if o["visible_in_camera"]:
                        rows.append({"scene": scene, "motion_state": o["motion_state"], "state": o["warning_state"],
                                     "uncapped": o["warning_state_uncapped"], "reason": o["ttc_na_reason"] or "defined",
                                     "overlaps_body": o["overlaps_truck_body"]})
obj = pd.DataFrame(rows)
display(pd.crosstab(obj["motion_state"], obj["state"]))
display(pd.crosstab(obj["reason"], obj["motion_state"]))
print("Visible keyframe object records:", len(obj), "(records, not vehicles; see the scenario table for instances)")'''),
         md("""
## 8. Auxiliary cameras, coverage and track continuity

`CAM_FRONT` and `CAM_BACK` are exported with `camera_role = auxiliary`; they never count as blind-spot events.
`track_id` is the global instance token, so one vehicle keeps its identity across cameras.
"""),
         code('''display(pd.read_csv(ADAPTED / "tables" / "zone_coverage.csv").query("scene == scene.iloc[0]").head(20))
display(pd.read_csv(ADAPTED / "tables" / "object_coverage.csv").head(20))
display(pd.read_csv(ADAPTED / "tables" / "track_camera_handover.csv").head(15))
display(Image(str(ADAPTED / "figures" / "uncovered_zone_regions.png")))'''),
         md("""
## 9. Validation

The checks include schema conformity, motion-state and TTC consistency, the parked cap, no TTC for objects overlapping the
truck body, cross-camera position agreement (tolerance 0.05 m), split consistency, flips on dev only and sampled images.
"""),
         code('''from src.validation import print_report, validate_outputs
report = validate_outputs(ADAPTED, nusc_root, cfg)
print_report(report)
write_json(paths.member1_outputs / "logs" / "validation_report.json", report)
assert report["all_passed"], "Validation failed"'''),
         md("""
## 10. Visual check

The drawn 3D boxes must sit on the vehicles with the lower face on the road; vehicles on the left of the truck must be on
the left of the bird's-eye view. On the fixture the images are blank, so only the drawn boxes can be inspected.
"""),
         code('''import cv2
from src.viz import draw_frame_overlay, plot_bev
vis_all = read_json(ADAPTED / "visibility_masks.json")
manifest = read_json(ADAPTED / "manifest.json")
best = None
for scene in manifest["scenes"]:
    for cam in manifest["cameras"]:
        for fr in iter_frames(ADAPTED, scene, cam):
            score = sum(o["visible_in_camera"] for o in fr["gt_objects"])
            if fr["is_keyframe"] and (best is None or score > best[0]):
                best = (score, fr)
fr = best[1]
img = cv2.imread(str(nusc_root / fr["image_path"]))
fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [2.2, 1]})
axes[0].imshow(cv2.cvtColor(draw_frame_overlay(img, fr, cfg), cv2.COLOR_BGR2RGB))
axes[0].axis("off")
plot_bev(fr, cfg, vis_all[fr["scene"]][fr["camera"]], ax=axes[1])
fig.suptitle("%s %s [%s data]" % (fr["scene"], fr["camera"], PROVENANCE))
fig.savefig(FIGURES / "sanity_check.png", dpi=110, bbox_inches="tight")
plt.show()'''),
         md("## 11. Fixtures and saved outputs"),
         code('''from src.schemas import mock_morph_geometry_output, mock_tracked_target, mock_warning_decision
FIX = paths.fixtures
write_json(FIX / "adapted_frame_example.json", fr)
write_json(FIX / "mock_morph_geometry_output.json", mock_morph_geometry_output().to_dict())
write_json(FIX / "mock_tracked_target.json", mock_tracked_target().to_dict())
write_json(FIX / "mock_warning_decision.json", mock_warning_decision().to_dict())
print(describe_outputs(paths.data_adapted, max_depth=3))''')]
    save("01_member1_data_adaptation_and_ground_truth.ipynb", c)


def nb02():
    c = [md("""
# Member 1 (schema v2): keypoint baseline, oracle geometry and range calibration

Baseline v2 uses SURF from `mahotas` (fallback: OpenCV SURF if the contrib build has it, then SIFT, then ORB; the backend is
stored in every row). Thresholds are tuned on `dev` scenes only (leave-one-scene-out stability check) and frozen from real
data only. Three reference predictors (`always_positive`, `always_negative`, `ego_moving_only`) and the oracle 3D-geometry
predictor are scored on identical frames with identical labels. Run notebook 01 first.
"""),
         md("## 1. Setup"), code(SETUP), code(PROV.replace("PROVENANCE = read_json(ADAPTED / \"manifest.json\")[\"provenance\"]",
                                                          "nusc_root = dataset_root(cfg, paths, CODE_DIR)\nPROVENANCE = read_json(ADAPTED / \"manifest.json\")[\"provenance\"]")),
         md("""
## 2. Detector backend and labels

Labels per frame and camera side: `gt_occupied` (any visible vehicle in the visible zone), `gt_moving` (a visible vehicle with
`motion_state == moving` and world speed at or above the threshold) and `gt_moving_close` (`gt_moving` within the camera's
maximum reliable range). Results are only ever compared under the same label.
"""),
         code('''from src.baseline_keypoints import create_backend
backend = create_backend(cfg["baseline_keypoints"])
print("Keypoint backend in use:", backend.name)'''),
         md("""
## 3. Run, tune on dev, evaluate

The false-alarm subset (`fa_subset`) is a parked-dominant test scene; report its false-alarm rate separately.
"""),
         code('''from src.baseline_keypoints import run_baseline_experiment
OUT = paths.outputs / "baseline"
res = run_baseline_experiment(ADAPTED, nusc_root, cfg, OUT, PROVENANCE, frame_step=2)
print("Frames evaluated:", len(res["frames"]))
print("Tuned thresholds (dev only):", {k: res["tuned"][k] for k in ("min_outliers", "min_outlier_ratio", "dev_f1")})
print("Leave-one-scene-out agreement:", res["tuned"]["loso_threshold_agreement"])
display(res["by_split"].query("label == 'gt_moving'").round(3))'''),
         code('''for v in res["verdicts"]:
    print("%s split, label %s: baseline F1 %.3f, references %s -> beats all references: %s"
          % (v["split"], v["label"], v["baseline_f1"], {k: round(x, 3) for k, x in v["reference_f1"].items()},
             v["beats_all_references"]))
print("Per-scene results are in baseline_by_scene.csv; report them with the vehicle-instance counts from the scenario table.")
display(res["by_scene"].query("label == 'gt_moving' and predictor in ['keypoint_baseline', 'geometry_oracle']").round(3).head(12))'''),
         md("""
## 4. False positives

Automatic categories: `ego_moving_no_vehicle`, `parked_vehicle_in_zone`, `stationary_ego`; the outlier cue says whether
the outlier keypoints are above the horizon row (far-object cue) or below it (road-level cue). Old v1 test results are
preliminary because the old test split had already been inspected.
"""),
         code('''fp = res["false_positives"]
print("False-positive frames:", len(fp))
if len(fp):
    display(fp[["scene", "camera", "n_outliers", "outlier_ratio", "category", "outlier_cue"]].head(10))
    print(fp["category"].value_counts().to_string())
print("Gallery images:", len(res["gallery"]))
# Look at the pictures before writing a cause down: the scene with the most false positives, first four frames.
if len(res["gallery"]):
    from IPython.display import Image
    top = res["gallery"][res["gallery"]["scene"] == res["gallery"]["scene"].iloc[0]].head(4)
    for _, g in top.iterrows():
        print(g["scene"], g["camera"], g["category"], "outliers", g["n_outliers"], "ratio", round(g["outlier_ratio"], 2))
        display(Image(filename=str(OUT / "false_positive_gallery" / g["image"])))'''),
         md("""
## 5. Oracle geometry and range calibration

The contact point of each ground-truth box is back-projected onto the road (rejected beyond `oracle.max_ray_range_m`).
`center_from_contact` shifts it to the vehicle centre with the true yaw and size, so it is an upper bound.
Maximum reliable range per camera = largest range-bin edge with p90 footprint distance at most the gate and enough samples
(dev scenes only, bottom-clipped boxes excluded and reported separately).
"""),
         code('''from src.oracle import MeasurementNoiseModel, export_oracle_detections
geo = pd.read_csv(ADAPTED / "tables" / "oracle_geometry_check.csv")
summ = pd.read_csv(ADAPTED / "tables" / "oracle_geometry_summary.csv")
display(summ.round(2).head(20))
rel_file = ADAPTED / ("range_reliability.json" if PROVENANCE == "real" else "range_reliability.synthetic.json")
rel = read_json(rel_file)
print({c: v["max_reliable_range_m"] for c, v in rel["cameras"].items()})
display(pd.read_csv(ADAPTED / "tables" / "oracle_depth_ablation.csv").round(2).head(10))
display(__import__("IPython.display", fromlist=["Image"]).Image(str(ADAPTED / "figures" / "oracle_geometry_error.png")))
print("oracle_detections.jsonl frames:", export_oracle_detections(ADAPTED, ADAPTED / "oracle" / "oracle_detections.jsonl"))'''),
         md("""
## 6. Measurement noise model for the Kalman filter

`sigma_xy(camera, range_m, bottom_clipped)` returns the per-axis position noise (1.4826 x MAD of the corrected centre error,
dev scenes). Bottom-clipped boxes are multiplied by `oracle.bottom_clipped_noise_multiplier`: a prior, not a measurement.
"""),
         code('''noise_file = ADAPTED / ("measurement_noise_model.json" if PROVENANCE == "real" else "measurement_noise_model.synthetic.json")
model = MeasurementNoiseModel.load(noise_file)
cam = cfg["cameras"][0]
for r in (4.0, 12.0, 25.0):
    try:
        print("%s range %4.1f m: sigma %.3f m, bottom-clipped %.3f m" % (cam, r, model.sigma_xy(cam, r), model.sigma_xy(cam, r, True)))
    except KeyError as exc:
        print("No noise estimate:", exc)''')]
    save("02_member1_keypoint_baseline_and_oracle.ipynb", c)


def nb03():
    c = [md("""
# Member 1 (schema v2): extensions

Flip augmentation (dev only), partial nuScenes trainval support and the Virtual KITTI 2 geometry experiment.
Run notebook 01 first. On the fixture every part runs on synthetic data and is stamped `synthetic`.
"""),
         md("## 1. Setup"), code(SETUP), code(PROV.replace("PROVENANCE = read_json(ADAPTED / \"manifest.json\")[\"provenance\"]",
                                                          "nusc_root = dataset_root(cfg, paths, CODE_DIR)\nPROVENANCE = read_json(ADAPTED / \"manifest.json\")[\"provenance\"]")),
         md("""
## 2. Flip augmentation (dev scenes only)

Mirrors images, boxes, truck-frame geometry, intrinsics and extrinsics, swaps left and right. Flipped records are written to
`flipped/`, are never part of the event statistics, and cannot be created for test frames. A flipped left camera is not
identical to a real right camera (mounting, visible vehicle body and lens are not symmetric), so flips are augmentation only.
"""),
         code('''from src import flip_augment as fa
res = fa.write_flipped_dataset(ADAPTED)
print("Flipped frame records (dev scenes):", res["n_frames"])
n = fa.materialize_flipped_images(ADAPTED, nusc_root, limit=5)
print("Mirrored images written lazily:", n)
import cv2
from src.viz import draw_frame_overlay
man = read_json(ADAPTED / "flipped" / "manifest.json")
scene, cams = next(iter(man["files"].items()))
cam = next(iter(cams))
fr = next(f for f in iter_frames(ADAPTED / "flipped", scene, cam) if f["gt_objects"])
img = cv2.imread(str(fa.flipped_image_path(ADAPTED, fr)))
if img is not None:
    plt.figure(figsize=(8, 4))
    plt.imshow(cv2.cvtColor(draw_frame_overlay(img, fr, cfg), cv2.COLOR_BGR2RGB))
    plt.title("Flipped record %s (%s data)" % (fr["frame_id"], PROVENANCE))
    plt.axis("off")
    plt.show()'''),
         md("""
## 3. Partial nuScenes trainval support

Step A (metadata only) runs the scenario table over all trainval scenes and selects scenes that fill category gaps.
Step B streams the blob archives, which are sequential gzip files, so it reads each archive end to end: run it on your own
machine. Step C writes an inventory of complete scenes. The URLs must be copied from the official nuScenes download page into
`trainval.metadata_url` and `trainval.blob_urls`; the scripts stop with a clear message while they are unset.
"""),
         code('''from src.nuscenes_inventory import ConfigurationError, needed_files, require_trainval_config, select_scenes
try:
    require_trainval_config(cfg, need_metadata=True, need_blobs=True)
except ConfigurationError as exc:
    print("As expected without configured URLs:", exc)
matrix = pd.read_csv(ADAPTED / "tables" / "scenario_matrix.csv")
chosen = select_scenes(matrix, n_scenes=min(3, len(matrix)), target=cfg["trainval"]["target_events_per_category"])
print("Greedy selection on this scenario matrix:", chosen)
from src.nuscenes_tables import NuScenesTables
tables = NuScenesTables(nusc_root, cfg["dataset"]["version"])
print("Camera files needed for these scenes:", len(needed_files(tables, chosen, cfg)))'''),
         md("""
### Running the real trainval subset from this notebook

Set `RUN_TRAINVAL_STEP` below to `"metadata"`, then `"select"`, then (after checking the selection) `"download"` and finally `"inventory"`,
and run the cell after each change. The download streams the archives from the URLs in the configuration and keeps only the
camera files of the selected scenes on Drive; `MAX_GB` limits how much compressed data is read. Leave it as `None` to skip.
"""),
         code('''RUN_TRAINVAL_STEP = None      # None, "metadata", "select", "download" or "inventory"
MAX_GB = 60                    # compressed gigabytes read from the archives in the download step

TV_DATA = paths.data_raw / "nuscenes_trainval"
TV_OUT = paths.data_adapted / "nuscenes_trainval"
if RUN_TRAINVAL_STEP:
    import subprocess
    cmd = [sys.executable, str(CODE_DIR / "scripts" / "nuscenes_trainval_subset.py"), RUN_TRAINVAL_STEP,
           "--dataroot", str(TV_DATA), "--out", str(TV_OUT)]
    if RUN_TRAINVAL_STEP == "download":
        cmd += ["--max-gb", str(MAX_GB)]
    subprocess.run(cmd, check=True)
    if RUN_TRAINVAL_STEP == "select":
        display(pd.read_csv(TV_OUT / "tables" / "scenario_table.csv"))
        print(read_json(TV_OUT / "selected_scenes.json"))
else:
    print("Trainval step skipped (RUN_TRAINVAL_STEP is None).")'''),
         md("""
## 4. Virtual KITTI 2 (separate geometry experiment)

Parses `extrinsic.txt`, `intrinsic.txt`, `bbox.txt`, `pose.txt` and `info.txt` by header names, decides the extrinsic direction,
the heading sign and the position origin from the data and converts to the same schema with `camera_role = geometry_test`.
The real dataset needs registration at NAVER LABS Europe (see `docs/VKITTI2_README.md`). On the fixture a synthetic
world in the same file formats is used.
"""),
         code('''from src import adapt_vkitti2 as vk
vcfg = json.loads(json.dumps(cfg))
vcfg["vkitti2"]["frame_rate_hz"] = vcfg["vkitti2"]["frame_rate_hz"] or 10
vcfg["vkitti2"]["image_size"] = vcfg["vkitti2"]["image_size"] or [1242, 375]
if using_fixture():
    root = vk.make_synthetic_vkitti2(paths.data_raw / "vkitti2_synthetic")
else:
    root = paths.data_raw / "vkitti2"
VK_OUT = paths.data_adapted / "vkitti2"
manifest = vk.adapt_vkitti2(root, vcfg, VK_OUT)
print("Provenance:", manifest["provenance"])
print(json.dumps(next(iter(manifest["conventions"].values())), indent=2))
display(vk.oracle_comparison(VK_OUT, vcfg, manifest["provenance"]).round(3).head(10))''')]
    save("03_member1_extensions.ipynb", c)


if __name__ == "__main__":
    nb01()
    nb02()
    nb03()
    print("notebooks written to", OUT)
