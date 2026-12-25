"""Data Explorer page (Member 1).

Browse the adapted dataset: camera frames (primary and auxiliary) with ground-truth boxes and
blind-spot zones, a bird's-eye view of the same frame, motion state and TTC fields with the reason
when a TTC is undefined, the scenario table (Step 0), scene statistics, and the dev/test split with
its false-alarm subset. Flipped augmentation records are shown when they exist.

Run on its own with:  streamlit run app/pages/1_Data_Explorer.py
or as a page of the full application (app/app.py).
"""
import os
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import cv2                                  # noqa: E402
import matplotlib                           # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt             # noqa: E402
import numpy as np                          # noqa: E402
import pandas as pd                         # noqa: E402
import streamlit as st                      # noqa: E402

from src.adapt_dataset import load_frames, read_json      # noqa: E402
from src.config import load_config                          # noqa: E402
from src.viz import draw_frame_overlay, plot_bev            # noqa: E402

st.set_page_config(page_title="Data Explorer", layout="wide")
st.title("Data Explorer")

DEFAULT_ADAPTED = os.environ.get("CV2_ADAPTED_DIR", "data/adapted/nuscenes_mini")
DEFAULT_DATAROOT = os.environ.get("NUSCENES_DATAROOT", "data/nuscenes_local")

with st.sidebar:
    st.header("Data location")
    adapted_dir = Path(st.text_input("Adapted data folder", DEFAULT_ADAPTED))
    dataroot = Path(st.text_input("Dataset root (images)", DEFAULT_DATAROOT))

if not (adapted_dir / "manifest.json").exists():
    st.error(
        "**No adapted data here yet.**\n\n"
        "This page reads the adapted dataset (frames, calibration and ground truth in the "
        "Virtual Truck Frame), which is not in the repository: nuScenes needs a free academic "
        "registration and is never committed.\n\n"
        "Point the sidebar at a folder that holds `manifest.json`, or build one with\n\n"
        "```\npython scripts/adapt_nuscenes.py\n```\n\n"
        "Everything else in the app reads `outputs/` and works without this.")
    st.stop()


@st.cache_data(show_spinner=False)
def _manifest(path: str):
    return read_json(Path(path) / "manifest.json")


@st.cache_data(show_spinner=False)
def _frames(path: str, scene: str, camera: str):
    return load_frames(Path(path), scene, camera)


@st.cache_data(show_spinner=False)
def _visibility(path: str):
    return read_json(Path(path) / "visibility_masks.json")


manifest = _manifest(str(adapted_dir))
cfg = manifest["config"]
tab_frame, tab_summary, tab_scen, tab_split = st.tabs(
    ["Frame viewer", "Scene summary", "Scenario table", "Dev and test split"])
st.caption("Data provenance: %s | schema %s | code %s" % (manifest.get("provenance", "unknown"),
                                                       manifest.get("schema_version", "?"), manifest["code_version"]))

with tab_frame:
    c1, c2, c3 = st.columns(3)
    scene = c1.selectbox("Scene", manifest["scenes"])
    roles = manifest["camera_roles"]
    camera = c2.selectbox("Camera", list(roles), format_func=lambda c: "%s (%s)" % (c, roles[c]))
    keyframes_only = c3.checkbox("Keyframes only", value=False)
    show_flipped = st.checkbox("Show flipped augmentation records (dev scenes only)", value=False,
                               disabled=not (adapted_dir / "flipped" / "manifest.json").exists())
    if show_flipped:
        flipped_file = adapted_dir / "flipped" / "frames" / scene / ("%s.jsonl" % camera)
        frames = _frames(str(adapted_dir / "flipped"), scene, camera) if flipped_file.exists() else []
        if not frames:
            st.info("No flipped records for this scene and camera (flips exist for dev scenes only).")
            st.stop()
    else:
        frames = _frames(str(adapted_dir), scene, camera)
    if keyframes_only:
        frames = [f for f in frames if f["is_keyframe"]]
    idx = st.slider("Frame", 0, len(frames) - 1, 0) if len(frames) > 1 else 0
    frame = frames[idx]
    st.caption("time %.2f s | split %s%s | role %s | flipped %s | %s | state %s (uncapped %s) | ego speed %s m/s" % (
        frame["time_s"], frame["split"], " (fa_subset)" if frame.get("fa_subset") else "",
        frame["camera_role"], frame["is_flipped"], "keyframe" if frame["is_keyframe"] else "sweep",
        frame["gt_warning_state"], frame["gt_warning_state_uncapped"],
        "n/a" if frame["ego_speed_mps"] is None else "%.1f" % frame["ego_speed_mps"]))
    left, right = st.columns([3, 2])
    if frame["is_flipped"]:
        from src.flip_augment import flipped_image_path
        img_path = flipped_image_path(adapted_dir, frame)
    else:
        img_path = dataroot / frame["image_path"]
    img = cv2.imread(str(img_path)) if img_path.exists() else None
    if img is None:
        W, H = frame["image_size"]
        img = np.zeros((H, W, 3), np.uint8)
        left.warning("Image file not found at %s. Showing an empty canvas." % img_path)
    overlay = draw_frame_overlay(img, frame, cfg)
    left.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), use_container_width=True)
    vis = _visibility(str(adapted_dir / "flipped" if frame["is_flipped"] else adapted_dir)).get(scene, {}).get(camera)
    fig, ax = plt.subplots(figsize=(5, 6))
    plot_bev(frame, cfg, vis, ax=ax)
    right.pyplot(fig)
    plt.close(fig)
    rows = [{"track": o["track_id"][-6:], "class": o["class_name"], "motion": o["motion_state"],
             "source": o["motion_state_source"], "x": o["pos_xy"][0], "y": o["pos_xy"][1],
             "range_m": o["range_m"], "zone": o["zone"], "zone_visible": o["zone_visible"],
             "lateral_gap_m": o["lateral_gap_m"], "lateral_ttc_s": o["lateral_ttc_sec"],
             "longitudinal_ttc_s": o["longitudinal_ttc_sec"], "risk_ttc_s": o["risk_ttc_sec"],
             "ttc_na_reason": o["ttc_na_reason"], "overlaps_body": o["overlaps_truck_body"],
             "state": o["warning_state"], "state_uncapped": o["warning_state_uncapped"],
             "in_camera": o["visible_in_camera"], "truncated": o["truncated"],
             "bottom_clipped": o["bottom_clipped"], "range_reliable": o["range_reliable"]}
            for o in frame["gt_objects"]]
    st.subheader("Ground-truth objects in this frame")
    st.dataframe(pd.DataFrame(rows).round(2) if rows else pd.DataFrame({"info": ["no objects in range"]}),
                 use_container_width=True)

with tab_summary:
    summary = pd.read_csv(adapted_dir / "scene_summary.csv")
    st.dataframe(summary, use_container_width=True)
    st.subheader("Blind-spot event vehicles per scene (primary cameras), by motion state")
    cols = [c for c in ("n_event_instances_moving", "n_event_instances_stopped", "n_event_instances_parked",
                        "n_event_instances_unknown") if c in summary.columns]
    st.bar_chart(summary.set_index("scene")[cols])

with tab_scen:
    tdir = adapted_dir / "tables"
    if (tdir / "scenario_table.csv").exists():
        table = pd.read_csv(tdir / "scenario_table.csv")
        st.dataframe(table, use_container_width=True)
        st.caption("Counts are vehicle instances (track events), not records. Rows flagged gap=True have fewer "
                   "events than scenarios.min_events and cannot support a statistical statement.")
        st.dataframe(pd.read_csv(tdir / "scenario_matrix.csv"), use_container_width=True)
        st.dataframe(pd.read_csv(tdir / "moving_vehicles_per_scene.csv"), use_container_width=True)
        heat = adapted_dir / "figures" / "scenario_heatmap.png"
        if heat.exists():
            st.image(str(heat))
    else:
        st.info("The scenario table has not been generated yet.")

with tab_split:
    split_path = next((p for p in (adapted_dir / "split_manifest.json", adapted_dir / "split_preview.json")
                       if p.exists()), None)
    if split_path is not None:
        sp = read_json(split_path)
        st.write("Source file: %s | provenance: %s" % (split_path.name, sp["provenance"]))
        st.write("Dev scenes: %s" % ", ".join(sp["dev"]))
        st.write("Test scenes: %s" % ", ".join(sp["test"]))
        st.write("False-alarm subset (fa_subset, reported separately): %s" % (", ".join(sp["fa_subset"]) or "none"))
        st.json(sp["constraints"])
        st.dataframe(pd.DataFrame(sp["coverage"]), use_container_width=True)
    else:
        st.info("The split has not been frozen yet.")
