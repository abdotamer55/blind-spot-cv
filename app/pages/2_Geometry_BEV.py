"""Morphology and Geometry page (Member 2).

Shows what the module does to one frame: the mask of each vehicle, the cleaned mask, the contact
point on the road, the estimated footprint in the bird's-eye view next to the ground truth, and the
zone decision. A second tab shows the experiment tables written by scripts/run_member2_eval.py.

Masks here are SIMULATED from the ground-truth 3D boxes (or the 2D box rectangle), because the real
detector masks come from Member 3. Results therefore describe the geometry, not a real detector.

Run on its own with:  streamlit run app/pages/2_Geometry_BEV.py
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
from src.morph_eval import box_silhouette_mask, degrade_mask  # noqa: E402
from src.morphology_geometry import (MorphParams, estimate_vehicle, mask_from_bbox,   # noqa: E402
                                     refine_mask)
from src.truck_frame import footprint_corners              # noqa: E402
from src.zones import build_zones                          # noqa: E402

st.set_page_config(page_title="Morphology and Geometry", layout="wide")
st.title("Morphology and Geometry")
st.caption("This page studies the geometry on masks simulated from ground-truth boxes. "
           "The results in outputs/ use the real detector masks.")

DEFAULT_ADAPTED = os.environ.get("CV2_ADAPTED_DIR", "data/adapted/nuscenes_mini")
DEFAULT_DATAROOT = os.environ.get("NUSCENES_DATAROOT", "data/nuscenes_local")
DEFAULT_OUT = os.environ.get("CV2_MEMBER2_OUT", str(CODE_DIR / "outputs" / "member2"))

with st.sidebar:
    st.header("Data location")
    adapted_dir = Path(st.text_input("Adapted data folder", DEFAULT_ADAPTED))
    dataroot = Path(st.text_input("Dataset root (images)", DEFAULT_DATAROOT))
    out_dir = Path(st.text_input("Experiment tables folder", DEFAULT_OUT))
    st.header("Module settings")
    mask_source = st.radio("Mask source", ["silhouette", "bbox"], help="silhouette = hull of the projected 3D box")
    noise = st.selectbox("Mask defects", ["none", "mild", "heavy"])
    do_refine = st.checkbox("Clean the mask first (open, largest part, close)", value=True)
    centre_model = st.radio("Centre model", ["view_ray", "corner"])
    policy = st.radio("Bottom-clipped policy", ["shift", "contact"])
    shift_m = st.slider("Shift toward the camera (m)", 0.0, 4.0, 2.0, 0.5, disabled=policy != "shift")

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


manifest = _manifest(str(adapted_dir))
cfg = manifest["config"]
tab_frame, tab_tables = st.tabs(["Frame viewer", "Experiment tables"])

with tab_frame:
    c1, c2 = st.columns(2)
    scene = c1.selectbox("Scene", manifest["scenes"])
    roles = manifest["camera_roles"]
    camera = c2.selectbox("Camera", list(roles), format_func=lambda c: "%s (%s)" % (c, roles[c]))
    frames = [f for f in _frames(str(adapted_dir), scene, camera) if f["is_keyframe"]]
    if not frames:
        st.info("No keyframes for this scene and camera.")
        st.stop()
    frame = frames[st.slider("Keyframe", 0, len(frames) - 1, 0) if len(frames) > 1 else 0]
    if frame["split"] == "test":
        st.warning("This is a test-split frame. Look at it, but do not tune anything on it.")
    K, T = np.array(frame["K"]), np.array(frame["T_truck_cam"])
    W, H = frame["image_size"]
    params = MorphParams(centre_model=centre_model, clipped_policy=policy,
                         clipped_shift_m=shift_m if policy == "shift" else 0.0)
    zones = build_zones(cfg)
    rng = np.random.default_rng(0)
    img_path = dataroot / frame["image_path"]
    img = cv2.imread(str(img_path)) if img_path.exists() else None
    if img is None:
        img = np.zeros((H, W, 3), np.uint8)
        st.warning("Image file not found at %s. Showing an empty canvas." % img_path)
    canvas = img.copy()

    rows, estimates = [], []
    for o in frame["gt_objects"]:
        if not (o["visible_in_camera"] and o["bbox_2d"] is not None):
            continue
        if mask_source == "bbox":
            mask = mask_from_bbox(o["bbox_2d"], (H, W))
        else:
            mask = box_silhouette_mask(K, T, [o["pos_xy"][0], o["pos_xy"][1], o["center_z"]],
                                       o["size_wlh"], o["yaw"], (W, H))
        if mask is None:              # the projected box does not fall inside the image
            continue
        if noise != "none":
            mask = degrade_mask(mask, rng, noise)
        cleaned = refine_mask(mask) if do_refine else mask
        est = estimate_vehicle(K, T, mask, o["class_name"], cfg, params, zones, do_refine)
        tint = canvas.copy()
        tint[cleaned > 0] = (0, 200, 255)
        canvas = cv2.addWeighted(tint, 0.45, canvas, 0.55, 0)
        if est is not None:
            u, v = int(est.contact_uv[0]), int(est.contact_uv[1])
            cv2.circle(canvas, (u, min(v, H - 1)), 8, (0, 0, 255), -1)
            estimates.append((o, est))
        rows.append({"track": o["track_id"][-6:], "class": o["class_name"], "range_m": round(o["range_m"], 1),
                     "gt_zone": o["zone"], "est_zone": est.zone if est else "dropped",
                     "bottom_clipped": bool(est.bottom_clipped) if est else None,
                     "err_m": round(float(np.hypot(est.center_xy[0] - o["pos_xy"][0],
                                                   est.center_xy[1] - o["pos_xy"][1])), 2) if est else None,
                     "method": est.method if est else None})
    left, right = st.columns([3, 2])
    left.image(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), width="stretch",
               caption="Yellow = cleaned mask, red dot = contact point used for the road ray.")

    fig, ax = plt.subplots(figsize=(5, 6))
    for name, poly in zones.items():
        pts = np.array(poly.exterior.coords)
        ax.fill(-pts[:, 1], pts[:, 0], alpha=0.15, label=name)
    for o, est in estimates:
        cx, cy = o["pos_xy"]
        ax.plot(-cy, cx, "go")
        ex, ey = est.center_xy
        ax.plot(-ey, ex, "rx")
        ax.plot([-cy, -ey], [cx, ex], "k-", lw=0.6)
        fp = footprint_corners(est.box.center_xyz[:2], est.box.size_wlh, est.box.yaw)
        ax.fill(-fp[:, 1], fp[:, 0], fill=False, edgecolor="r", lw=0.8)
    ax.plot(0, 0, "ks")
    ax.set_xlabel("left  <  y (m)  >  right")
    ax.set_ylabel("x (m), forward")
    ax.set_aspect("equal")
    ax.set_title("Green = ground truth, red x = estimate")
    right.pyplot(fig)
    plt.close(fig)
    st.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame({"info": ["no visible vehicles"]}),
                 width="stretch")

with tab_tables:
    results = out_dir / "RESULTS.md"
    if not results.exists():
        st.info("No tables yet. Run:  python scripts/run_member2_eval.py")
    else:
        for csv in sorted(out_dir.glob("*_compare*.csv")) + sorted(out_dir.glob("clipped_shift_*.csv")):
            st.subheader(csv.stem)
            st.dataframe(pd.read_csv(csv).round(3), width="stretch")
