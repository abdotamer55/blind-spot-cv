"""Streamlit shell for the blind-spot web application (Member 5).

The application is a viewer over precomputed pipeline outputs: it never runs a model and
never needs a GPU, so the demo works on a laptop with the outputs folder from a previous
run. Shared pieces live here and every page imports them:

* :func:`sidebar_controls` - the scene / camera / frame controls, kept in ``st.session_state``
  so the selection follows you from page to page,
* the cached loaders (:func:`load_index`, :func:`load_tracks`, :func:`load_warnings`,
  :func:`load_metrics`, :func:`load_ablations`),
* :func:`frame_states` and :func:`scene_state` - the merge of ``tracks.json`` and
  ``warnings.json`` into the frame record the 3D scene draws.

Run the whole application with::

    streamlit run app/app.py

A single page also runs on its own, which is handy while a page owner is developing::

    streamlit run app/pages/5_Scene_3D.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent

#: Where the pipeline writes by default. ``CV2_OUTPUTS_DIR`` overrides it, so a teammate can
#: point the app at their own run without editing code.
DEFAULT_OUTPUTS = Path(os.environ.get("CV2_OUTPUTS_DIR", REPO_ROOT / "outputs"))

#: Page ownership, straight from the blueprint (section 4, "Pages & Ownership").
PAGES = [
    ("1 · Data Explorer", "1_Data_Explorer.py", "Member 1",
     "Data, ground truth and baselines",
     "Scene and camera browser, dev/test split, ground-truth boxes on the image and in the "
     "bird's-eye view, blind-spot event counts, coordinate sanity view."),
    ("2 · Geometry & BEV", "2_Geometry_BEV.py", "Member 2",
     "Camera geometry, morphology and polygons",
     "Bird's-eye view with truck, polygons, camera visibility region and projected "
     "footprints; raw vs refined masks and anchors."),
    ("3 · Detection & Tracking", "3_Detection_Tracking.py", "Member 3",
     "Detection, tracking and Kalman filtering",
     "Segmentation masks and track ids on the frame, raw vs Kalman-smoothed trajectories and "
     "speeds against ground truth, keypoint-baseline comparison."),
    ("4 · Warning & Evaluation", "4_Warning_Evaluation.py", "Member 4",
     "Markov warning model and evaluation",
     "Warning timeline (ground truth vs rule FSM vs Markov), TTC curve, metric tables per "
     "scene and range bin, ablation results."),
    ("5 · Scene 3D", "5_Scene_3D.py", "Member 5",
     "3D scene, integration and web app",
     "Interactive 3D view of the truck, zones, vehicle boxes and trails, plus the rendered "
     "Open3D video, synchronized with the frame slider."),
]

#: Files each page reads, shown by the placeholder pages so the owners know the contract.
PAGE_INPUTS = {
    "1 · Data Explorer": ["data/adapted/nuscenes_mini/manifest.json", "data/adapted/nuscenes_mini/scene_summary.csv",
                          "data/adapted/nuscenes_mini/tables/scenario_table.csv",
                          "data/adapted/nuscenes_mini/split_manifest.json"],
    "2 · Geometry & BEV": ["outputs/<scene>/<camera>/bev/*.png", "outputs/<scene>/<camera>/overlay_frames/*.jpg",
                           "configs/system_config.yaml"],
    "3 · Detection & Tracking": ["outputs/<scene>/<camera>/overlay_frames/*.jpg",
                                 "outputs/<scene>/<camera>/tracks.json",
                                 "outputs/ablations/a1_raw_vs_kalman_speed.csv"],
    "4 · Warning & Evaluation": ["outputs/<scene>/<camera>/warnings.json", "outputs/metrics.csv",
                                 "outputs/ablations/a3_rule_fsm_vs_markov.csv"],
    "5 · Scene 3D": ["outputs/<scene>/<camera>/tracks.json", "outputs/<scene>/<camera>/warnings.json",
                     "outputs/<scene>/<camera>/scene3d.mp4", "outputs/<scene>/<camera>/scene3d.html"],
}


# --------------------------------------------------------------------------------------
# Cached loaders. Every page goes through these, so nothing is read twice per session.
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_index(outputs_dir: str) -> Dict[str, Any]:
    """``outputs/index.json``: which scene/camera runs exist and their provenance."""
    path = Path(outputs_dir) / "index.json"
    if not path.exists():
        return {"runs": [], "provenance": "unknown"}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {"runs": [], "provenance": "unknown"}


@st.cache_data(show_spinner=False)
def load_json(path: str) -> Dict[str, Any]:
    """Any pipeline JSON file, cached by path."""
    file_path = Path(path)
    if not file_path.exists():
        return {}
    return json.loads(file_path.read_text())


@st.cache_data(show_spinner=False)
def load_tracks(outputs_dir: str, scene: str, camera: str) -> Dict[str, Any]:
    """``outputs/<scene>/<camera>/tracks.json`` (TrackedTarget per frame)."""
    return load_json(str(Path(outputs_dir) / scene / camera / "tracks.json"))


@st.cache_data(show_spinner=False)
def load_warnings(outputs_dir: str, scene: str, camera: str) -> Dict[str, Any]:
    """``outputs/<scene>/<camera>/warnings.json`` (WarningDecision per frame)."""
    return load_json(str(Path(outputs_dir) / scene / camera / "warnings.json"))


@st.cache_data(show_spinner=False)
def load_table(path: str) -> pd.DataFrame:
    """A CSV written by the pipeline, empty (with its columns) when it has no rows yet."""
    file_path = Path(path)
    if not file_path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(file_path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_metrics(outputs_dir: str) -> pd.DataFrame:
    return load_table(str(Path(outputs_dir) / "metrics.csv"))


@st.cache_data(show_spinner=False)
def load_ablations(outputs_dir: str) -> Dict[str, pd.DataFrame]:
    """Every ablation table under ``outputs/ablations/``."""
    folder = Path(outputs_dir) / "ablations"
    if not folder.exists():
        return {}
    return {csv.stem: load_table(str(csv)) for csv in sorted(folder.glob("*.csv"))}


# --------------------------------------------------------------------------------------
# Run discovery
# --------------------------------------------------------------------------------------
def available_runs(outputs_dir: str | Path) -> List[Tuple[str, str]]:
    """(scene, camera) pairs that have both ``tracks.json`` and ``warnings.json``."""
    root = Path(outputs_dir)
    runs: List[Tuple[str, str]] = []
    for tracks in sorted(root.glob("*/*/tracks.json")):
        camera_dir = tracks.parent
        if (camera_dir / "warnings.json").exists():
            runs.append((camera_dir.parent.name, camera_dir.name))
    return runs


def camera_label(camera: str) -> str:
    """``CAM_FRONT_RIGHT`` -> ``CAM_FRONT_RIGHT · right side``."""
    side = "right side" if "RIGHT" in camera else ("left side" if "LEFT" in camera else "auxiliary")
    return "%s · %s" % (camera, side)


def provenance_note(provenance: str) -> Optional[str]:
    """The banner text for a non-real run, or ``None`` when the outputs are real."""
    if provenance == "real":
        return None
    if provenance == "fixture":
        return ("These outputs come from a **fixture run**: the detector, geometry, tracking "
                "and warning stages are the stub stages in `scripts/run_pipeline.py`, driven by "
                "the team's frozen fixtures. Nothing here is a result.")
    return ("These outputs are stamped **%s**. Check `outputs/README.md` for what produced them."
            % provenance)


# --------------------------------------------------------------------------------------
# Frame records
# --------------------------------------------------------------------------------------
def frame_states(tracks: Dict[str, Any], warnings: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Merge ``tracks.json`` and ``warnings.json`` into one record per frame.

    The merged record is what ``src/scene_3d_open3d.build_scene`` expects: the frame-level
    warning state from the warning model plus the per-target state and kinematics.
    """
    decisions = {frame["frame_id"]: frame for frame in warnings.get("frames", [])}
    merged: List[Dict[str, Any]] = []
    for frame in tracks.get("frames", []):
        decision = decisions.get(frame["frame_id"], {})
        state = str(decision.get("state", "CLEAR")).upper()
        targets = []
        for target in frame.get("targets", []):
            target = dict(target)
            # A per-target state is not part of the frozen schema, so the frame state is used
            # as the colour of every box until Member 4 publishes per-target states.
            target.setdefault("warning_state", state)
            targets.append(target)
        merged.append({
            "frame_id": frame["frame_id"],
            "time_s": frame.get("time_s", 0.0),
            "scene": tracks.get("scene", ""),
            "camera": tracks.get("camera", ""),
            "provenance": tracks.get("provenance", "unknown"),
            "warning_state": state,
            "ego_speed_mps": frame.get("ego_speed_mps"),
            "targets": targets,
            "trails": _trails_until(tracks.get("frames", []), frame["frame_id"]),
            "min_ttc_sec": decision.get("min_ttc_sec"),
            "active_zones": decision.get("active_zones", []),
        })
    return merged


def _trails_until(frames: List[Dict[str, Any]], frame_id: str) -> Dict[str, List[List[float]]]:
    """Trail of every track from the first frame up to (and including) ``frame_id``."""
    trails: Dict[str, List[List[float]]] = {}
    for frame in frames:
        for target in frame.get("targets", []):
            trails.setdefault(str(target["track_id"]), []).append(
                [float(target["pos_xy"][0]), float(target["pos_xy"][1])])
        if frame["frame_id"] == frame_id:
            break
    return trails


def scene_state(outputs_dir: str, scene: str, camera: str, frame_index: int):
    """Build the ``SceneState`` of one frame; returns ``None`` when there is no data."""
    from src.scene_3d_open3d import build_scene, load_scene_config

    tracks = load_tracks(outputs_dir, scene, camera)
    warnings = load_warnings(outputs_dir, scene, camera)
    frames = frame_states(tracks, warnings)
    if not frames:
        return None
    index = max(0, min(int(frame_index), len(frames) - 1))
    return build_scene(frames[index], load_scene_config())


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
def sidebar_controls(default_outputs: Optional[Path] = None) -> Dict[str, Any]:
    """Scene / camera / frame controls shared by every page through ``st.session_state``.

    Returns a dict with ``outputs_dir``, ``scene``, ``camera``, ``frame_index``,
    ``n_frames`` and ``provenance``. When there is nothing to show, ``scene`` is ``None``
    and the page is expected to explain how to produce outputs.
    """
    outputs_default = str(default_outputs or DEFAULT_OUTPUTS)
    with st.sidebar:
        st.markdown("### Selection")
        if "outputs_dir" not in st.session_state:
            st.session_state["outputs_dir"] = outputs_default
        outputs_dir = st.text_input("Outputs folder", key="outputs_dir",
                                    help="Folder written by scripts/run_pipeline.py. "
                                         "Override with the CV2_OUTPUTS_DIR environment variable.")

        runs = available_runs(outputs_dir)
        if not runs:
            st.warning("No runs found in `%s`.\n\nRun `python scripts/run_pipeline.py` first." % outputs_dir)
            st.session_state["scene"] = None
            return {"outputs_dir": outputs_dir, "scene": None, "camera": None,
                    "frame_index": 0, "n_frames": 0, "provenance": "unknown"}

        scenes = sorted({scene for scene, _ in runs})
        if st.session_state.get("scene") not in scenes:
            st.session_state["scene"] = scenes[0]
        scene = st.selectbox("Scene", scenes, key="scene")

        cameras = sorted(camera for run_scene, camera in runs if run_scene == scene)
        if st.session_state.get("camera") not in cameras:
            st.session_state["camera"] = cameras[0]
        camera = st.selectbox("Camera", cameras, key="camera", format_func=camera_label)

        tracks = load_tracks(outputs_dir, scene, camera)
        warnings = load_warnings(outputs_dir, scene, camera)
        frames = tracks.get("frames", [])
        n_frames = max(len(frames), 1)
        current = st.session_state.get("frame_index", 0)
        if not isinstance(current, int) or current > n_frames - 1:
            st.session_state["frame_index"] = 0
        frame_index = st.slider("Frame", 0, n_frames - 1, key="frame_index")

        if frames:
            frame = frames[min(frame_index, len(frames) - 1)]
            st.caption("t = %.2f s · frame %d / %d" % (frame.get("time_s", 0.0), frame_index + 1, len(frames)))
        provenance = tracks.get("provenance", "unknown")
        st.markdown("---")
        st.caption("Provenance: **%s**" % provenance)
        if provenance != "real":
            st.caption("Stub stages: %s" % ", ".join(tracks.get("stub_stages", [])) or "unknown")

    return {"outputs_dir": outputs_dir, "scene": scene, "camera": camera,
            "frame_index": frame_index, "n_frames": len(frames), "provenance": provenance}


def require_outputs(selection: Dict[str, Any]) -> None:
    """Stop a page politely when there is nothing to show, with the command that fixes it."""
    if selection.get("scene"):
        return
    st.info(
        "This page reads the pipeline outputs and there are none yet in `%s`.\n\n"
        "```\npython scripts/run_pipeline.py --frames 12\n```\n"
        "The runner writes `outputs/<scene>/<camera>/` and every page picks it up."
        % selection.get("outputs_dir")
    )
    st.stop()


# --------------------------------------------------------------------------------------
# The shell's own page
# --------------------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Truck Blind-Spot Monitor", page_icon="🚚", layout="wide")
    st.title("Truck blind-spot monitor")
    st.caption("Vision-only blind-spot detection, speed estimation and 3D scene · "
               "Computer Vision course project · schema 2.0")

    selection = sidebar_controls()
    provenance = selection.get("provenance", "unknown")
    note = provenance_note(provenance)
    if note:
        st.warning(note, icon="⚠️")

    if selection.get("scene"):
        state = scene_state(selection["outputs_dir"], selection["scene"], selection["camera"],
                            selection["frame_index"])
        if state is not None:
            left, right = st.columns([3, 2])
            with left:
                bev = (Path(selection["outputs_dir"]) / selection["scene"] / selection["camera"]
                       / "bev" / ("%03d.png" % selection["frame_index"]))
                overlay = (Path(selection["outputs_dir"]) / selection["scene"] / selection["camera"]
                           / "overlay_frames" / ("%03d.jpg" % selection["frame_index"]))
                if overlay.exists():
                    st.image(str(overlay), caption="Camera overlay (stub canvas: the dataset "
                                                   "images are not in the repository)", width=620)
                if bev.exists():
                    st.image(str(bev), caption="Bird's-eye view of the same frame", width=620)
            with right:
                st.markdown("#### Current frame")
                c1, c2 = st.columns(2)
                c1.metric("Warning state", state.warning_state)
                c2.metric("Targets", len(state.targets))
                c3, c4 = st.columns(2)
                c3.metric("Zones occupied", ", ".join(state.active_zones) or "none")
                risk = [t.risk_ttc_sec for t in state.targets if t.risk_ttc_sec is not None]
                c4.metric("Min risk TTC", "%.1f s" % min(risk) if risk else "n/a")
                st.caption("Scene `%s` · camera `%s` · frame %d · t = %.2f s"
                           % (selection["scene"], selection["camera"],
                              selection["frame_index"], state.time_s))
                st.markdown("---")
                st.markdown("#### Pages")
                for name, _file, owner, role, _what in PAGES:
                    st.markdown("- **%s** · %s · %s" % (name, owner, role))

    st.markdown("---")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("What each page shows")
        st.dataframe(pd.DataFrame(
            [{"Page": name, "Owner": owner, "Module": role, "Content": what}
             for name, _file, owner, role, what in PAGES]),
            hide_index=True, use_container_width=True)
    with right:
        st.subheader("Available runs")
        index = load_index(selection.get("outputs_dir", str(DEFAULT_OUTPUTS)))
        runs = index.get("runs", [])
        if runs:
            st.dataframe(pd.DataFrame(runs)[["scene", "camera", "n_frames", "provenance"]],
                         hide_index=True, use_container_width=True)
        else:
            st.info("No runs yet.")
        st.caption("Generated by `scripts/run_pipeline.py`; listed in `outputs/index.json`.")

    with st.expander("How to run this application", expanded=False):
        st.code(
            "pip install -r requirements.txt\n"
            "python scripts/run_pipeline.py --frames 12     # writes outputs/\n"
            "streamlit run app/app.py                       # opens the five pages",
            language="bash")
        st.markdown(
            "Every page reads `outputs/` only: no model runs in the app, so the demo needs no "
            "GPU and no dataset. Use the sidebar to pick a scene, a camera and a frame; the "
            "selection is shared by all five pages.")


if __name__ == "__main__":
    main()
