"""Shared application state for the blind-spot web app (Member 5).

Every page imports from here: the cached loaders, the scene/camera/frame sidebar and the
page directory. It lives in ``src/`` rather than in ``app/app.py`` on purpose - when
Streamlit runs ``app/app.py`` the module name ``app`` is taken by that running script, so a
page could not import ``app.app`` (it would raise ``'app' is not a package``). ``app/app.py``
stays the shell: it builds the navigation and runs the pages.

Nothing here runs a model. The application is a viewer over precomputed outputs.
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
    ("2 · Morphology and Geometry", "2_Geometry_BEV.py", "Member 2",
     "Camera geometry, morphology and polygons",
     "Bird's-eye view with truck, polygons, camera visibility region and projected "
     "footprints; raw vs refined masks and anchors."),
    ("3 · Detection and Tracking", "3_Detection_Tracking.py", "Member 3",
     "Detection, tracking and Kalman filtering",
     "Segmentation masks and track ids on the frame, raw vs Kalman-smoothed trajectories and "
     "speeds against ground truth, keypoint-baseline comparison."),
    ("4 · Warning and Evaluation", "4_Warning_Evaluation.py", "Member 4",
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
    "2 · Morphology and Geometry": ["outputs/<scene>/<camera>/bev/*.png", "outputs/<scene>/<camera>/overlay_frames/*.jpg",
                           "configs/system_config.yaml"],
    "3 · Detection and Tracking": ["outputs/<scene>/<camera>/overlay_frames/*.jpg",
                                 "outputs/<scene>/<camera>/tracks.json",
                                 "outputs/ablations/a1_raw_vs_kalman_speed.csv"],
    "4 · Warning and Evaluation": ["outputs/<scene>/<camera>/warnings.json", "outputs/metrics.csv",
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
    track_frames = tracks.get("frames", [])
    warning_frames = warnings.get("frames", [])
    decisions = {frame["frame_id"]: frame for frame in warning_frames}
    merged: List[Dict[str, Any]] = []
    for index, frame in enumerate(track_frames):
        # The two files are written frame by frame by the same runner, so position is the
        # reliable join. The id is the fallback when the two files disagree on length.
        if len(warning_frames) == len(track_frames):
            decision = warning_frames[index]
        else:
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
