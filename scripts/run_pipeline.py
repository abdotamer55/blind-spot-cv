"""End-to-end runner (Member 5).

One command walks the whole pipeline for one scene and camera and writes everything the web
application reads:

    python scripts/run_pipeline.py --scene scene-0916 --camera CAM_FRONT_RIGHT

Stages and who owns the real implementation
-------------------------------------------
======  ==========================================  =========================
stage   real module                                     owner
======  ==========================================  =========================
1       src/adapt_dataset.py (AdaptedFrame)             Member 1
2       src/detector_tracker.py (Detection)             Member 3
3       src/morphology_geometry.py (MorphGeometryOutput) Member 2
4       src/detector_tracker.py (TrackedTarget)         Member 3
5       src/warning_model.py (WarningDecision)          Member 4
6       src/scene_3d_open3d.py (this repo)              Member 5
======  ==========================================  =========================

Until those modules land, every stage above is a **stub** that reads the team's frozen
fixtures in ``fixtures/`` (schema 2.0) and produces records in exactly the shapes
``src/schemas.py`` declares. The stub keeps the output contract fixed, which is the whole
point of the Day-4 checkpoint: the app can be built and reviewed before the real modules
exist.

What is stub and what is not is recorded in every artifact (``"provenance"`` and
``"stub_stages"``) and repeated in ``outputs/README.md``. Nothing here claims to be a
result: ``outputs/metrics.csv`` is written with headers only, because metrics need the
real detector, tracker and warning model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.schemas import (AdaptedFrame, Box3D, Detection, GTObject, MorphGeometryOutput,  # noqa: E402
                         SCHEMA_VERSION, TrackedTarget, WarningDecision, WARNING_STATES,
                         frame_from_dict)
from src.scene_3d_open3d import (build_scene, export_plotly_html, export_ply,  # noqa: E402
                                 load_scene_config, render_video, STATE_COLORS,
                                 TRUCK_COLOR, ZONE_COLORS)

STUB_STAGES = ("detection", "morphology_geometry", "tracking", "warning_model")
RUNNER_VERSION = "member5-1.0"

# Column order of outputs/metrics.csv (blueprint section 7). Written without rows until the
# real modules exist; the header is the contract Member 4's evaluation fills in.
METRICS_COLUMNS = [
    "scene", "camera", "split", "condition", "range_bin_m", "n_frames", "n_instances",
    "position_mae_m", "zone_precision_left", "zone_recall_left", "zone_f1_left",
    "zone_precision_right", "zone_recall_right", "zone_f1_right",
    "speed_mae_mps", "risk_ttc_abs_err_s", "ttc_lt3s_precision", "ttc_lt3s_recall",
    "id_switches", "fragmentations", "flicker_per_min", "latency_frames",
    "false_alarms_per_min", "provenance", "note",
]
ABLATION_FILES = {
    "a1_raw_vs_kalman_speed.csv": ["scene", "camera", "split", "raw_speed_mae_mps",
                                   "kalman_speed_mae_mps", "n_tracks", "provenance", "note"],
    "a2_raw_vs_refined_anchor.csv": ["scene", "camera", "split", "anchor_err_raw_m",
                                     "anchor_err_refined_m", "n_objects", "provenance", "note"],
    "a3_rule_fsm_vs_markov.csv": ["scene", "camera", "split", "model", "flicker_per_min",
                                  "latency_frames", "false_alarms_per_min", "provenance", "note"],
    "a4_pipeline_vs_keypoint_baseline.csv": ["scene", "camera", "split", "predictor",
                                             "precision", "recall", "f1", "provenance", "note"],
    "a5_oracle_vs_detector.csv": ["scene", "camera", "split", "position_mae_oracle_m",
                                  "position_mae_detector_m", "n_pairs", "provenance", "note"],
    "a6_camera_perturbation.csv": ["scene", "camera", "split", "pitch_delta_deg",
                                   "height_delta_m", "position_shift_p95_m", "n_samples",
                                   "provenance", "note"],
}


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------
def log(message: str) -> None:
    print("[run_pipeline] %s" % message)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(payload, handle, indent=2)


def write_csv_header(path: Path, columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        handle.write(",".join(columns) + "\n")


def stable_track_id(track_id: str) -> int:
    """The schema wants an int track id; the dataset instance token is a hex string."""
    return int(hashlib.sha1(str(track_id).encode("utf-8")).hexdigest()[:6], 16)


# --------------------------------------------------------------------------------------
# Stage 1 - adapted frames (Member 1). Stub: read the frozen fixture.
# --------------------------------------------------------------------------------------
def load_fixture_frames(fixture_path: Path) -> List[Dict[str, Any]]:
    """Load AdaptedFrame records from the team's frozen fixture.

    The fixture is a JSON list, a JSON object with a ``frames`` list, or a single
    AdaptedFrame record. Records are validated through ``schemas.frame_from_dict`` so a
    contract change in the shared schema shows up here immediately.
    """
    with open(fixture_path, "r") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict) and "frames" in payload:
        records = payload["frames"]
    elif isinstance(payload, list):
        records = payload
    else:
        records = [payload]
    frames = []
    for record in records:
        frame: AdaptedFrame = frame_from_dict(record)
        frames.append(frame.to_dict())
    return frames


# --------------------------------------------------------------------------------------
# Stage 2 - detection (Member 3). Stub: oracle boxes from the ground truth.
# --------------------------------------------------------------------------------------
def stub_detect(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ground-truth 2D boxes stand in for the detector (oracle mode)."""
    detections: List[Dict[str, Any]] = []
    for obj in frame["gt_objects"]:
        if not obj.get("visible_in_camera") or obj.get("bbox_2d") is None:
            continue
        detections.append(Detection(
            label=obj["class_name"],
            score=1.0,
            bbox_xyxy=[float(v) for v in obj["bbox_2d"]],
            mask_path=None,
            truncated=bool(obj.get("truncated", False)),
            gt_track_id=obj["track_id"],
        ).to_dict())
    return detections


# --------------------------------------------------------------------------------------
# Stage 3 - morphology and geometry (Member 2). Stub: footprints from the ground truth.
# --------------------------------------------------------------------------------------
def stub_geometry(frame: Dict[str, Any], detections: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """MorphGeometryOutput built from the annotated boxes instead of refined masks."""
    by_track = {obj["track_id"]: obj for obj in frame["gt_objects"]}
    boxes, points, truncated, zones = [], [], [], []
    for detection in detections:
        obj = by_track.get(detection["gt_track_id"])
        if obj is None:
            continue
        boxes.append(Box3D(center_xyz=[float(obj["pos_xy"][0]), float(obj["pos_xy"][1]),
                                       float(obj["center_z"])],
                           size_wlh=[float(v) for v in obj["size_wlh"]],
                           yaw=float(obj["yaw"]), label=obj["class_name"]).to_dict())
        footprint = obj.get("footprint_xy") or []
        if footprint:
            centre = np.mean(np.asarray(footprint, dtype=float), axis=0)
            points.append([float(centre[0]), float(centre[1])])
        truncated.append(bool(obj.get("truncated", False)))
        zones.append(str(obj.get("zone", "none")))
    return MorphGeometryOutput(frame_id=frame["frame_id"], ground_points_xy=points,
                               truncated_flags=truncated, vehicle_3d_boxes=boxes,
                               zone_hits=zones).to_dict()


# --------------------------------------------------------------------------------------
# Stage 4 - tracking (Member 3). Stub: ground-truth positions and relative velocities.
# --------------------------------------------------------------------------------------
def stub_track(frame: Dict[str, Any], geometry: Dict[str, Any],
               detections: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """TrackedTarget records from the annotated kinematics (no Kalman smoothing yet)."""
    by_track = {obj["track_id"]: obj for obj in frame["gt_objects"]}
    targets: List[Dict[str, Any]] = []
    for box, zone, truncated, detection in zip(geometry["vehicle_3d_boxes"], geometry["zone_hits"],
                                               geometry["truncated_flags"], detections):
        obj = by_track.get(detection["gt_track_id"])
        if obj is None:
            continue
        velocity = obj.get("rel_vel_xy") or [0.0, 0.0]
        targets.append(TrackedTarget(
            track_id=stable_track_id(obj["track_id"]),
            label=obj["class_name"],
            pos_xy=[float(obj["pos_xy"][0]), float(obj["pos_xy"][1])],
            vel_xy=[float(velocity[0]), float(velocity[1])],
            box_3d=Box3D(**box),
            zone=zone,
            lateral_gap_m=obj.get("lateral_gap_m"),
            truncated=truncated,
            ttc_sec=obj.get("lateral_ttc_sec"),
            motion_state=str(obj.get("motion_state", "unknown")),
            lateral_ttc_sec=obj.get("lateral_ttc_sec"),
            longitudinal_ttc_sec=obj.get("longitudinal_ttc_sec"),
            risk_ttc_sec=obj.get("risk_ttc_sec"),
        ).to_dict())
    return targets


# --------------------------------------------------------------------------------------
# Stage 5 - warning model (Member 4). Stub: the deterministic rule, no Markov model.
# --------------------------------------------------------------------------------------
def zone_of(pos_xy: Sequence[float], cfg: Dict[str, Any]) -> str:
    """Geometric zone membership of a ground point (stub replacement for Member 2's polygons)."""
    x, y = float(pos_xy[0]), float(pos_xy[1])
    for side in ("left", "right"):
        polygon = cfg["zones"][side]
        xs = [float(p[0]) for p in polygon]
        ys = [float(p[1]) for p in polygon]
        if min(xs) <= x <= max(xs) and min(ys) <= y <= max(ys):
            return side
    return "none"


def zone_distance(pos_xy: Sequence[float], side: str, cfg: Dict[str, Any]) -> float:
    """Distance from a ground point to the nearest edge of one zone polygon."""
    x, y = float(pos_xy[0]), float(pos_xy[1])
    polygon = cfg["zones"][side]
    best = float("inf")
    for index, (ax, ay) in enumerate(polygon):
        bx, by = polygon[(index + 1) % len(polygon)]
        ax, ay, bx, by = float(ax), float(ay), float(bx), float(by)
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        t = 0.0 if length_sq == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length_sq))
        best = min(best, math.hypot(x - (ax + t * dx), y - (ay + t * dy)))
    return best


def stub_warning(targets: Sequence[Dict[str, Any]], frame: Dict[str, Any],
                 cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Rule-based WarningDecision (blueprint section 1) with the parked cap applied.

    This is a deliberate stand-in for ``src/warning_model.py``: it applies the published
    rules directly, with no HMM, no dwell/hysteresis and no threshold tuning.
    """
    critical_ttc = float(cfg.get("ground_truth", {}).get("critical_ttc_s", 2.0))
    monitor_distance = float(cfg.get("ground_truth", {}).get("monitor_distance_m", 2.0))
    states: List[str] = []
    active_zones: List[str] = []
    ttcs: List[float] = []
    ids: List[int] = []
    for target in targets:
        zone = zone_of(target["pos_xy"], cfg)
        target["zone"] = zone
        risk_ttc = target.get("risk_ttc_sec")
        parked = target.get("motion_state") == "parked"
        if zone in ("left", "right"):
            active_zones.append(zone)
            if risk_ttc is not None and risk_ttc < critical_ttc and not parked:
                state = "CRITICAL"
            else:
                state = "WARNING"
        elif risk_ttc is not None and min(zone_distance(target["pos_xy"], side, cfg)
                                          for side in ("left", "right")) <= monitor_distance:
            state = "MONITOR"
        else:
            state = "CLEAR"
        if parked and WARNING_STATES.index(state) > WARNING_STATES.index("MONITOR"):
            state = "MONITOR"  # parked vehicles never exceed MONITOR in the capped state
        target["warning_state"] = state
        states.append(state)
        if risk_ttc is not None:
            ttcs.append(float(risk_ttc))
        ids.append(target["track_id"])
    frame_state = max(states, key=WARNING_STATES.index) if states else "CLEAR"
    probabilities = {state: 0.0 for state in WARNING_STATES}
    for state in states:
        probabilities[state] += 1.0 / max(len(states), 1)
    if not states:
        probabilities["CLEAR"] = 1.0
    return WarningDecision(
        frame_id=frame["frame_id"],
        state=frame_state,
        state_probs={k: round(v, 4) for k, v in probabilities.items()},
        active_zones=sorted(set(active_zones)),
        min_ttc_sec=min(ttcs) if ttcs else None,
        target_ids=ids,
    ).to_dict()


# --------------------------------------------------------------------------------------
# Demo sequence: the fixture holds one keyframe, so the runner rolls it forward.
# --------------------------------------------------------------------------------------
def roll_sequence(frame: Dict[str, Any], n_frames: int, dt_s: float) -> List[Dict[str, Any]]:
    """Repeat one adapted frame as a short sequence, moving each target along its velocity.

    nuScenes keyframes are 0.5 s apart and the fixture holds a single frame, so a demo
    sequence has to be produced from it. Every frame after the first is therefore a
    projection, not a measurement, and the pipeline marks the run ``synthetic_sequence``.
    Positions are clipped to the annotated maximum range so nothing drifts off the scene.
    """
    frames = []
    for step in range(n_frames):
        clone = json.loads(json.dumps(frame))
        # The rolled frames come from one keyframe, so the frame id has to be made unique:
        # the app merges tracks.json and warnings.json on it.
        clone["frame_id"] = "%s#%02d" % (frame["frame_id"], step)
        clone["frame_index"] = int(frame["frame_index"]) + step
        clone["timestamp_us"] = int(frame["timestamp_us"]) + int(round(step * dt_s * 1e6))
        clone["time_s"] = round(float(frame["time_s"]) + step * dt_s, 3)
        for obj in clone["gt_objects"]:
            velocity = obj.get("rel_vel_xy") or [0.0, 0.0]
            obj["pos_xy"] = [round(float(obj["pos_xy"][0]) + float(velocity[0]) * step * dt_s, 4),
                             round(float(obj["pos_xy"][1]) + float(velocity[1]) * step * dt_s, 4)]
            footprint = obj.get("footprint_xy") or []
            obj["footprint_xy"] = [[round(float(p[0]) + float(velocity[0]) * step * dt_s, 4),
                                    round(float(p[1]) + float(velocity[1]) * step * dt_s, 4)]
                                   for p in footprint]
        frames.append(clone)
    return frames


# --------------------------------------------------------------------------------------
# 2D outputs
# --------------------------------------------------------------------------------------
def render_overlay(frame: Dict[str, Any], targets: Sequence[Dict[str, Any]], out_path: Path) -> None:
    """Camera overlay: boxes, track ids and state colours on a stub canvas.

    The nuScenes images are not in the repository (the dataset is never committed), so the
    canvas is drawn empty and labelled. When Member 3's detector is wired in, this function
    receives the real image and only the drawing changes.
    """
    import cv2

    width, height = int(frame["image_size"][0]), int(frame["image_size"][1])
    scale = 960.0 / max(width, 1)
    canvas = np.full((int(height * scale), int(width * scale), 3), 32, np.uint8)
    cv2.putText(canvas, "STUB OVERLAY - no dataset image in the repository", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(canvas, "%s | %s | t=%.2f s" % (frame["scene"], frame["camera"], frame["time_s"]),
                (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
    by_track = {stable_track_id(obj["track_id"]): obj for obj in frame["gt_objects"]}
    for target in targets:
        obj = by_track.get(target["track_id"])
        if obj is None or obj.get("bbox_2d") is None:
            continue
        colour = STATE_COLORS.get(target.get("warning_state", "CLEAR"), STATE_COLORS["CLEAR"])
        bgr = (int(colour[2] * 255), int(colour[1] * 255), int(colour[0] * 255))
        x1, y1, x2, y2 = [int(round(v * scale)) for v in obj["bbox_2d"]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), bgr, 2)
        # Label only the vehicles that matter - inside a zone, or not CLEAR. Labelling all
        # 46 annotations turns the frame into unreadable text.
        if target.get("zone", "none") != "none" or target.get("warning_state", "CLEAR") != "CLEAR":
            cv2.putText(canvas, "%d %s" % (target["track_id"], target.get("warning_state", "")),
                        (x1 + 2, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def render_bev(frame: Dict[str, Any], targets: Sequence[Dict[str, Any]], cfg: Dict[str, Any],
               out_path: Path, state: str = "") -> None:
    """Bird's-eye view: truck, blind-spot polygons, footprints and trails."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    fig, ax = plt.subplots(figsize=(6, 5.2), dpi=110)
    truck = cfg["truck"]
    length, width = float(truck["length_m"]), float(truck["width_m"])
    overhang = float(truck.get("rear_overhang_m", 0.0))
    ax.add_patch(MplPolygon([(-overhang, -width / 2), (length - overhang, -width / 2),
                             (length - overhang, width / 2), (-overhang, width / 2)],
                            closed=True, facecolor=TRUCK_COLOR, alpha=0.85, edgecolor="0.1"))
    for side in ("left", "right"):
        polygon = np.asarray(cfg["zones"][side], dtype=float)
        ax.add_patch(MplPolygon(polygon, closed=True, facecolor=ZONE_COLORS[side], alpha=0.18,
                                edgecolor=ZONE_COLORS[side]))
    for target in targets:
        obj = next((o for o in frame["gt_objects"]
                    if stable_track_id(o["track_id"]) == target["track_id"]), None)
        if obj is None:
            continue
        colour = STATE_COLORS.get(target.get("warning_state", "CLEAR"), STATE_COLORS["CLEAR"])
        footprint = obj.get("footprint_xy")
        if footprint:
            ax.add_patch(MplPolygon(np.asarray(footprint, dtype=float), closed=True,
                                    facecolor=colour, alpha=0.55, edgecolor=colour))
        ax.plot(obj["pos_xy"][1], obj["pos_xy"][0], "o", color=colour, ms=3)
        ax.annotate(str(target["track_id"]), (obj["pos_xy"][1], obj["pos_xy"][0]),
                    fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.axhline(0, color="0.7", lw=0.6)
    ax.axvline(0, color="0.7", lw=0.6)
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 13)
    ax.set_xlabel("Y left (m)")
    ax.set_ylabel("X forward (m)")
    ax.set_aspect("equal")
    ax.set_title("BEV · t = %.2f s · state %s" % (frame["time_s"], state or "n/a"), fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------
def run_one(scene: str, camera: str, frames: List[Dict[str, Any]], out_root: Path,
            cfg: Dict[str, Any], provenance: str, make_video: bool, make_html: bool,
            fps: int) -> Dict[str, Any]:
    """Run every stage for one scene and camera and write the outputs/ layout."""
    target_dir = out_root / scene / camera
    (target_dir / "overlay_frames").mkdir(parents=True, exist_ok=True)
    (target_dir / "bev").mkdir(parents=True, exist_ok=True)

    track_frames: List[Dict[str, Any]] = []
    warning_frames: List[Dict[str, Any]] = []
    scene_frames: List[Dict[str, Any]] = []
    trails: Dict[str, List[List[float]]] = {}

    for index, frame in enumerate(frames):
        detections = stub_detect(frame)
        geometry = stub_geometry(frame, detections)
        targets = stub_track(frame, geometry, detections)
        decision = stub_warning(targets, frame, cfg)
        for target in targets:
            trail = trails.setdefault(str(target["track_id"]), [])
            trail.append([float(target["pos_xy"][0]), float(target["pos_xy"][1])])
        render_overlay(frame, targets, target_dir / "overlay_frames" / ("%03d.jpg" % index))
        render_bev(frame, targets, cfg, target_dir / "bev" / ("%03d.png" % index),
                   state=decision["state"])
        track_frames.append({"frame_id": frame["frame_id"], "time_s": frame["time_s"],
                             "targets": [{key: value for key, value in target.items()
                                          if key in TrackedTarget.__dataclass_fields__}
                                         for target in targets]})
        warning_frames.append(decision)
        scene_frames.append({
            "frame_id": frame["frame_id"],
            "scene": scene,
            "camera": camera,
            "time_s": frame["time_s"],
            "ego_speed_mps": frame.get("ego_speed_mps"),
            "warning_state": decision["state"],
            "provenance": provenance,
            "targets": [dict(target, warning_state=target.get("warning_state", "CLEAR"))
                        for target in targets],
            "trails": {track: list(points) for track, points in trails.items()},
        })

    header = {"provenance": provenance, "stub_stages": list(STUB_STAGES),
              "schema_version": SCHEMA_VERSION, "runner_version": RUNNER_VERSION,
              "scene": scene, "camera": camera, "n_frames": len(frames),
              "synthetic_sequence": True,
              "note": "Stub run: detection, geometry, tracking and warning stages are "
                      "placeholders driven by fixtures; replace them with the owning "
                      "member's module to get results."}
    write_json(target_dir / "tracks.json", dict(header, frames=track_frames))
    write_json(target_dir / "warnings.json", dict(header, frames=warning_frames))

    scenes = [build_scene(state, cfg) for state in scene_frames]
    written = {"tracks": str(target_dir / "tracks.json"),
               "warnings": str(target_dir / "warnings.json"),
               "overlay_frames": len(frames), "bev": len(frames)}
    if make_html:
        written["scene3d_html"] = export_plotly_html(scenes, target_dir / "scene3d.html")
    written["scene3d_ply"] = export_ply(scenes[-1], target_dir / "scene3d_last_frame.ply")
    if make_video:
        try:
            written["scene3d_mp4"] = render_video(scenes, target_dir / "scene3d.mp4", fps=fps)
        except Exception as error:  # OpenCV or the renderer may be missing on a bare machine
            log("video skipped: %s" % error)
            written["scene3d_mp4"] = None
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the blind-spot pipeline end to end (Member 5).")
    parser.add_argument("--scene", default=None, help="scene name; default: the fixture's scene")
    parser.add_argument("--camera", default=None, help="camera name; default: the fixture's camera")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "outputs"),
                        help="root of the outputs/ layout (default: outputs/)")
    parser.add_argument("--fixture", default=str(REPO_ROOT / "fixtures" / "adapted_frame_example.json"),
                        help="AdaptedFrame fixture used by the stub stages")
    parser.add_argument("--frames", type=int, default=12, help="frames in the demo sequence")
    parser.add_argument("--dt-s", type=float, default=0.5, help="time between demo frames (s)")
    parser.add_argument("--fps", type=int, default=8, help="frame rate of scene3d.mp4")
    parser.add_argument("--no-video", action="store_true", help="skip scene3d.mp4")
    parser.add_argument("--no-html", action="store_true", help="skip scene3d.html")
    parser.add_argument("--provenance", default="fixture",
                        choices=["fixture", "synthetic", "real"],
                        help="stamp written into every artifact")
    parser.add_argument("--synthetic", action="store_true",
                        help="write below outputs/synthetic_runs/ instead of outputs/")
    args = parser.parse_args(argv)

    fixture = Path(args.fixture)
    if not fixture.exists():
        parser.error("fixture not found: %s" % fixture)
    cfg = load_scene_config()
    frames = load_fixture_frames(fixture)
    if not frames:
        parser.error("the fixture holds no AdaptedFrame records")
    scene = args.scene or frames[0]["scene"]
    camera = args.camera or frames[0]["camera"]
    frames = [f for f in frames if f["scene"] == scene and f["camera"] == camera]
    if not frames:
        parser.error("no frame for scene %s and camera %s in %s" % (scene, camera, fixture))

    out_root = Path(args.out_dir)
    index_path = out_root / "index.json"
    if (not args.synthetic and args.provenance != "real" and index_path.exists()
            and json.loads(index_path.read_text()).get("provenance") == "real"):
        parser.error("%s holds real results; this stub runner will not overwrite them "
                     "(choose another --out-dir)" % out_root)
    if args.synthetic and "synthetic_runs" not in out_root.parts:
        out_root = out_root / "synthetic_runs"
    sequence = roll_sequence(frames[0], max(1, args.frames), args.dt_s)

    log("scene %s camera %s | %d frame(s) in the fixture -> %d demo frames"
        % (scene, camera, len(frames), len(sequence)))
    written = run_one(scene, camera, sequence, out_root, cfg, args.provenance,
                      make_video=not args.no_video, make_html=not args.no_html, fps=args.fps)

    write_csv_header(out_root / "metrics.csv", METRICS_COLUMNS)
    for name, columns in ABLATION_FILES.items():
        write_csv_header(out_root / "ablations" / name, columns)
    index_path = out_root / "index.json"
    runs = []
    if index_path.exists():
        try:
            runs = json.loads(index_path.read_text()).get("runs", [])
        except Exception:
            runs = []
    runs = [run for run in runs if not (run["scene"] == scene and run["camera"] == camera)]
    runs.append({"scene": scene, "camera": camera, "n_frames": len(sequence),
                 "provenance": args.provenance, "path": "%s/%s" % (scene, camera)})
    write_json(index_path, {"provenance": args.provenance, "runner_version": RUNNER_VERSION,
                            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "stub_stages": list(STUB_STAGES), "runs": runs})
    (out_root / "README.md").write_text(OUTPUTS_README % {"provenance": args.provenance})
    for key, value in written.items():
        log("%-16s %s" % (key, value))
    log("done: %s" % out_root)
    return 0


OUTPUTS_README = """# outputs/

Written by `scripts/run_pipeline.py`. This folder is generated, not authored: it is
gitignored except for this file and `.gitkeep`.

Provenance of the current contents: **%(provenance)s**. A `fixture` run means the detector,
geometry, tracking and warning stages were the stub stages in `scripts/run_pipeline.py`,
driven by the team's frozen fixtures. No number here is a result. `metrics.csv` and
`ablations/*.csv` are written with their headers only, because metrics need the real
modules.

Layout (blueprint section 3, "Output layout"):

```
outputs/
  index.json                     runs the web app can open
  metrics.csv                    per scene / range bin / condition metrics (Member 4)
  ablations/a1..a6*.csv          ablation tables (Members 1-4)
  <scene>/<camera>/
    overlay_frames/NNN.jpg       annotated camera frames (Member 3's detector output)
    bev/NNN.png                  bird's-eye view per frame (Member 2)
    tracks.json                  TrackedTarget per frame (Member 3)
    warnings.json                WarningDecision per frame (Member 4)
    scene3d.html                 interactive 3D scene, whole sequence (Member 5)
    scene3d_last_frame.ply       geometry export, no display needed (Member 5)
    scene3d.mp4                  rendered 3D video (Member 5)
```
"""


if __name__ == "__main__":
    raise SystemExit(main())
