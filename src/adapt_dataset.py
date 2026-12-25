"""Adapt nuScenes to the virtual truck frame and generate ground truth.

Pipeline
--------
1. Estimate the road height in the ego frame from annotated vehicles.
2. Define the truck frame (origin on the road under the virtual rear axle).
3. For each scene and camera, walk the camera frames (keyframes at 2 Hz and, optionally,
   sweeps at about 12 Hz). Ground truth at sweep times is interpolated between the two
   surrounding keyframe annotations.
4. For every annotated vehicle compute pose, velocity relative to the truck, zone
   membership, lateral gap, time to contact, 2D box and a rule-based warning state.
5. Write one JSON-lines file per scene and camera plus calibration, visibility masks,
   a scene summary and a manifest.
"""
import datetime
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from .nuscenes_tables import NuScenesTables
from .schemas import SCHEMA_VERSION, AdaptedFrame, GTObject
from .truck_frame import (box_corners, footprint_corners, invert_T, make_T, project_box,
                          quat_slerp, quat_to_rot, yaw_from_rot)
from .provenance import assert_isolated_output, stamp_table
from .zones import (assess_zone_relation, build_zones, compute_visibility, max_state,
                    object_warning_state, truck_body_polygon)

CODE_VERSION = "member1-2.0"


# ------------------------------------------------------------------ small helpers
def _clean(obj: Any, nd: int = 4) -> Any:
    """Round floats and replace non-finite values by None so that the output is valid JSON."""
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return round(f, nd) if math.isfinite(f) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist(), nd)
    if isinstance(obj, dict):
        return {k: _clean(v, nd) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v, nd) for v in obj]
    return obj


def write_json(path: Path, obj: Any, indent: Optional[int] = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_clean(obj), f, indent=indent)


def read_json(path: Path) -> Any:
    with open(path, "r") as f:
        return json.load(f)


@dataclass
class BoxState:
    """An annotated box in the global frame at one instant."""
    center: np.ndarray
    R: np.ndarray
    size_wlh: np.ndarray
    vel: np.ndarray                  # global frame, may contain NaN
    instance_token: str
    category_name: str
    class_name: str
    attributes: List[str]
    visibility: str
    num_lidar_pts: int
    annotation_token: Optional[str]
    interpolated: bool


class SceneBoxes:
    """Boxes of one scene at keyframes and, by interpolation, at any time in between."""

    def __init__(self, tables: NuScenesTables, samples: List[Dict[str, Any]], cfg: Dict[str, Any]):
        self.tables = tables
        self.samples = samples
        self.cfg = cfg
        self.classes = cfg["classes"]
        self.max_dt = cfg["ground_truth"]["velocity_max_time_diff_s"]
        self.sample_ts = np.array([s["timestamp"] for s in samples], dtype=float)
        self._anns: Dict[int, Dict[str, Dict[str, Any]]] = {}
        self._key: Dict[int, List[BoxState]] = {}

    def _anns_at(self, k: int) -> Dict[str, Dict[str, Any]]:
        if k not in self._anns:
            out = {}
            for ann in self.tables.anns_by_sample.get(self.samples[k]["token"], []):
                if self.tables.category_name(ann) in self.classes:
                    out[ann["instance_token"]] = ann
            self._anns[k] = out
        return self._anns[k]

    def _meta(self, ann: Dict[str, Any]) -> Tuple[str, str, List[str], str, int]:
        cat = self.tables.category_name(ann)
        return (cat, self.classes[cat], self.tables.attribute_names(ann),
                self.tables.visibility_level(ann), int(ann.get("num_lidar_pts", 0)))

    def keyframe_boxes(self, k: int) -> List[BoxState]:
        if k not in self._key:
            boxes = []
            for inst, ann in self._anns_at(k).items():
                cat, cls, attrs, vis, npts = self._meta(ann)
                boxes.append(BoxState(
                    center=np.array(ann["translation"], dtype=float),
                    R=quat_to_rot(ann["rotation"]),
                    size_wlh=np.array(ann["size"], dtype=float),
                    vel=self.tables.box_velocity(ann["token"], self.max_dt),
                    instance_token=inst, category_name=cat, class_name=cls, attributes=attrs,
                    visibility=vis, num_lidar_pts=npts, annotation_token=ann["token"],
                    interpolated=False))
            self._key[k] = boxes
        return self._key[k]

    def interpolated_boxes(self, k: int, t_us: float) -> List[BoxState]:
        """Boxes at time t between keyframes k and k+1 (instances present in both)."""
        t0, t1 = self.sample_ts[k], self.sample_ts[k + 1]
        a = (t_us - t0) / (t1 - t0)
        dt = (t1 - t0) * 1e-6
        anns0, anns1 = self._anns_at(k), self._anns_at(k + 1)
        boxes = []
        for inst, a0 in anns0.items():
            a1 = anns1.get(inst)
            if a1 is None:
                continue
            c0 = np.array(a0["translation"], dtype=float)
            c1 = np.array(a1["translation"], dtype=float)
            q = quat_slerp(a0["rotation"], a1["rotation"], a)
            size = (1 - a) * np.array(a0["size"], dtype=float) + a * np.array(a1["size"], dtype=float)
            vel = (c1 - c0) / dt if dt <= self.max_dt else np.full(3, np.nan)
            cat, cls, attrs, vis, npts = self._meta(a0)
            boxes.append(BoxState(
                center=(1 - a) * c0 + a * c1, R=quat_to_rot(q), size_wlh=size, vel=vel,
                instance_token=inst, category_name=cat, class_name=cls, attributes=attrs,
                visibility=vis, num_lidar_pts=npts, annotation_token=None, interpolated=True))
        return boxes


def ego_velocity(translations: np.ndarray, timestamps_us: np.ndarray) -> np.ndarray:
    """Global-frame ego velocity from poses: centred differences, one-sided at the ends."""
    n = len(translations)
    vel = np.full((n, 3), np.nan)
    if n < 2:
        return vel
    t = timestamps_us * 1e-6
    for i in range(n):
        lo, hi = max(i - 1, 0), min(i + 1, n - 1)
        dt = t[hi] - t[lo]
        if dt > 0:
            vel[i] = (translations[hi] - translations[lo]) / dt
    return vel


def ego_yaw_rates(rotations: Sequence[Sequence[float]], timestamps_us: np.ndarray) -> np.ndarray:
    """Ego yaw rate in rad/s from pose quaternions [w, x, y, z]: centred differences, one-sided at the ends.

    Positive means turning left (counter-clockwise seen from above). Zero when there is only one pose.
    """
    n = len(rotations)
    rate = np.zeros(n)
    if n < 2:
        return rate
    yaw = np.unwrap([yaw_from_rot(quat_to_rot(q)) for q in rotations])
    t = np.asarray(timestamps_us, dtype=float) * 1e-6
    for i in range(n):
        lo, hi = max(i - 1, 0), min(i + 1, n - 1)
        dt = t[hi] - t[lo]
        if dt > 0:
            rate[i] = (yaw[hi] - yaw[lo]) / dt
    return rate


# ------------------------------------------------------------------ ground plane
def estimate_ground_offset(tables: NuScenesTables, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Height of the road surface in the ego frame, from the bottom of annotated vehicles.

    For every annotated vehicle within a modest range the bottom face height in the ego
    frame is center_z - height / 2. The median over all keyframes is a robust estimate.
    """
    gcfg = cfg["ground_truth"]
    max_r = gcfg["ground_estimate_max_range_m"]
    channel = cfg["cameras"][0]
    vals = []
    for scene in tables.scenes():
        for sample in tables.scene_samples(scene):
            sd_tok = tables.keyframe_sd.get((sample["token"], channel))
            if sd_tok is None:
                continue
            ego = tables.get("ego_pose", tables.get("sample_data", sd_tok)["ego_pose_token"])
            R_eg = quat_to_rot(ego["rotation"]).T
            t_ego = np.array(ego["translation"], dtype=float)
            for ann in tables.anns_by_sample.get(sample["token"], []):
                if tables.category_name(ann) not in cfg["classes"]:
                    continue
                c = R_eg @ (np.array(ann["translation"], dtype=float) - t_ego)
                if math.hypot(c[0], c[1]) > max_r:
                    continue
                vals.append(c[2] - ann["size"][2] / 2.0)
    if not vals:
        return {"n": 0, "median_m": 0.0, "mean_m": 0.0, "q25_m": 0.0, "q75_m": 0.0, "values": []}
    v = np.array(vals)
    return {"n": int(len(v)), "median_m": float(np.median(v)), "mean_m": float(v.mean()),
            "q25_m": float(np.percentile(v, 25)), "q75_m": float(np.percentile(v, 75)),
            "values": v.tolist()}


def truck_origin_in_ego(cfg: Dict[str, Any], ground_estimate: Dict[str, Any]) -> np.ndarray:
    t = cfg["truck"]
    g = ground_estimate["median_m"] if t["ground_offset_mode"] == "auto" else t["ground_offset_manual_m"]
    return np.array([t["origin_in_ego_xy_m"][0], t["origin_in_ego_xy_m"][1], g], dtype=float)


def camera_calibration(tables: NuScenesTables, cs_token: str, origin_in_ego: np.ndarray
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """Intrinsics K and the camera-to-truck transform for a calibrated sensor."""
    cs = tables.get("calibrated_sensor", cs_token)
    K = np.array(cs["camera_intrinsic"], dtype=float)
    T_ego_cam = make_T(quat_to_rot(cs["rotation"]), cs["translation"])
    T_truck_ego = make_T(np.eye(3), -origin_in_ego)
    return K, T_truck_ego @ T_ego_cam


# ------------------------------------------------------------------ motion state
ATTRIBUTE_STATES = {"vehicle.parked": "parked", "vehicle.stopped": "stopped", "vehicle.moving": "moving"}
STATE_PRIORITY = ("moving", "stopped", "unknown", "parked")   # tie-break order for track-level states


def derive_motion_state(attributes: List[str], world_speed: Optional[float],
                        threshold_mps: float) -> Tuple[str, str]:
    """Motion state of a vehicle and where it came from.

    Dataset attributes win (vehicle.parked, vehicle.stopped, vehicle.moving). Classes without
    those attributes (for example cycle.with_rider) use the world speed: at or above the
    threshold the vehicle is moving, below it stopped. Without a velocity the state is unknown.
    """
    for name, state in ATTRIBUTE_STATES.items():
        if name in attributes:
            return state, "attribute"
    if world_speed is None:
        return "unknown", "none"
    return ("moving" if world_speed >= threshold_mps else "stopped"), "ground_speed"


def camera_role(cfg: Dict[str, Any], channel: str) -> str:
    """primary or auxiliary, from the configuration."""
    if channel in cfg["cameras"]:
        return "primary"
    if channel in cfg["auxiliary_cameras"]:
        return "auxiliary"
    raise KeyError("Camera %s is neither primary nor auxiliary in the configuration" % channel)


def all_cameras(cfg: Dict[str, Any]) -> List[str]:
    """Primary cameras followed by the auxiliary cameras."""
    return list(cfg["cameras"]) + list(cfg["auxiliary_cameras"])


# ------------------------------------------------------------------ per-frame ground truth
def build_gt_objects(boxes: List[BoxState], ego_R: np.ndarray, ego_t: np.ndarray, ego_vel: np.ndarray,
                     origin_in_ego: np.ndarray, K: np.ndarray, T_truck_cam: np.ndarray,
                     image_size, zones: Dict[str, Polygon], body: Polygon,
                     cfg: Dict[str, Any], ego_omega: float = 0.0) -> List[GTObject]:
    """Ground-truth records of all annotated vehicles within range, seen from one camera frame.

    rel_vel_xy is the velocity of the vehicle relative to the truck body at the vehicle's position,
    in truck axes. Besides the ego translation it removes the velocity the body point has because the
    truck turns (ego_omega, rad/s): omega times the distance from the ego origin, which is up to
    about 1 m/s at 5 m during a normal turn and matters most for the lateral closing speed.
    """
    gcfg = cfg["ground_truth"]
    R_eg = ego_R.T
    T_cam_truck = invert_T(T_truck_cam)
    out: List[GTObject] = []
    for b in boxes:
        c_truck = R_eg @ (b.center - ego_t) - origin_in_ego
        rng = math.hypot(c_truck[0], c_truck[1])
        if rng > gcfg["max_range_m"]:
            continue
        R_truck = R_eg @ b.R
        yaw = yaw_from_rot(R_truck)
        vel_rel = R_eg @ (b.vel - ego_vel)
        r_ego = c_truck[:2] + origin_in_ego[:2]                     # from the ego origin, which the ego velocity belongs to
        vel_rel[:2] = vel_rel[:2] + ego_omega * np.array([r_ego[1], -r_ego[0]])
        rel_vel_xy = vel_rel[:2] if np.all(np.isfinite(vel_rel[:2])) else None
        world_speed = float(np.linalg.norm(b.vel[:2])) if np.all(np.isfinite(b.vel[:2])) else None
        motion, motion_src = derive_motion_state(b.attributes, world_speed,
                                                 gcfg["moving_speed_threshold_mps"])

        fp = footprint_corners(c_truck[:2], b.size_wlh, yaw)
        footprint = Polygon(fp)
        rel = assess_zone_relation(footprint, rel_vel_xy, zones, body, motion, gcfg)

        proj = project_box(K, T_cam_truck, box_corners(c_truck, b.size_wlh, R_truck),
                           image_size, gcfg["near_plane_m"])
        visible = bool(proj["bbox_clipped"] is not None
                       and proj["clipped_area"] >= gcfg["min_bbox_area_px"])
        truncation = float(proj["truncation"])
        truncated = bool(visible and truncation >= gcfg["truncation_threshold"])
        bottom_clipped = bool(visible and proj["bbox_clipped"][3] >= image_size[1] - gcfg["bottom_clip_tolerance_px"])
        # An object counts as being inside the zone for this camera only if the camera sees it.
        zone_visible = rel["zone"] if visible else "none"
        state, state_uncapped = object_warning_state(visible, zone_visible, rel["zone_distance_m"],
                                                     rel["risk_ttc_sec"], motion, gcfg)
        out.append(GTObject(
            track_id=b.instance_token, class_name=b.class_name, category_name=b.category_name,
            attributes=b.attributes, is_parked=motion == "parked",
            nusc_visibility=b.visibility, num_lidar_pts=b.num_lidar_pts,
            pos_xy=[float(c_truck[0]), float(c_truck[1])], center_z=float(c_truck[2]),
            size_wlh=[float(v) for v in b.size_wlh], yaw=float(yaw),
            footprint_xy=fp.tolist(), range_m=float(rng),
            rel_vel_xy=None if rel_vel_xy is None else [float(v) for v in rel_vel_xy],
            zone=rel["zone"], zone_visible=zone_visible, zone_distance_m=rel["zone_distance_m"],
            lateral_gap_m=rel["lateral_gap_m"], closing_speed_mps=rel["closing_speed_mps"],
            ttc_sec=rel["lateral_ttc_sec"], visible_in_camera=visible,
            bbox_2d=proj["bbox_clipped"] if visible else None,
            truncation=truncation, truncated=truncated, warning_state=state,
            is_interpolated=b.interpolated, annotation_token=b.annotation_token,
            motion_state=motion, motion_state_source=motion_src, world_speed_mps=world_speed,
            lateral_ttc_sec=rel["lateral_ttc_sec"], longitudinal_ttc_sec=rel["longitudinal_ttc_sec"],
            risk_ttc_sec=rel["risk_ttc_sec"], ttc_na_reason=rel["ttc_na_reason"],
            overlaps_truck_body=rel["overlaps_truck_body"], bottom_clipped=bottom_clipped,
            range_reliable=None, warning_state_uncapped=state_uncapped))
    return out


def zone_occupancy(objs: List[GTObject], motion: Optional[str] = None) -> Dict[str, bool]:
    """True per side when a camera-visible vehicle (optionally with the given motion state) is inside."""
    return {s: any(o.visible_in_camera and o.zone_visible == s and (motion is None or o.motion_state == motion)
                   for o in objs) for s in ("left", "right")}


# ------------------------------------------------------------------ scene processing
def scene_flags(scene: Dict[str, Any]) -> Dict[str, bool]:
    desc = scene.get("description", "").lower()
    return {"night": "night" in desc, "rain": "rain" in desc}


def process_scene_camera(tables: NuScenesTables, scene: Dict[str, Any], samples: List[Dict[str, Any]],
                         scene_boxes: SceneBoxes, channel: str, cfg: Dict[str, Any],
                         origin_in_ego: np.ndarray, zones: Dict[str, Polygon], body: Polygon,
                         include_sweeps: bool, out_path: Path, split_map: Dict[str, str],
                         stats: Dict[str, Any]) -> Dict[str, Any]:
    """Write the JSON-lines file for one scene and camera. Returns calibration and visibility data."""
    chain = tables.camera_chain(samples, channel)
    ego_recs = [tables.get("ego_pose", sd["ego_pose_token"]) for sd in chain]
    ego_t = np.array([e["translation"] for e in ego_recs], dtype=float)
    ts = np.array([sd["timestamp"] for sd in chain], dtype=float)
    ego_v = ego_velocity(ego_t, ts)
    ego_w = ego_yaw_rates([e["rotation"] for e in ego_recs], ts)
    side = cfg["camera_side"][channel]
    role = camera_role(cfg, channel)
    gcfg = cfg["ground_truth"]
    cell = cfg["zones"]["visibility_cell_m"]
    min_depth = cfg["zones"]["visibility_min_depth_m"]

    first = chain[0]
    K0, T0 = camera_calibration(tables, first["calibrated_sensor_token"], origin_in_ego)
    image_size = [int(first["width"]), int(first["height"])]
    ref_h = cfg["zones"]["visibility_ref_height_m"]
    grids = {s: compute_visibility(zones[s], K0, T0, image_size, cell, min_depth, ref_h) for s in zones}

    calib_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with open(out_path, "w") as f:
        for i, sd in enumerate(chain):
            is_key = bool(sd["is_key_frame"])
            if is_key:
                k = next(j for j, s in enumerate(samples) if s["token"] == sd["sample_token"])
                boxes = scene_boxes.keyframe_boxes(k)
            else:
                if not include_sweeps:
                    continue
                k = int(np.searchsorted(scene_boxes.sample_ts, sd["timestamp"], side="right") - 1)
                if k < 0 or k + 1 >= len(samples):
                    stats["frames_without_gt"] += 1
                    continue
                boxes = scene_boxes.interpolated_boxes(k, sd["timestamp"])

            cs_tok = sd["calibrated_sensor_token"]
            if cs_tok not in calib_cache:
                calib_cache[cs_tok] = camera_calibration(tables, cs_tok, origin_in_ego)
            K, T_truck_cam = calib_cache[cs_tok]
            ego = ego_recs[i]
            ego_R = quat_to_rot(ego["rotation"])
            objs = build_gt_objects(boxes, ego_R, ego_t[i], ego_v[i], origin_in_ego, K, T_truck_cam,
                                    [int(sd["width"]), int(sd["height"])], zones,
                                    body, cfg, ego_omega=float(ego_w[i]))
            speed = float(np.linalg.norm(ego_v[i][:2])) if np.all(np.isfinite(ego_v[i][:2])) else None
            frame = AdaptedFrame(
                frame_id="%s__%s__%d" % (scene["name"], channel, sd["timestamp"]),
                dataset=cfg["dataset"]["name"], scene=scene["name"], camera=channel, side=side,
                frame_index=i, timestamp_us=int(sd["timestamp"]),
                time_s=float((sd["timestamp"] - ts[0]) * 1e-6), is_keyframe=is_key,
                image_path=sd["filename"], image_size=[int(sd["width"]), int(sd["height"])],
                K=K.tolist(), T_truck_cam=T_truck_cam.tolist(),
                camera_height_m=float(T_truck_cam[2, 3]),
                split=split_map.get(scene["name"], "unassigned"), ego_speed_mps=speed,
                gt_objects=objs,
                gt_warning_state=max_state([o.warning_state for o in objs]),
                zone_occupied=zone_occupancy(objs),
                visibility_key="%s|%s" % (scene["name"], channel),
                camera_role=role, is_flipped=False,
                zone_occupied_moving=zone_occupancy(objs, "moving"),
                zone_occupied_stopped=zone_occupancy(objs, "stopped"),
                zone_occupied_parked=zone_occupancy(objs, "parked"),
                gt_warning_state_uncapped=max_state([o.warning_state_uncapped for o in objs]))
            f.write(json.dumps(_clean(frame.to_dict())) + "\n")
            n_written += 1
            stats["frames"][channel] = stats["frames"].get(channel, 0) + 1
            if speed is not None and is_key:
                stats["ego_speed"].append(speed)
            if role != "primary":
                continue
            for o in objs:
                stats["vehicle_instances"].add(o.track_id)
                if o.visible_in_camera and o.zone_visible != "none":
                    rec = stats["zone_instances"].setdefault(o.track_id, {"states": Counter(), "sides": set()})
                    rec["states"][o.motion_state] += 1
                    rec["sides"].add(o.zone_visible)
                    stats["event_frames"].add(frame.frame_id)
                if o.visible_in_camera and o.risk_ttc_sec is not None:
                    stats["closing_instances"].add(o.track_id)
    return {"K": K0.tolist(), "T_truck_cam": T0.tolist(), "image_size": image_size,
            "camera_height_m": float(T0[2, 3]), "calibrated_sensor_token": first["calibrated_sensor_token"],
            "constant_calibration": len(calib_cache) == 1, "n_frames": n_written, "camera_role": role,
            "visibility": grids}


def adapt_nuscenes(tables: NuScenesTables, cfg: Dict[str, Any], out_dir: Path,
                   include_sweeps: Optional[bool] = None, scenes: Optional[List[str]] = None,
                   split_map: Optional[Dict[str, str]] = None, progress: bool = True,
                   provenance: str = "real") -> Dict[str, Any]:
    """Run the full adaptation. Returns summary information and writes everything to out_dir.

    provenance is recorded in the manifest. Synthetic data may only be written below a
    folder named synthetic_runs.
    """
    assert_isolated_output(provenance, out_dir)
    try:
        from tqdm.auto import tqdm
    except ImportError:               # progress bars are optional
        tqdm = None
    out_dir = Path(out_dir)
    include_sweeps = cfg["ground_truth"]["include_sweeps"] if include_sweeps is None else include_sweeps
    split_map = split_map or {}

    ground = estimate_ground_offset(tables, cfg)
    origin = truck_origin_in_ego(cfg, ground)
    write_json(out_dir / "ground_estimate.json",
               {k: v for k, v in ground.items() if k != "values"} | {"applied_origin_in_ego": origin.tolist(),
                                                                     "mode": cfg["truck"]["ground_offset_mode"]})
    zones = build_zones(cfg)
    body = truck_body_polygon(cfg)

    all_scenes = tables.scenes()
    if scenes:
        all_scenes = [s for s in all_scenes if s["name"] in scenes]
    calibration: Dict[str, Any] = {}
    visibility: Dict[str, Any] = {}
    scene_stats: Dict[str, Any] = {}
    cameras = all_cameras(cfg)
    jobs = [(s, c) for s in all_scenes for c in cameras]
    bar = tqdm(jobs, desc="Adapting scenes", disable=not progress) if tqdm else jobs
    scene_boxes_cache: Dict[str, SceneBoxes] = {}
    for scene, channel in bar:
        name = scene["name"]
        samples = tables.scene_samples(scene)
        if name not in scene_boxes_cache:
            scene_boxes_cache[name] = SceneBoxes(tables, samples, cfg)
            scene_stats[name] = {"frames": {}, "vehicle_instances": set(), "zone_instances": {},
                                 "closing_instances": set(), "event_frames": set(),
                                 "ego_speed": [], "frames_without_gt": 0, "samples": samples,
                                 "scene": scene}
        info = process_scene_camera(tables, scene, samples, scene_boxes_cache[name], channel, cfg,
                                    origin, zones, body, include_sweeps,
                                    out_dir / "frames" / name / ("%s.jsonl" % channel),
                                    split_map, scene_stats[name])
        calibration.setdefault(name, {})[channel] = {k: v for k, v in info.items() if k != "visibility"}
        visibility.setdefault(name, {})[channel] = info["visibility"]

    write_json(out_dir / "calibration.json", calibration)
    write_json(out_dir / "visibility_masks.json", visibility, indent=None)
    summary = build_scene_summary(scene_stats, visibility, cfg)
    stamp_table(summary, provenance).to_csv(out_dir / "scene_summary.csv", index=False)
    manifest = {
        "dataset": cfg["dataset"]["name"], "version": cfg["dataset"]["version"],
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "code_version": CODE_VERSION, "schema_version": SCHEMA_VERSION, "provenance": provenance,
        "include_sweeps": bool(include_sweeps),
        "cameras": cfg["cameras"], "auxiliary_cameras": cfg["auxiliary_cameras"],
        "camera_roles": {c: camera_role(cfg, c) for c in cameras},
        "scenes": [s["name"] for s in all_scenes],
        "ground_estimate": {k: v for k, v in ground.items() if k != "values"},
        "truck_origin_in_ego": origin.tolist(),
        "frames_without_gt": {n: st["frames_without_gt"] for n, st in scene_stats.items()},
        "files": {n: {c: "frames/%s/%s.jsonl" % (n, c) for c in cameras} for n in scene_stats},
        "config": cfg,
    }
    write_json(out_dir / "manifest.json", manifest)
    return {"ground": ground, "summary": summary, "manifest": manifest}


def track_level_state(states: Counter) -> str:
    """Most frequent motion state of a track while it was inside a zone (ties: STATE_PRIORITY)."""
    return max(states, key=lambda k: (states[k], -STATE_PRIORITY.index(k)))


def build_scene_summary(scene_stats: Dict[str, Any], visibility: Dict[str, Any],
                        cfg: Dict[str, Any]) -> pd.DataFrame:
    """One row per scene. Event instances are vehicles seen inside a zone by a primary camera."""
    rows = []
    for name, st in sorted(scene_stats.items()):
        scene, samples = st["scene"], st["samples"]
        flags = scene_flags(scene)
        zi = st["zone_instances"]
        by_state = Counter(track_level_state(r["states"]) for r in zi.values())
        vis_frac = {c: np.mean([visibility[name][c][s]["visible_fraction"] for s in ("left", "right")])
                    for c in visibility[name] if c in cfg["cameras"]}
        rows.append({
            "scene": name, "description": scene.get("description", ""),
            "night": flags["night"], "rain": flags["rain"],
            "n_keyframes": len(samples),
            "duration_s": round((samples[-1]["timestamp"] - samples[0]["timestamp"]) * 1e-6, 2),
            "n_frames_exported": int(sum(st["frames"].values())),
            "n_vehicle_instances": len(st["vehicle_instances"]),
            "n_event_instances": len(zi),
            "n_event_instances_moving": by_state["moving"],
            "n_event_instances_stopped": by_state["stopped"],
            "n_event_instances_parked": by_state["parked"],
            "n_event_instances_unknown": by_state["unknown"],
            "n_left_event_instances": sum(1 for r in zi.values() if "left" in r["sides"]),
            "n_right_event_instances": sum(1 for r in zi.values() if "right" in r["sides"]),
            "n_closing_instances": len(st["closing_instances"]),
            "n_event_frames": len(st["event_frames"]),
            "mean_ego_speed_mps": round(float(np.mean(st["ego_speed"])), 2) if st["ego_speed"] else None,
            "mean_visible_zone_fraction": round(float(np.mean(list(vis_frac.values()))), 3),
            "split": "unassigned",
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ split files
def assign_split_in_place(adapted_dir: Path, split_map: Dict[str, str],
                          fa_scenes: Optional[List[str]] = None) -> int:
    """Rewrite split and fa_subset of every frame record. Returns the number of rewritten frames."""
    fa = set(fa_scenes or [])
    n = 0
    for path in sorted(Path(adapted_dir, "frames").glob("*/*.jsonl")):
        scene = path.parent.name
        lines = []
        with open(path, "r") as f:
            for line in f:
                rec = json.loads(line)
                rec["split"] = split_map.get(scene, "unassigned")
                rec["fa_subset"] = scene in fa and rec["split"] == "test"
                lines.append(json.dumps(rec))
                n += 1
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
    return n


# ------------------------------------------------------------------ readers
def iter_frames(adapted_dir: Path, scene: str, camera: str) -> Iterator[Dict[str, Any]]:
    path = Path(adapted_dir) / "frames" / scene / ("%s.jsonl" % camera)
    with open(path, "r") as f:
        for line in f:
            yield json.loads(line)


def load_frames(adapted_dir: Path, scene: str, camera: str) -> List[Dict[str, Any]]:
    return list(iter_frames(adapted_dir, scene, camera))
