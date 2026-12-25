"""Virtual KITTI 2 loader (separate geometry experiment).

Virtual KITTI 2 provides exact 3D boxes, camera matrices and 2D boxes for synthetic driving scenes.
It is converted to the same AdaptedFrame schema (camera_role 'geometry_test') so that the oracle
geometry can be tested where the ground truth is exact. Outputs go to <out>/vkitti2 and are never
merged into the nuScenes tables.

Files read from <root>/<Scene>/<variation>/ (header lines define the columns, no column order is
assumed): extrinsic.txt, intrinsic.txt, bbox.txt, pose.txt, info.txt.

Conventions that the documentation leaves open are decided from the data:
  * extrinsic.txt as world-to-camera or camera-to-world: whichever maps the world positions of
    pose.txt onto the camera-space positions of pose.txt with the smaller error,
  * the sign of the rotation about the vertical axis and whether the position is the box centre or
    the bottom centre: the combination whose projected 3D boxes overlap bbox.txt best.
The choice and its errors are stored in manifest.json. The world y axis points down.
"""
import json
import math
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from .adapt_dataset import CODE_VERSION, _clean, all_cameras, read_json, write_json
from .provenance import SYNTHETIC, SYNTHETIC_MARKER, assert_isolated_output, detect_provenance
from .schemas import SCHEMA_VERSION, GTObject
from .truck_frame import box_corners, footprint_corners, invert_T, project_box
from .zones import assess_zone_relation, build_zones, max_state, object_warning_state, truck_body_polygon

DATASET = "vkitti2"
EXTRINSIC_COLS = ["r1,1", "r1,2", "r1,3", "t1", "r2,1", "r2,2", "r2,3", "t2", "r3,1", "r3,2", "r3,3", "t3"]
REQUIRED = {
    "extrinsic.txt": ["frame", "cameraID"] + EXTRINSIC_COLS,
    "intrinsic.txt": ["frame", "cameraID", "K[0,0]", "K[1,1]", "K[0,2]", "K[1,2]"],
    "bbox.txt": ["frame", "cameraID", "trackID", "left", "right", "top", "bottom", "truncation_ratio",
                 "occupancy_ratio", "isMoving"],
    "pose.txt": ["frame", "cameraID", "trackID", "width", "height", "length", "world_space_X", "world_space_Y",
                 "world_space_Z", "rotation_world_space_y", "camera_space_X", "camera_space_Y", "camera_space_Z"],
    "info.txt": ["trackID", "label"],
}


class Vkitti2FormatError(ValueError):
    """A Virtual KITTI 2 text file is missing a required column or a required configuration value."""


def require_vkitti2_config(cfg: Dict[str, Any]) -> None:
    """frame_rate_hz is required; image_size is required when no RGB image can be read."""
    if not cfg["vkitti2"].get("frame_rate_hz"):
        raise Vkitti2FormatError("vkitti2.frame_rate_hz is not set in configs/system_config.yaml. Take it from the "
                                 "Virtual KITTI 2 dataset page.")


def read_table(path: Path, required: List[str]) -> pd.DataFrame:
    """Read a whitespace separated text table whose first line names the columns."""
    path = Path(path)
    with open(path) as f:
        header = f.readline().split()
        rows = [line.split() for line in f if line.strip()]
    missing = [c for c in required if c not in header]
    if missing:
        raise Vkitti2FormatError("%s has no column(s) %s; header found: %s" % (path.name, missing, header))
    n = len(header)
    df = pd.DataFrame([r[:n] for r in rows], columns=header[:n] if len(set(header)) == n else
                      ["%s_%d" % (h, i) if header.count(h) > 1 else h for i, h in enumerate(header)])
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c])
        except (ValueError, TypeError):
            pass
    return df


def load_variation(var_dir: Path) -> Dict[str, pd.DataFrame]:
    """All five text tables of one scene variation."""
    return {name.split(".")[0]: read_table(Path(var_dir) / name, cols) for name, cols in REQUIRED.items()}


def extrinsic_matrix(row: pd.Series) -> np.ndarray:
    v = row[EXTRINSIC_COLS].to_numpy(dtype=float)
    M = np.eye(4)
    M[:3, :] = v.reshape(3, 4)
    return M


# ------------------------------------------------------------------ convention selection
def _box_world(row: pd.Series, sign: float, origin: str) -> np.ndarray:
    ry = float(row["rotation_world_space_y"])
    hd = np.array([math.cos(ry), 0.0, sign * math.sin(ry)])
    pd_ = np.array([-hd[2], 0.0, hd[0]])
    y_c = row["world_space_Y"] - (row["height"] / 2.0 if origin == "bottom_center" else 0.0)
    c = np.array([row["world_space_X"], y_c, row["world_space_Z"]])
    l, w, h = row["length"], row["width"], row["height"]
    pts = []
    for a, b, d in product((1, -1), (1, -1), (1, -1)):
        pts.append(c + a * l / 2 * hd + b * w / 2 * pd_ + d * h / 2 * np.array([0.0, 1.0, 0.0]))
    return np.array(pts)


def _iou(a: List[float], b: List[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def choose_conventions(tabs: Dict[str, pd.DataFrame], image_size: Tuple[int, int], max_rows: int) -> Dict[str, Any]:
    """Decide the extrinsic direction, the heading sign and the position origin from the data."""
    ext, intr, pose, bbox = tabs["extrinsic"], tabs["intrinsic"], tabs["pose"], tabs["bbox"]
    ext_key = ext.set_index(["frame", "cameraID"])
    intr_key = intr.set_index(["frame", "cameraID"])
    sample = pose.iloc[np.linspace(0, len(pose) - 1, min(max_rows, len(pose))).astype(int)]
    err = {"world_to_camera": [], "camera_to_world": []}
    for _, r in sample.iterrows():
        E = extrinsic_matrix(ext_key.loc[(r["frame"], r["cameraID"])])
        pw = np.array([r["world_space_X"], r["world_space_Y"], r["world_space_Z"], 1.0])
        cs = np.array([r["camera_space_X"], r["camera_space_Y"], r["camera_space_Z"]])
        err["world_to_camera"].append(np.linalg.norm((E @ pw)[:3] - cs))
        err["camera_to_world"].append(np.linalg.norm((invert_T(E) @ pw)[:3] - cs))
    med = {k: float(np.median(v)) for k, v in err.items()}
    ext_choice = min(med, key=med.get)
    boxes = bbox.set_index(["frame", "cameraID", "trackID"])
    scores = {}
    for sign, origin in product((1.0, -1.0), ("bottom_center", "center")):
        ious = []
        for _, r in sample.iterrows():
            key = (r["frame"], r["cameraID"], r["trackID"])
            if key not in boxes.index:
                continue
            E = extrinsic_matrix(ext_key.loc[(r["frame"], r["cameraID"])])
            W2C = E if ext_choice == "world_to_camera" else invert_T(E)
            k = intr_key.loc[(r["frame"], r["cameraID"])]
            K = np.array([[k["K[0,0]"], 0, k["K[0,2]"]], [0, k["K[1,1]"], k["K[1,2]"]], [0, 0, 1.0]])
            pc = (W2C[:3, :3] @ _box_world(r, sign, origin).T).T + W2C[:3, 3]
            if (pc[:, 2] < 0.1).any():
                continue
            uv = (K @ pc.T).T
            uv = uv[:, :2] / uv[:, 2:3]
            box = [max(uv[:, 0].min(), 0), max(uv[:, 1].min(), 0), min(uv[:, 0].max(), image_size[0]),
                   min(uv[:, 1].max(), image_size[1])]
            b = boxes.loc[key]
            ious.append(_iou(box, [b["left"], b["top"], b["right"], b["bottom"]]))
        scores["%+d|%s" % (int(sign), origin)] = float(np.mean(ious)) if ious else 0.0
    best = max(scores, key=scores.get)
    sign_s, origin = best.split("|")
    return {"extrinsic": ext_choice, "extrinsic_median_error_m": med, "heading_sign": float(sign_s),
            "origin": origin, "box_overlap_scores": scores, "mean_iou": scores[best]}


# ------------------------------------------------------------------ truck frame from a camera
def truck_frame_for_camera(W2C: np.ndarray, road_y: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """(T_truck_cam, M rows [forward; left; up] in world axes, camera height).

    The truck frame sits on the road below the camera: x along the camera's horizontal viewing
    direction, z up, y left. The world y axis points down.
    """
    C2W = invert_T(W2C)
    c = C2W[:3, 3]
    f = C2W[:3, :3] @ np.array([0.0, 0.0, 1.0])
    f[1] = 0.0
    f /= np.linalg.norm(f)
    up = np.array([0.0, -1.0, 0.0])
    left = np.cross(up, f)
    M = np.vstack([f, left, up])
    h = float(road_y - c[1])
    T = np.eye(4)
    T[:3, :3] = M @ C2W[:3, :3]
    T[:3, 3] = [0.0, 0.0, h]
    return T, M, h


def _velocities(pose: pd.DataFrame, dt: float) -> Dict[Tuple[int, int], np.ndarray]:
    """World velocity per (track, frame) by central differences of the world position."""
    out = {}
    for tid, g in pose.drop_duplicates(["frame", "trackID"]).groupby("trackID"):
        g = g.sort_values("frame")
        pos = g[["world_space_X", "world_space_Z"]].to_numpy()
        fr = g["frame"].to_numpy()
        for i in range(len(g)):
            lo, hi = max(i - 1, 0), min(i + 1, len(g) - 1)
            if hi == lo:
                continue
            out[(int(tid), int(fr[i]))] = (pos[hi] - pos[lo]) / ((fr[hi] - fr[lo]) * dt)
    return out


def _image_size(var_dir: Path, cfg: Dict[str, Any]) -> Tuple[int, int]:
    import cv2
    for p in sorted(Path(var_dir).glob("frames/rgb/Camera_0/*.jpg"))[:1]:
        img = cv2.imread(str(p))
        if img is not None:
            return img.shape[1], img.shape[0]
    size = cfg["vkitti2"].get("image_size")
    if not size:
        raise Vkitti2FormatError("No RGB image found to read the image size from and vkitti2.image_size is not set.")
    return int(size[0]), int(size[1])


# ------------------------------------------------------------------ conversion
def _road_y(pose: pd.DataFrame, origin: str) -> float:
    """World y of the road (y points down): the median of the object bottoms."""
    bottom = pose["world_space_Y"] if origin == "bottom_center" else pose["world_space_Y"] + pose["height"] / 2.0
    return float(np.median(bottom))


def _gt_object(r: pd.Series, scene: str, label: str, cls: str, M: np.ndarray, cam_c: np.ndarray, h: float,
               conv: Dict[str, Any], img: Tuple[int, int], v_obj: Optional[np.ndarray], v_cam: Optional[np.ndarray],
               brow: Optional[pd.Series], cfg: Dict[str, Any], zones, body) -> GTObject:
    """Ground-truth record of one object in one camera frame."""
    gcfg = cfg["ground_truth"]
    y_c = r["world_space_Y"] - (r["height"] / 2.0 if conv["origin"] == "bottom_center" else 0.0)
    pw = np.array([r["world_space_X"], y_c, r["world_space_Z"]])
    p_t = M @ (pw - cam_c) + np.array([0.0, 0.0, h])
    ry = float(r["rotation_world_space_y"])
    hd = np.array([math.cos(ry), 0.0, conv["heading_sign"] * math.sin(ry)])
    yaw = math.atan2(float(M[1] @ hd), float(M[0] @ hd))
    size = [float(r["width"]), float(r["length"]), float(r["height"])]
    fp = footprint_corners(p_t[:2], size, yaw)
    rel, speed = None, None
    if v_obj is not None:
        speed = float(np.hypot(v_obj[0], v_obj[1]))
        if v_cam is not None:
            rel = (M @ np.array([v_obj[0] - v_cam[0], 0.0, v_obj[1] - v_cam[2]]))[:2]
    visible = bool(brow is not None and brow["right"] - brow["left"] >= cfg["vkitti2"]["min_box_px"]
                   and brow["bottom"] - brow["top"] >= cfg["vkitti2"]["min_box_px"])
    moving = bool(brow["isMoving"]) if brow is not None else (speed or 0.0) >= gcfg["moving_speed_threshold_mps"]
    motion = "moving" if moving else "stopped"
    rr = assess_zone_relation(Polygon(fp), rel, zones, body, motion, gcfg)
    zone_visible = rr["zone"] if visible else "none"
    state, uncapped = object_warning_state(visible, zone_visible, rr["zone_distance_m"], rr["risk_ttc_sec"], motion, gcfg)
    bbox = None
    if visible:
        bbox = [float(max(brow["left"], 0.0)), float(max(brow["top"], 0.0)),
                float(min(brow["right"], img[0])), float(min(brow["bottom"], img[1]))]
    trunc = float(brow["truncation_ratio"]) if brow is not None else 0.0
    return GTObject(
        track_id="%s_%d" % (scene, int(r["trackID"])), class_name=cls, category_name=label, attributes=[],
        is_parked=False, nusc_visibility="", num_lidar_pts=0, pos_xy=[float(p_t[0]), float(p_t[1])],
        center_z=float(p_t[2]), size_wlh=size, yaw=yaw, footprint_xy=fp.tolist(),
        range_m=float(math.hypot(p_t[0], p_t[1])),
        rel_vel_xy=None if rel is None else [float(rel[0]), float(rel[1])], zone=rr["zone"],
        zone_visible=zone_visible, zone_distance_m=rr["zone_distance_m"], lateral_gap_m=rr["lateral_gap_m"],
        closing_speed_mps=rr["closing_speed_mps"], ttc_sec=rr["lateral_ttc_sec"], visible_in_camera=visible,
        bbox_2d=bbox, truncation=trunc, truncated=bool(visible and trunc >= gcfg["truncation_threshold"]),
        warning_state=state, is_interpolated=False, annotation_token=None, motion_state=motion,
        motion_state_source="attribute" if brow is not None else "ground_speed", world_speed_mps=speed,
        lateral_ttc_sec=rr["lateral_ttc_sec"], longitudinal_ttc_sec=rr["longitudinal_ttc_sec"],
        risk_ttc_sec=rr["risk_ttc_sec"], ttc_na_reason=rr["ttc_na_reason"],
        overlaps_truck_body=rr["overlaps_truck_body"],
        bottom_clipped=bool(visible and bbox[3] >= img[1] - gcfg["bottom_clip_tolerance_px"]),
        range_reliable=None, warning_state_uncapped=uncapped)


def adapt_vkitti2(root: Path, cfg: Dict[str, Any], out_dir: Path, scenes: Optional[List[str]] = None,
                  variation: str = "clone", provenance: Optional[str] = None) -> Dict[str, Any]:
    """Convert Virtual KITTI 2 text ground truth to AdaptedFrame records under out_dir."""
    require_vkitti2_config(cfg)
    root, out_dir = Path(root), Path(out_dir)
    provenance = provenance or detect_provenance(root)
    assert_isolated_output(provenance, out_dir)
    zones, body = build_zones(cfg), truck_body_polygon(cfg)
    classes = cfg["vkitti2"]["classes"]
    dt = 1.0 / cfg["vkitti2"]["frame_rate_hz"]
    scene_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / variation).is_dir()
                        and (not scenes or p.name in scenes))
    if not scene_dirs:
        raise Vkitti2FormatError("No scene with a '%s' variation found in %s" % (variation, root))
    manifest: Dict[str, Any] = {
        "dataset": DATASET, "code_version": CODE_VERSION, "schema_version": SCHEMA_VERSION,
        "provenance": provenance, "variation": variation, "scenes": [], "cameras": [], "auxiliary_cameras": [],
        "camera_roles": {}, "conventions": {}, "files": {},
        "note": "Geometry test only. Never merged with the nuScenes tables."}
    calib_out: Dict[str, Any] = {}
    fid = 0
    for sdir in scene_dirs:
        var = sdir / variation
        tabs = load_variation(var)
        img = _image_size(var, cfg)
        conv = choose_conventions(tabs, img, cfg["vkitti2"]["hypothesis_max_rows"])
        name = "%s_%s" % (sdir.name, variation)
        manifest["scenes"].append(name)
        manifest["conventions"][name] = conv
        ext_key = tabs["extrinsic"].set_index(["frame", "cameraID"])
        intr_key = tabs["intrinsic"].set_index(["frame", "cameraID"])
        info = tabs["info"].set_index("trackID")["label"].to_dict()
        pose, bbox = tabs["pose"], tabs["bbox"].set_index(["frame", "cameraID", "trackID"])
        road_y = _road_y(pose, conv["origin"])
        vel = _velocities(pose, dt)
        for cam_id in sorted(int(c) for c in tabs["extrinsic"]["cameraID"].unique()):
            cam = "Camera_%d" % cam_id
            manifest["camera_roles"][cam] = "geometry_test"
            if cam not in manifest["cameras"]:
                manifest["cameras"].append(cam)
            frames = sorted(int(f) for f in tabs["extrinsic"].loc[tabs["extrinsic"]["cameraID"] == cam_id, "frame"])
            w2c: Dict[int, np.ndarray] = {}
            for f in frames:
                E = extrinsic_matrix(ext_key.loc[(f, cam_id)])
                w2c[f] = E if conv["extrinsic"] == "world_to_camera" else invert_T(E)
            centres = {f: invert_T(w2c[f])[:3, 3] for f in frames}
            records = []
            for i, f in enumerate(frames):
                T_truck_cam, M, h = truck_frame_for_camera(w2c[f], road_y)
                k = intr_key.loc[(f, cam_id)]
                K = np.array([[k["K[0,0]"], 0, k["K[0,2]"]], [0, k["K[1,1]"], k["K[1,2]"]], [0, 0, 1.0]])
                lo, hi = frames[max(i - 1, 0)], frames[min(i + 1, len(frames) - 1)]
                v_cam = (centres[hi] - centres[lo]) / ((hi - lo) * dt) if hi != lo else None
                objs: List[GTObject] = []
                for _, r in pose[(pose["frame"] == f) & (pose["cameraID"] == cam_id)].iterrows():
                    label = info.get(int(r["trackID"]))
                    if label not in classes:
                        continue
                    key = (f, cam_id, int(r["trackID"]))
                    brow = bbox.loc[key] if key in bbox.index else None
                    objs.append(_gt_object(r, name, label, classes[label], M, centres[f], h, conv, img,
                                           vel.get((int(r["trackID"]), f)), v_cam, brow, cfg, zones, body))
                zone_occ = {s: any(o.visible_in_camera and o.zone_visible == s for o in objs) for s in ("left", "right")}
                records.append({
                    "frame_id": "%s|%s|%06d" % (name, cam, f), "dataset": DATASET, "scene": name, "camera": cam,
                    "side": "none", "frame_index": i, "timestamp_us": int(f * dt * 1e6), "time_s": f * dt,
                    "is_keyframe": True,
                    "image_path": "%s/%s/frames/rgb/%s/rgb_%05d.jpg" % (sdir.name, variation, cam, f),
                    "image_size": [img[0], img[1]], "K": K.tolist(), "T_truck_cam": T_truck_cam.tolist(),
                    "camera_height_m": h, "split": "unassigned",
                    "ego_speed_mps": None if v_cam is None else float(np.hypot(v_cam[0], v_cam[2])),
                    "gt_objects": [o.__dict__ for o in objs],
                    "gt_warning_state": max_state([o.warning_state for o in objs]),
                    "zone_occupied": zone_occ, "visibility_key": "", "camera_role": "geometry_test",
                    "is_flipped": False,
                    "zone_occupied_moving": {s: any(o.visible_in_camera and o.zone_visible == s and o.motion_state == "moving"
                                                    for o in objs) for s in ("left", "right")},
                    "zone_occupied_stopped": {s: any(o.visible_in_camera and o.zone_visible == s and o.motion_state == "stopped"
                                                     for o in objs) for s in ("left", "right")},
                    "zone_occupied_parked": {"left": False, "right": False},
                    "gt_warning_state_uncapped": max_state([o.warning_state_uncapped for o in objs]),
                    "fa_subset": False})
                fid += 1
            path = out_dir / "frames" / name / ("%s.jsonl" % cam)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as fh:
                for rec in records:
                    fh.write(json.dumps(_clean(rec)) + "\n")
            manifest["files"].setdefault(name, {})[cam] = "frames/%s/%s.jsonl" % (name, cam)
            calib_out.setdefault(name, {})[cam] = {"K": records[0]["K"], "T_truck_cam": records[0]["T_truck_cam"],
                                                   "image_size": records[0]["image_size"],
                                                   "camera_height_m": records[0]["camera_height_m"]}
    write_json(out_dir / "calibration.json", calib_out)
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def oracle_comparison(out_dir: Path, cfg: Dict[str, Any], provenance: str) -> pd.DataFrame:
    """Contact-point geometry error on the Virtual KITTI 2 ground truth (exact boxes, exact cameras)."""
    from .oracle import geometry_check, summarize_geometry
    from .provenance import stamp_table
    df = geometry_check(out_dir, cfg, include_auxiliary=False)
    summary = summarize_geometry(df, cfg["oracle"]["range_bins_m"])
    tables = Path(out_dir) / "tables"
    tables.mkdir(exist_ok=True)
    stamp_table(summary, provenance).to_csv(tables / "oracle_geometry_summary.csv", index=False)
    return summary


# ------------------------------------------------------------------ synthetic fixture generator
def _fmt(values) -> str:
    return " ".join(("%.6f" % v) if isinstance(v, float) else str(v) for v in values)


def make_synthetic_vkitti2(root: Path, n_frames: int = 8, extrinsic_inverted: bool = False,
                           heading_sign: float = 1.0, origin: str = "bottom_center",
                           shuffle_columns: bool = False, seed: int = 0) -> Path:
    """Write a small world in the Virtual KITTI 2 file formats.

    A camera pair drives along +z at 6 m/s (10 Hz) over a road at world y = 0 (y points down)
    with a car, a van, a truck and a 'Misc' object, each yawed slightly off the driving direction. The chosen convention (extrinsic direction, heading sign, position origin) only changes how
    the files are written, so tests can check that the loader recovers it from the data.
    """
    root = Path(root)
    var = root / "Scene01" / "clone"
    var.mkdir(parents=True, exist_ok=True)
    (root / SYNTHETIC_MARKER).write_text(json.dumps({"provenance": SYNTHETIC, "generator": "make_synthetic_vkitti2"}))
    dt, speed, cam_h = 0.1, 6.0, 1.5
    fx, fy, cx, cy, W, H = 725.0, 725.0, 620.5, 187.0, 1242, 375
    # track: (label, x, z0, length, width, height, speed along +z, yaw offset from +z in rad)
    cars = {1: ("Car", 3.5, 25.0, 4.5, 1.8, 1.5, 5.0, 0.25), 2: ("Van", -3.2, 18.0, 5.0, 2.0, 2.1, 3.0, -0.2),
            3: ("Truck", 3.6, 12.0, 8.0, 2.5, 3.2, 8.0, 0.1), 4: ("Misc", -2.0, 30.0, 1.0, 1.0, 1.0, 0.0, 0.3)}
    rng = np.random.default_rng(seed)

    def table(path, header, rows):
        order = list(range(len(header)))
        if shuffle_columns:
            rng.shuffle(order)
        with open(path, "w") as f:
            f.write(" ".join(header[i] for i in order) + "\n")
            for r in rows:
                f.write(" ".join(str(r[i]) for i in order) + "\n")

    ext_rows, int_rows, box_rows, pose_rows = [], [], [], []
    ext_header = ["frame", "cameraID"] + EXTRINSIC_COLS + ["0", "0", "0", "1"]
    for fr in range(n_frames):
        for cam_id, x_off in ((0, 0.0), (1, 0.5)):
            c = np.array([x_off, -cam_h, speed * dt * fr])
            E = np.eye(4)
            E[:3, 3] = -c
            stored = invert_T(E) if extrinsic_inverted else E
            ext_rows.append([fr, cam_id] + ["%.6f" % v for v in stored[:3, :].ravel()] + [0, 0, 0, 1])
            int_rows.append([fr, cam_id, fx, fy, cx, cy])
            for tid, (label, x, z0, l, w, h, v, theta) in cars.items():
                z = z0 + v * dt * fr
                y_bottom = 0.0
                y_store = y_bottom if origin == "bottom_center" else y_bottom - h / 2.0
                ry = heading_sign * (math.pi / 2.0 - theta)
                hd = np.array([math.cos(ry), 0.0, heading_sign * math.sin(ry)])
                perp = np.array([-hd[2], 0.0, hd[0]])
                centre = np.array([x, y_bottom - h / 2.0, z])
                corners = np.array([centre + a * l / 2 * hd + b * w / 2 * perp + d * h / 2 * np.array([0.0, 1.0, 0.0])
                                    for a, b, d in product((1, -1), (1, -1), (1, -1))])
                pc = corners - c
                cs = np.array([x, y_store, z]) - c
                pose_rows.append([fr, cam_id, tid, 0.0, w, h, l, x, y_store, z, ry, 0.0, 0.0,
                                  cs[0], cs[1], cs[2], ry, 0.0, 0.0, 1])
                if (pc[:, 2] > 0.1).all():
                    uv = np.column_stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy])
                    box = [max(uv[:, 0].min(), 0.0), min(uv[:, 0].max(), float(W)), max(uv[:, 1].min(), 0.0),
                           min(uv[:, 1].max(), float(H))]
                    if box[1] > box[0] and box[3] > box[2]:
                        box_rows.append([fr, cam_id, tid, "%.2f" % box[0], "%.2f" % box[1], "%.2f" % box[2],
                                         "%.2f" % box[3], 1000, 0.0, 1.0, 1 if v > 0 else 0])
    table(var / "extrinsic.txt", ext_header, ext_rows)
    table(var / "intrinsic.txt", ["frame", "cameraID", "K[0,0]", "K[1,1]", "K[0,2]", "K[1,2]"], int_rows)
    table(var / "bbox.txt", ["frame", "cameraID", "trackID", "left", "right", "top", "bottom", "number_pixels",
                             "truncation_ratio", "occupancy_ratio", "isMoving"], box_rows)
    table(var / "pose.txt", ["frame", "cameraID", "trackID", "alpha", "width", "height", "length", "world_space_X",
                             "world_space_Y", "world_space_Z", "rotation_world_space_y", "rotation_world_space_x",
                             "rotation_world_space_z", "camera_space_X", "camera_space_Y", "camera_space_Z",
                             "rotation_camera_space_y", "rotation_camera_space_x", "rotation_camera_space_z",
                             "is_moving"], pose_rows)
    table(var / "info.txt", ["trackID", "label", "model", "color"],
          [[tid, c[0], "model", "color"] for tid, c in cars.items()])
    return root
