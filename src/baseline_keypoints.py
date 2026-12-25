"""Classical keypoint baseline for blind-spot occupancy (v2).

For every primary camera the image region where a vehicle inside the visible part of the zone
would appear is extracted. Keypoints are matched between two frames a fixed time apart and a
homography is fitted with RANSAC. Matches that do not follow the dominant planar motion are
outliers; many outliers in the region are read as a moving object inside the zone.

Detector priority: SURF from mahotas, SURF from OpenCV contrib (only if available), SIFT, ORB.
The backend actually used is stored in every output row.

Labels (all computed from the adapted ground truth, per frame and side of the camera):
  gt_occupied      any camera-visible vehicle inside the visible zone
  gt_moving        a visible vehicle inside the zone that is moving, with world speed at or above
                   ground_truth.moving_speed_threshold_mps
  gt_moving_close  gt_moving with the vehicle within the camera's maximum reliable range
Thresholds are tuned on dev scenes only and frozen from real data only.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import Point

from .adapt_dataset import iter_frames, read_json
from .config import generated_config_path
from .cv_splits import assert_dev_only
from .oracle import center_from_contact, ground_point
from .provenance import REAL, require_real
from .truck_frame import invert_T, transform_points
from .zones import build_zones, visible_region

BACKEND_ORDER = ("SURF(mahotas)", "SURF(opencv)", "SIFT", "ORB")
LABELS = ("gt_occupied", "gt_moving", "gt_moving_close")
REFERENCE_PREDICTORS = ("always_positive", "always_negative", "ego_moving_only")
EMPTY_RESULT = {"n_kp0": 0, "n_kp1": 0, "n_matches": 0, "n_inliers": 0, "n_outliers": 0,
                "outlier_ratio": 0.0, "occupied": False, "status": "ok"}


# ------------------------------------------------------------------ keypoint backends
class KeypointBackend:
    """A keypoint detector plus descriptor with a uniform interface."""

    def __init__(self, name: str, norm: int, fn):
        self.name, self.norm, self._fn = name, norm, fn

    def detect(self, gray: np.ndarray, mask: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Return (points (N, 2) as x, y; descriptors (N, D)) inside the mask."""
        return self._fn(gray, mask)


def _mahotas_backend(bcfg: Dict[str, Any]) -> KeypointBackend:
    from mahotas.features import surf

    def detect(gray: np.ndarray, mask: Optional[np.ndarray]):
        img = np.ascontiguousarray(gray, dtype=np.uint8)
        res = surf.surf(img, threshold=bcfg["mahotas_threshold"], max_points=bcfg["mahotas_max_points"])
        if len(res) == 0:
            return np.zeros((0, 2), np.float32), None
        pts = res[:, [1, 0]].astype(np.float32)               # mahotas returns (y, x, ...)
        desc = res[:, 6:].astype(np.float32)
        if mask is not None:
            xi = np.clip(pts[:, 0].astype(int), 0, mask.shape[1] - 1)
            yi = np.clip(pts[:, 1].astype(int), 0, mask.shape[0] - 1)
            keep = mask[yi, xi] > 0
            pts, desc = pts[keep], desc[keep]
        return pts, desc

    return KeypointBackend("SURF(mahotas)", cv2.NORM_L2, detect)


def _cv_backend(name: str, det: Any, norm: int) -> KeypointBackend:
    def detect(gray: np.ndarray, mask: Optional[np.ndarray]):
        kp, desc = det.detectAndCompute(gray, mask)
        pts = np.array([k.pt for k in kp], dtype=np.float32).reshape(-1, 2)
        return pts, desc

    return KeypointBackend(name, norm, detect)


def create_backend(bcfg: Dict[str, Any], disabled: Sequence[str] = ()) -> KeypointBackend:
    """First available backend in BACKEND_ORDER, starting at the configured preference.

    disabled lists backend names to skip, which makes the fallback chain testable.
    """
    pref = bcfg["detector_preference"].upper()
    start = {"SURF": 0, "SIFT": 2, "ORB": 3}.get(pref, 0)
    for name in BACKEND_ORDER[start:]:
        if name in disabled:
            continue
        try:
            if name == "SURF(mahotas)":
                return _mahotas_backend(bcfg)
            if name == "SURF(opencv)":
                det = cv2.xfeatures2d.SURF_create(hessianThreshold=bcfg["opencv_surf_hessian"])
                return _cv_backend(name, det, cv2.NORM_L2)
            if name == "SIFT":
                return _cv_backend(name, cv2.SIFT_create(), cv2.NORM_L2)
            if name == "ORB":
                return _cv_backend(name, cv2.ORB_create(nfeatures=1500), cv2.NORM_HAMMING)
        except (ImportError, AttributeError, cv2.error):
            continue
    raise RuntimeError("No keypoint backend is available (tried %s)" % (BACKEND_ORDER[start:],))


# ------------------------------------------------------------------ regions and matching
def roi_mask(K: np.ndarray, T_truck_cam: np.ndarray, image_size, grid: Dict[str, Any],
             heights: List[float], scale: float) -> Optional[np.ndarray]:
    """Image region covering the visible zone cells at the given heights (convex hull)."""
    vis = np.asarray(grid["visible"], dtype=bool)
    if not vis.any():
        return None
    W, H = image_size
    c = grid["cell_m"]
    iy, ix = np.nonzero(vis)
    xs = grid["x_min"] + (ix + 0.5) * c
    ys = grid["y_min"] + (iy + 0.5) * c
    pts = np.vstack([np.column_stack([xs, ys, np.full(len(xs), h)]) for h in heights])
    cam = transform_points(invert_T(T_truck_cam), pts)
    cam = cam[cam[:, 2] > 0.1]
    if len(cam) < 3:
        return None
    u = K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]
    v = K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]
    uv = np.column_stack([np.clip(u, 0, W - 1), np.clip(v, 0, H - 1)]).astype(np.float32)
    hull = cv2.convexHull(uv)
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull.astype(np.int32), 255)
    if scale != 1.0:
        mask = cv2.resize(mask, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_NEAREST)
    return mask


def match_pair(gray0: np.ndarray, gray1: np.ndarray, mask: np.ndarray, backend: KeypointBackend,
               params: Dict[str, Any], return_points: bool = False) -> Dict[str, Any]:
    """Keypoint statistics of one frame pair inside the region of interest.

    With return_points the result also holds 'pts0', 'pts1' (matched points) and 'inlier_mask'.
    """
    p0, d0 = backend.detect(gray0, mask)
    p1, d1 = backend.detect(gray1, mask)
    res = dict(EMPTY_RESULT, n_kp0=len(p0), n_kp1=len(p1))
    if d0 is None or d1 is None or len(p0) < 2 or len(p1) < 2:
        res["status"] = "no_keypoints"
        return res
    knn = cv2.BFMatcher(backend.norm).knnMatch(d0, d1, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < params["ratio_test"] * m[1].distance]
    res["n_matches"] = len(good)
    if len(good) < params["min_matches"]:
        res["status"] = "insufficient_matches"
        return res
    src = np.float32([p0[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([p1[m.trainIdx] for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, params["ransac_reproj_px"])
    if H is None or inl is None:
        res["status"] = "no_homography"
        return res
    n_in = int(inl.sum())
    n_out = len(good) - n_in
    ratio = n_out / len(good)
    res.update({"n_inliers": n_in, "n_outliers": n_out, "outlier_ratio": float(ratio),
                "occupied": bool(n_out >= params["min_outliers"] and ratio >= params["min_outlier_ratio"])})
    if return_points:
        res.update({"pts0": src.reshape(-1, 2), "pts1": dst.reshape(-1, 2), "inlier_mask": inl.ravel().astype(bool)})
    return res


def horizon_row(K: np.ndarray, T_truck_cam: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Image row of the horizon (plane through the camera parallel to the road) at columns u."""
    up_cam = invert_T(T_truck_cam)[:3, :3] @ np.array([0.0, 0.0, 1.0])
    if abs(up_cam[1]) < 1e-9:
        return np.full(len(u), np.nan)
    xn = (np.asarray(u, dtype=float) - K[0, 2]) / K[0, 0]
    yn = -(up_cam[2] + xn * up_cam[0]) / up_cam[1]
    return K[1, 2] + K[1, 1] * yn


def horizon_cue(K: np.ndarray, T_truck_cam: np.ndarray, outlier_pts: np.ndarray, scale: float) -> str:
    """'above_horizon' (far-object cue), 'below_horizon' (road-level cue), 'mixed' or 'none'."""
    if outlier_pts is None or len(outlier_pts) == 0:
        return "none"
    full = np.asarray(outlier_pts, dtype=float) / scale
    h = horizon_row(K, T_truck_cam, full[:, 0])
    above, below = int((full[:, 1] < h).sum()), int((full[:, 1] >= h).sum())
    if above and below:
        return "mixed"
    return "above_horizon" if above else "below_horizon"


def _read_gray(path: Path, scale: float) -> Optional[np.ndarray]:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    if scale != 1.0:
        img = cv2.resize(img, (int(round(img.shape[1] * scale)), int(round(img.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    return img


# ------------------------------------------------------------------ labels and the geometry predictor
def frame_labels(fr: Dict[str, Any], side: str, cfg: Dict[str, Any],
                 max_range: Optional[float]) -> Dict[str, bool]:
    """gt_occupied, gt_moving and gt_moving_close of one frame for the side of its camera."""
    thr = cfg["ground_truth"]["moving_speed_threshold_mps"]
    inside = [o for o in fr["gt_objects"] if o["visible_in_camera"] and o["zone_visible"] == side]
    moving = [o for o in inside if o["motion_state"] == "moving"
              and o["world_speed_mps"] is not None and o["world_speed_mps"] >= thr]
    close = [o for o in moving if max_range is not None and o["range_m"] <= max_range]
    return {"gt_occupied": bool(inside), "gt_moving": bool(moving), "gt_moving_close": bool(close)}


def geometry_prediction(fr: Dict[str, Any], side: str, zones, vis_grid: Dict[str, Any],
                        max_ray_range: float) -> bool:
    """3D-geometry predictor: the position of a ground-truth box falls inside the camera-visible part
    of the zone.

    The position is the corrected contact-point centre. A box whose bottom edge touches the image
    bottom (bottom_clipped) has no ground contact in the picture: the lowest visible row lies above
    the true contact, and the centre correction would push the vehicle farther away and out of the
    zone. For those boxes the uncorrected ground point of the bottom row is used instead.
    """
    region = visible_region(vis_grid, zones[side])
    if region.is_empty:
        return False
    K, T = np.array(fr["K"]), np.array(fr["T_truck_cam"])
    for o in fr["gt_objects"]:
        if not o["visible_in_camera"] or o["bbox_2d"] is None:
            continue
        x1, y1, x2, y2 = o["bbox_2d"]
        g = ground_point(K, T, 0.5 * (x1 + x2), y2, max_ray_range)
        if g is None:
            continue
        if o.get("bottom_clipped"):
            c = g[:2]
        else:
            w, l, _ = o["size_wlh"]
            c = center_from_contact(g[:2], T[:2, 3], o["yaw"], l, w)
        if region.contains(Point(c[0], c[1])):
            return True
    return False


def refresh_geometry_predictions(adapted_dir: Path, cfg: Dict[str, Any], frames: pd.DataFrame) -> pd.DataFrame:
    """Recompute pred_geometry of existing baseline rows from the adapted frame records (no images read)."""
    adapted_dir = Path(adapted_dir)
    vis = read_json(adapted_dir / "visibility_masks.json")
    zones = build_zones(cfg)
    max_ray = cfg["oracle"]["max_ray_range_m"]
    new: Dict[str, bool] = {}
    for (scene, cam), group in frames.groupby(["scene", "camera"]):
        ids = set(group["frame_id"])
        side = cfg["camera_side"][cam]
        grid = vis[scene][cam][side]
        for fr in iter_frames(adapted_dir, scene, cam):
            if fr["frame_id"] in ids:
                new[fr["frame_id"]] = geometry_prediction(fr, side, zones, grid, max_ray)
    missing = set(frames["frame_id"]) - set(new)
    if missing:
        raise ValueError("%d baseline rows have no frame in %s, e.g. %s" % (len(missing), adapted_dir, sorted(missing)[0]))
    out = frames.copy()
    out["pred_geometry"] = out["frame_id"].map(new).astype(bool)
    return out


# ------------------------------------------------------------------ running the baseline
def run_baseline(adapted_dir: Path, dataroot: Path, cfg: Dict[str, Any],
                 scenes: Optional[List[str]] = None, cameras: Optional[List[str]] = None,
                 max_frames_per_file: Optional[int] = None, frame_step: int = 1,
                 progress: bool = True, backend: Optional[KeypointBackend] = None) -> pd.DataFrame:
    """Run the baseline over the adapted frames of the primary cameras. One row per evaluated frame."""
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = None
    bcfg = cfg["baseline_keypoints"]
    backend = backend or create_backend(bcfg)
    adapted_dir = Path(adapted_dir)
    manifest = read_json(adapted_dir / "manifest.json")
    calib = read_json(adapted_dir / "calibration.json")
    vis = read_json(adapted_dir / "visibility_masks.json")
    limits = cfg.get("range_reliability", {})
    zones = build_zones(cfg)
    scale = bcfg["image_scale"]
    rows: List[Dict[str, Any]] = []
    jobs = [(s, c) for s in manifest["scenes"] if (not scenes or s in scenes)
            for c in manifest["cameras"] if (not cameras or c in cameras)]
    bar = tqdm(jobs, desc="Keypoint baseline", disable=not progress) if tqdm else jobs
    for scene, cam in bar:
        side = cfg["camera_side"][cam]
        c = calib[scene][cam]
        K, T = np.array(c["K"]), np.array(c["T_truck_cam"])
        mask = roi_mask(K, T, c["image_size"], vis[scene][cam][side], bcfg["roi_heights_m"], scale)
        frames = list(iter_frames(adapted_dir, scene, cam))
        if max_frames_per_file:
            frames = frames[:max_frames_per_file]
        if len(frames) < 2:
            continue
        stride = max(1, int(round(bcfg["pair_dt_target_s"] / float(np.median(np.diff([f["time_s"] for f in frames]))))))
        cache: Dict[int, Optional[np.ndarray]] = {}

        def gray_of(j: int) -> Optional[np.ndarray]:
            if j not in cache:
                cache[j] = _read_gray(Path(dataroot) / frames[j]["image_path"], scale)
            return cache[j]

        for i in range(stride, len(frames), max(1, frame_step)):
            fr = frames[i]
            base = {"frame_id": fr["frame_id"], "scene": scene, "camera": cam, "side": side,
                    "split": fr["split"], "fa_subset": fr.get("fa_subset", False), "time_s": fr["time_s"],
                    "is_keyframe": fr["is_keyframe"], "detector": backend.name, "pair_stride": stride,
                    "ego_speed_mps": fr["ego_speed_mps"]}
            base.update(frame_labels(fr, side, cfg, limits.get(cam)))
            base["pred_geometry"] = geometry_prediction(fr, side, zones, vis[scene][cam][side],
                                                        cfg["oracle"]["max_ray_range_m"])
            cue = "none"
            if mask is None:
                res = dict(EMPTY_RESULT, status="no_roi")
            else:
                g0, g1 = gray_of(i - stride), gray_of(i)
                if g0 is None or g1 is None:
                    res = dict(EMPTY_RESULT, status="image_missing")
                else:
                    res = match_pair(g0, g1, mask, backend, bcfg, return_points=True)
                    if "pts1" in res:
                        cue = horizon_cue(K, T, res["pts1"][~res["inlier_mask"]], scale)
            for k in ("pts0", "pts1", "inlier_mask"):
                res.pop(k, None)
            base.update(res)
            base["outlier_cue"] = cue
            rows.append(base)
            for j in [k for k in cache if k < i - stride]:
                del cache[j]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ metrics
def average_precision(y_true: np.ndarray, score: np.ndarray) -> float:
    """Average precision (area under the precision-recall step curve); NaN without positives."""
    y = np.asarray(y_true, dtype=bool)
    if not y.any():
        return float("nan")
    order = np.argsort(-np.asarray(score, dtype=float), kind="stable")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float(precision[y].sum() / y.sum())


def metrics(y_true: np.ndarray, y_pred: np.ndarray, score: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Precision, recall, F1, flag rate and average precision of one predictor against one label."""
    y, p = np.asarray(y_true, dtype=bool), np.asarray(y_pred, dtype=bool)
    tp, fp = int((p & y).sum()), int((p & ~y).sum())
    fn, tn = int((~p & y).sum()), int((~p & ~y).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (tp + fp) and (tp + fn) and (prec + rec) else float("nan")
    return {"n_frames": len(y), "positives_gt": tp + fn, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": prec, "recall": rec, "f1": f1, "flag_rate": float(p.mean()) if len(p) else float("nan"),
            "average_precision": average_precision(y, score) if score is not None else float("nan")}


def predictions(df: pd.DataFrame, cfg: Dict[str, Any], min_outliers: Optional[int] = None,
                min_outlier_ratio: Optional[float] = None) -> Dict[str, np.ndarray]:
    """Boolean predictions of the baseline, the references and the geometry predictor for every row."""
    b = cfg["baseline_keypoints"]
    mo = b["min_outliers"] if min_outliers is None else min_outliers
    mr = b["min_outlier_ratio"] if min_outlier_ratio is None else min_outlier_ratio
    ok = (df["status"] == "ok").to_numpy()
    return {"keypoint_baseline": ok & (df["n_outliers"] >= mo).to_numpy() & (df["outlier_ratio"] >= mr).to_numpy(),
            "always_positive": np.ones(len(df), dtype=bool), "always_negative": np.zeros(len(df), dtype=bool),
            "ego_moving_only": (df["ego_speed_mps"].fillna(0.0) >= b["ego_moving_speed_mps"]).to_numpy(),
            "geometry_oracle": df["pred_geometry"].to_numpy(dtype=bool)}


def evaluate_all(df: pd.DataFrame, cfg: Dict[str, Any], by: Sequence[str] = ("split",)) -> pd.DataFrame:
    """Every predictor against every label, per group (split, scene, ...). Same label for all predictors."""
    rows = []
    for key, g in df.groupby(list(by)):
        preds = predictions(g, cfg)
        for label in LABELS:
            for name, p in preds.items():
                score = g["n_outliers"].to_numpy(dtype=float) if name == "keypoint_baseline" else None
                row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
                row.update({"label": label, "predictor": name, "detector": g["detector"].iloc[0]})
                row.update(metrics(g[label].to_numpy(), p, score))
                rows.append(row)
    return pd.DataFrame(rows)


def beats_references(table: pd.DataFrame, split: str = "dev", label: str = "gt_moving") -> Dict[str, Any]:
    """Whether the keypoint baseline's F1 exceeds every reference row's F1 for one split and label."""
    t = table[(table["split"] == split) & (table["label"] == label)].set_index("predictor")
    base = t.loc["keypoint_baseline", "f1"]
    refs = {r: float(t.loc[r, "f1"]) for r in REFERENCE_PREDICTORS}
    best_ref = max(v for v in refs.values() if not np.isnan(v)) if any(not np.isnan(v) for v in refs.values()) else 0.0
    return {"split": split, "label": label, "baseline_f1": float(base), "reference_f1": refs,
            "beats_all_references": bool(not np.isnan(base) and base > best_ref)}


# ------------------------------------------------------------------ tuning on dev only
def _best_thresholds(df: pd.DataFrame, cfg: Dict[str, Any]) -> Tuple[Tuple[int, float], float]:
    best, best_f1 = None, -1.0
    y = df["gt_moving"].to_numpy()
    for mo in cfg["baseline_keypoints"]["grid_min_outliers"]:
        for mr in cfg["baseline_keypoints"]["grid_min_outlier_ratio"]:
            p = predictions(df, cfg, mo, mr)["keypoint_baseline"]
            f1 = metrics(y, p)["f1"]
            f1 = 0.0 if np.isnan(f1) else f1
            if f1 > best_f1 + 1e-12:
                best, best_f1 = (mo, mr), f1
    return best, best_f1


def tune_thresholds(df: pd.DataFrame, cfg: Dict[str, Any], split: Dict[str, Any]) -> Dict[str, Any]:
    """Grid search of min_outliers and min_outlier_ratio on dev frames (F1 on gt_moving), with a
    leave-one-scene-out stability check over the dev scenes. Test scenes are never read."""
    assert_dev_only(sorted(df.loc[df["split"] == "dev", "scene"].unique()), split)
    dev = df[(df["split"] == "dev") & (df["scene"].isin(split["dev"]))]
    if dev.empty:
        raise ValueError("No dev frames available for tuning")
    (mo, mr), f1 = _best_thresholds(dev, cfg)
    folds = []
    for held in sorted(dev["scene"].unique()):
        train, test = dev[dev["scene"] != held], dev[dev["scene"] == held]
        if train.empty:
            continue
        (fmo, fmr), _ = _best_thresholds(train, cfg)
        f = metrics(test["gt_moving"].to_numpy(), predictions(test, cfg, fmo, fmr)["keypoint_baseline"])
        folds.append({"held_out_scene": held, "min_outliers": fmo, "min_outlier_ratio": fmr,
                      "f1": None if np.isnan(f["f1"]) else float(f["f1"]), "positives": f["positives_gt"]})
    agree = sum(1 for f in folds if (f["min_outliers"], f["min_outlier_ratio"]) == (mo, mr))
    return {"min_outliers": int(mo), "min_outlier_ratio": float(mr), "dev_f1": float(f1),
            "loso_folds": folds, "loso_threshold_agreement": "%d of %d folds" % (agree, len(folds)),
            "selection_metric": "F1 on gt_moving", "fit_split": "dev"}


def write_baseline_thresholds(out_dir: Path, tuned: Dict[str, Any], provenance: str, code_version: str,
                              config_dir: Optional[Path] = None) -> List[Path]:
    """Freeze tuned thresholds in configs/baseline_thresholds.yaml (real data only).

    Synthetic data writes baseline_tuning.synthetic.json only.
    """
    out_dir = Path(out_dir)
    payload = dict(tuned, provenance=provenance, code_version=code_version)
    if provenance != REAL:
        path = out_dir / "baseline_tuning.synthetic.json"
        path.write_text(json.dumps(payload, indent=2))
        return [path]
    require_real(provenance, "baseline_thresholds.yaml")
    (out_dir / "baseline_tuning.json").write_text(json.dumps(payload, indent=2))
    yml = generated_config_path("baseline_thresholds.yaml", config_dir)
    with open(yml, "w") as f:
        f.write("# Generated from real dev data by src/baseline_keypoints.py. Do not edit by hand.\n")
        yaml.safe_dump({"baseline_keypoints": {"min_outliers": tuned["min_outliers"],
                                               "min_outlier_ratio": tuned["min_outlier_ratio"]}}, f)
    return [out_dir / "baseline_tuning.json", yml]


# ------------------------------------------------------------------ false-positive analysis
def categorize_false_positive(row: pd.Series, cfg: Dict[str, Any]) -> str:
    """ego_moving_no_vehicle, parked_vehicle_in_zone, stationary_ego or other."""
    ego = row["ego_speed_mps"]
    if ego is None or np.isnan(ego) or ego < cfg["baseline_keypoints"]["ego_moving_speed_mps"]:
        return "stationary_ego"
    if not row["gt_occupied"]:
        return "ego_moving_no_vehicle"
    if row["gt_occupied"] and not row["gt_moving"]:
        return "parked_vehicle_in_zone"
    return "other"


def false_positive_table(df: pd.DataFrame, cfg: Dict[str, Any], label: str = "gt_moving") -> pd.DataFrame:
    """False positives of the baseline sorted by outlier count, with automatic categories and cues."""
    pred = predictions(df, cfg)["keypoint_baseline"]
    fp = df[pred & ~df[label].to_numpy(dtype=bool)].copy()
    if fp.empty:
        return fp.assign(category=pd.Series(dtype=str))
    fp["category"] = fp.apply(lambda r: categorize_false_positive(r, cfg), axis=1)
    return fp.sort_values("n_outliers", ascending=False)


def save_false_positive_gallery(fp: pd.DataFrame, adapted_dir: Path, dataroot: Path, cfg: Dict[str, Any],
                                out_dir: Path, backend: Optional[KeypointBackend] = None) -> pd.DataFrame:
    """Images of the strongest false positives: ROI, inlier (green) and outlier (red) matches and the
    ground-truth overlay. Returns the CSV table that is also written next to the images."""
    from .viz import draw_frame_overlay
    bcfg = cfg["baseline_keypoints"]
    backend = backend or create_backend(bcfg)
    adapted_dir, out_dir = Path(adapted_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calib = read_json(adapted_dir / "calibration.json")
    vis = read_json(adapted_dir / "visibility_masks.json")
    scale = bcfg["image_scale"]
    rows = []
    for _, r in fp.head(bcfg["gallery_max_frames"]).iterrows():
        frames = list(iter_frames(adapted_dir, r["scene"], r["camera"]))
        idx = next(i for i, f in enumerate(frames) if f["frame_id"] == r["frame_id"])
        f1, f0 = frames[idx], frames[idx - int(r["pair_stride"])]
        g0 = _read_gray(Path(dataroot) / f0["image_path"], scale)
        g1 = _read_gray(Path(dataroot) / f1["image_path"], scale)
        c = calib[r["scene"]][r["camera"]]
        mask = roi_mask(np.array(c["K"]), np.array(c["T_truck_cam"]), c["image_size"],
                        vis[r["scene"]][r["camera"]][r["side"]], bcfg["roi_heights_m"], scale)
        if g0 is None or g1 is None or mask is None:
            continue
        res = match_pair(g0, g1, mask, backend, bcfg, return_points=True)
        full = cv2.imread(str(Path(dataroot) / f1["image_path"]))
        canvas = draw_frame_overlay(full, f1, cfg)
        contours, _ = cv2.findContours(cv2.resize(mask, (full.shape[1], full.shape[0]), interpolation=cv2.INTER_NEAREST),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (255, 255, 0), 3)
        if "pts1" in res:
            for pt, inlier in zip(res["pts1"] / scale, res["inlier_mask"]):
                cv2.circle(canvas, (int(pt[0]), int(pt[1])), 6, (0, 200, 0) if inlier else (0, 0, 255), -1)
        name = "%s__%s__%d__%s.jpg" % (r["scene"], r["camera"], int(r["time_s"] * 1000), r["category"])
        cv2.imwrite(str(out_dir / name), canvas)
        rows.append({**{k: r[k] for k in ("frame_id", "scene", "camera", "n_outliers", "outlier_ratio",
                                          "category", "outlier_cue")}, "image": name})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "false_positive_gallery.csv", index=False)
    return table


# ------------------------------------------------------------------ full experiment
def _evaluate_and_write(df: pd.DataFrame, final_cfg: Dict[str, Any], out_dir: Path, provenance: str
                        ) -> Tuple[pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    """Evaluate with the frozen thresholds in final_cfg and write the frame, split and scene tables and the verdicts."""
    from .provenance import stamp_table
    by_split = evaluate_all(df, final_cfg, by=("split",))
    by_scene = evaluate_all(df, final_cfg, by=("split", "scene"))
    stamp_table(df, provenance).to_csv(out_dir / "baseline_frames.csv", index=False)
    stamp_table(by_split, provenance).to_csv(out_dir / "baseline_by_split.csv", index=False)
    stamp_table(by_scene, provenance).to_csv(out_dir / "baseline_by_scene.csv", index=False)
    verdicts = [beats_references(by_split, sp, "gt_moving") for sp in ("dev", "test") if sp in set(by_split["split"])]
    (out_dir / "baseline_vs_references.json").write_text(json.dumps(
        {"provenance": provenance, "verdicts": verdicts, "preliminary": True,
         "note": "Results of the v1 baseline on the old test split are preliminary (that split had been inspected)."},
        indent=2, default=float))
    return by_split, by_scene, verdicts


def refresh_geometry_outputs(adapted_dir: Path, out_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Recompute only the geometry predictor of a finished baseline run and re-evaluate.

    The keypoint results, the tuned thresholds (read from baseline_tuning.json) and the gallery are
    not touched. The previous tables are copied once into before_geometry_fix/.
    """
    import shutil
    out_dir = Path(out_dir)
    tuning = json.loads((out_dir / "baseline_tuning.json").read_text())
    frames = pd.read_csv(out_dir / "baseline_frames.csv")
    provenance = str(frames["provenance"].iloc[0]) if "provenance" in frames else tuning.get("provenance", "unknown")
    backup = out_dir / "before_geometry_fix"
    backup.mkdir(exist_ok=True)
    for name in ("baseline_frames.csv", "baseline_by_split.csv", "baseline_by_scene.csv", "baseline_vs_references.json"):
        if (out_dir / name).exists() and not (backup / name).exists():
            shutil.copy2(out_dir / name, backup / name)
    updated = refresh_geometry_predictions(adapted_dir, cfg, frames.drop(columns=["provenance"], errors="ignore"))
    final = json.loads(json.dumps(cfg))
    final["baseline_keypoints"]["min_outliers"] = tuning["min_outliers"]
    final["baseline_keypoints"]["min_outlier_ratio"] = tuning["min_outlier_ratio"]
    by_split, by_scene, verdicts = _evaluate_and_write(updated, final, out_dir, provenance)
    return {"frames": updated, "by_split": by_split, "by_scene": by_scene, "verdicts": verdicts,
            "thresholds": {k: tuning[k] for k in ("min_outliers", "min_outlier_ratio")}}


def run_baseline_experiment(adapted_dir: Path, dataroot: Path, cfg: Dict[str, Any], out_dir: Path,
                            provenance: str, scenes: Optional[List[str]] = None, frame_step: int = 1,
                            progress: bool = True, config_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Run, tune on dev, evaluate on dev and test, and write tables and the false-positive gallery.

    Thresholds are tuned on dev frames only and frozen from real data only (synthetic runs write a
    preview). Evaluation uses the tuned thresholds, per split and per scene, with the reference
    predictors and the geometry predictor on identical frames and labels.
    """
    from .adapt_dataset import CODE_VERSION
    from .splits import load_split
    adapted_dir, out_dir = Path(adapted_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(adapted_dir)
    df = run_baseline(adapted_dir, dataroot, cfg, scenes=scenes, frame_step=frame_step, progress=progress)
    tuned = tune_thresholds(df, cfg, split)
    write_baseline_thresholds(out_dir, tuned, provenance, CODE_VERSION, config_dir)
    final = json.loads(json.dumps(cfg))
    final["baseline_keypoints"]["min_outliers"] = tuned["min_outliers"]
    final["baseline_keypoints"]["min_outlier_ratio"] = tuned["min_outlier_ratio"]
    by_split, by_scene, verdicts = _evaluate_and_write(df, final, out_dir, provenance)
    fp = false_positive_table(df, final)
    fp.to_csv(out_dir / "false_positives.csv", index=False)
    gallery = save_false_positive_gallery(fp, adapted_dir, dataroot, final, out_dir / "false_positive_gallery") \
        if len(fp) else pd.DataFrame()
    return {"frames": df, "tuned": tuned, "by_split": by_split, "by_scene": by_scene, "verdicts": verdicts,
            "false_positives": fp, "gallery": gallery}
