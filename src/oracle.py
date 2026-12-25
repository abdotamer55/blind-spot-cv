"""Oracle inputs, range calibration and the measurement-noise model.

The oracle replaces the detector with ground-truth 2D boxes. This module

  1. exports those boxes in the Detection format (oracle_detections.jsonl),
  2. back-projects the bottom centre of every box onto the road plane and measures the error of
     this contact-point method, before and after the shift of the contact point to the vehicle
     centre (center_from_contact, using the true yaw and size, so it is an upper bound),
  3. derives, per camera, the largest range at which the contact point is reliable and writes it
     into the frames (range_reliable),
  4. derives the measurement-noise model for the downstream Kalman filter, and
  5. evaluates a depth-from-box-width estimator as an ablation only.

All calibration statistics use dev scenes only. The frozen artifacts (range_reliability.json,
configs/range_reliability.yaml, measurement_noise_model.json) are written from real data only;
synthetic runs write '.synthetic' previews instead.
"""
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from shapely.geometry import Point, Polygon

from .adapt_dataset import _clean, iter_frames, read_json, write_json
from .config import generated_config_path
from .provenance import REAL, require_real, stamp_table
from .schemas import Detection
from .truck_frame import invert_T, pixel_to_ground, transform_points

RELIABILITY_JSON = "range_reliability.json"
NOISE_JSON = "measurement_noise_model.json"


# ------------------------------------------------------------------ detections and projection
def frame_oracle_detections(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Ground-truth detections of one frame in the Detection format."""
    dets = []
    for o in frame["gt_objects"]:
        if o["visible_in_camera"] and o["bbox_2d"] is not None:
            dets.append(Detection(label=o["class_name"], score=1.0, bbox_xyxy=o["bbox_2d"],
                                  truncated=o["truncated"], gt_track_id=o["track_id"]).to_dict())
    return dets


def export_oracle_detections(adapted_dir: Path, out_path: Path, scenes: Optional[List[str]] = None,
                             include_auxiliary: bool = False) -> int:
    """Write one JSON line per frame with the ground-truth detections. Returns the number of lines."""
    adapted_dir = Path(adapted_dir)
    manifest = read_json(adapted_dir / "manifest.json")
    cams = list(manifest["cameras"]) + (list(manifest["auxiliary_cameras"]) if include_auxiliary else [])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w") as f:
        for scene in manifest["scenes"]:
            if scenes and scene not in scenes:
                continue
            for cam in cams:
                for fr in iter_frames(adapted_dir, scene, cam):
                    rec = {"frame_id": fr["frame_id"], "scene": scene, "camera": cam, "split": fr["split"],
                           "camera_role": fr["camera_role"], "time_s": fr["time_s"],
                           "detections": frame_oracle_detections(fr)}
                    f.write(json.dumps(_clean(rec)) + "\n")
                    n += 1
    return n


def ground_point(K: np.ndarray, T_truck_cam: np.ndarray, u: float, v: float,
                 max_ray_range_m: float) -> Optional[np.ndarray]:
    """Road-plane intersection of a pixel ray, rejected when farther than max_ray_range_m from the camera."""
    g = pixel_to_ground(K, T_truck_cam, u, v, 0.0)
    if g is None:
        return None
    cam_xy = T_truck_cam[:2, 3]
    if math.hypot(g[0] - cam_xy[0], g[1] - cam_xy[1]) > max_ray_range_m:
        return None
    return g


def center_from_contact(g_xy: Sequence[float], cam_xy: Sequence[float], yaw: float,
                        length: float, width: float) -> np.ndarray:
    """Move the visible contact point to the vehicle centre.

    The lowest image point of a box lies on the near side of the vehicle. Along the ground-plane
    viewing direction u the centre is 0.5 * (length * c + width * s) farther, with c = |u . heading|
    and s = sqrt(1 - c^2).
    """
    g = np.asarray(g_xy, dtype=float)
    d = g - np.asarray(cam_xy, dtype=float)
    norm = float(np.hypot(d[0], d[1]))
    if norm < 1e-9:
        return g.copy()
    u = d / norm
    c = abs(u[0] * math.cos(yaw) + u[1] * math.sin(yaw))
    s = math.sqrt(max(0.0, 1.0 - c * c))
    return g + u * 0.5 * (length * c + width * s)


# ------------------------------------------------------------------ geometry error table
def geometry_check(adapted_dir: Path, cfg: Dict[str, Any], scenes: Optional[List[str]] = None,
                   include_auxiliary: bool = True) -> pd.DataFrame:
    """Contact-point back-projection error of every visible keyframe box.

    Columns include the raw error to the box centre, the distance of the raw contact point to the
    true footprint, the error after center_from_contact (true yaw and size) with signed components,
    and the optical-axis depth errors of the contact-point and box-width estimators.
    """
    adapted_dir = Path(adapted_dir)
    ocfg = cfg["oracle"]
    manifest = read_json(adapted_dir / "manifest.json")
    cams = list(manifest["cameras"]) + (list(manifest["auxiliary_cameras"]) if include_auxiliary else [])
    rows = []
    for scene in manifest["scenes"]:
        if scenes and scene not in scenes:
            continue
        for cam in cams:
            for fr in iter_frames(adapted_dir, scene, cam):
                if not fr["is_keyframe"]:
                    continue
                K, T = np.array(fr["K"]), np.array(fr["T_truck_cam"])
                T_inv = invert_T(T)
                for o in fr["gt_objects"]:
                    if not o["visible_in_camera"] or o["bbox_2d"] is None:
                        continue
                    x1, y1, x2, y2 = o["bbox_2d"]
                    g = ground_point(K, T, 0.5 * (x1 + x2), y2, ocfg["max_ray_range_m"])
                    row = {"scene": scene, "camera": cam, "camera_role": fr["camera_role"], "split": fr["split"],
                           "frame_id": fr["frame_id"], "track_id": o["track_id"], "class_name": o["class_name"],
                           "truncated": o["truncated"], "bottom_clipped": o["bottom_clipped"],
                           "range_m": o["range_m"], "zone": o["zone"], "hit": g is not None}
                    c = np.array(o["pos_xy"])
                    cam_c = transform_points(T_inv, np.array([[c[0], c[1], o["center_z"]]]))[0]
                    true_depth = float(cam_c[2])
                    width_px = x2 - x1
                    prior = ocfg["class_width_priors_m"][o["class_name"]]
                    row.update({"true_depth_m": true_depth,
                                "depth_boxwidth_m": float(K[0, 0] * prior / width_px) if width_px > 1 else np.nan})
                    if g is None:
                        row.update({"err_to_center_m": np.nan, "dist_to_footprint_m": np.nan,
                                    "err_corrected_m": np.nan, "err_x_m": np.nan, "err_y_m": np.nan,
                                    "depth_contact_m": np.nan})
                    else:
                        w, l, _ = o["size_wlh"]
                        corr = center_from_contact(g[:2], T[:2, 3], o["yaw"], l, w)
                        corr_cam = transform_points(T_inv, np.array([[corr[0], corr[1], o["center_z"]]]))[0]
                        row.update({"gx": float(g[0]), "gy": float(g[1]), "cx": float(c[0]), "cy": float(c[1]),
                                    "err_to_center_m": float(np.hypot(g[0] - c[0], g[1] - c[1])),
                                    "dist_to_footprint_m": float(Polygon(o["footprint_xy"]).distance(Point(g[0], g[1]))),
                                    "err_corrected_m": float(np.hypot(corr[0] - c[0], corr[1] - c[1])),
                                    "err_x_m": float(corr[0] - c[0]), "err_y_m": float(corr[1] - c[1]),
                                    "depth_contact_m": float(corr_cam[2])})
                    rows.append(row)
    return pd.DataFrame(rows)


def _bin_label(lo: float, hi: float) -> str:
    return "%g-%g" % (lo, hi)


def _binned(df: pd.DataFrame, bins: List[float]) -> pd.DataFrame:
    out = df.copy()
    idx = np.clip(np.digitize(out["range_m"], bins[1:-1], right=True), 0, len(bins) - 2)
    out["bin_lo"] = [bins[i] for i in idx]
    out["bin_hi"] = [bins[i + 1] for i in idx]
    return out


def _q90(x: pd.Series) -> float:
    return float(np.nanpercentile(x, 90))


def summarize_geometry(df: pd.DataFrame, range_bins: List[float]) -> pd.DataFrame:
    """Error statistics per camera and range bin; bottom-clipped boxes are reported on separate rows."""
    cols = ["camera", "bin_lo", "bin_hi", "range_bin", "bottom_clipped", "n", "center_err_median",
            "center_err_p90", "footprint_dist_median", "footprint_dist_p90", "corrected_err_median",
            "corrected_err_p90"]
    ok = df[df["hit"]] if len(df) else df
    if ok.empty:
        return pd.DataFrame(columns=cols)
    b = _binned(ok, range_bins)
    rows = []
    for (cam, lo, hi, clipped), g in b.groupby(["camera", "bin_lo", "bin_hi", "bottom_clipped"]):
        rows.append({"camera": cam, "bin_lo": lo, "bin_hi": hi, "range_bin": _bin_label(lo, hi),
                     "bottom_clipped": bool(clipped), "n": len(g),
                     "center_err_median": float(g["err_to_center_m"].median()),
                     "center_err_p90": _q90(g["err_to_center_m"]),
                     "footprint_dist_median": float(g["dist_to_footprint_m"].median()),
                     "footprint_dist_p90": _q90(g["dist_to_footprint_m"]),
                     "corrected_err_median": float(g["err_corrected_m"].median()),
                     "corrected_err_p90": _q90(g["err_corrected_m"])})
    return pd.DataFrame(rows, columns=cols)


# ------------------------------------------------------------------ range reliability
def compute_range_reliability(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Per-camera maximum reliable range from dev-scene keyframes that are not bottom-clipped.

    The maximum reliable range is the largest range-bin upper edge whose p90 footprint distance is
    at most gate_m with at least min_n samples. None when no bin qualifies.
    """
    ocfg, bins = cfg["oracle"], cfg["oracle"]["range_bins_m"]
    dev = df[(df["split"] == "dev") & df["hit"] & ~df["bottom_clipped"]] if len(df) else df
    cams: Dict[str, Any] = {}
    for cam in sorted(df["camera"].unique()) if len(df) else []:
        g = _binned(dev[dev["camera"] == cam], bins) if len(dev) else dev
        entries, best = [], None
        for lo, hi in zip(bins[:-1], bins[1:]):
            cell = g[(g["bin_lo"] == lo) & (g["bin_hi"] == hi)] if len(g) else g
            n = int(len(cell))
            p90 = _q90(cell["dist_to_footprint_m"]) if n else None
            ok = bool(n >= ocfg["min_n"] and p90 is not None and p90 <= ocfg["gate_m"])
            entries.append({"range_lo_m": lo, "range_hi_m": hi, "n": n, "footprint_p90_m": p90, "reliable": ok})
            if ok:
                best = hi
        cams[cam] = {"max_reliable_range_m": best, "bins": entries}
    return {"gate_m": ocfg["gate_m"], "min_n": ocfg["min_n"], "range_bins_m": bins, "fit_split": "dev",
            "cameras": cams}


def write_range_reliability(out_dir: Path, reliability: Dict[str, Any], provenance: str,
                            code_version: str, config_dir: Optional[Path] = None) -> List[Path]:
    """Write range_reliability.json and configs/range_reliability.yaml (real data only).

    Synthetic data produces range_reliability.synthetic.json only, never the frozen files.
    """
    out_dir = Path(out_dir)
    payload = dict(reliability, provenance=provenance, code_version=code_version)
    if provenance != REAL:
        path = out_dir / "range_reliability.synthetic.json"
        write_json(path, payload)
        return [path]
    require_real(provenance, RELIABILITY_JSON)
    write_json(out_dir / RELIABILITY_JSON, payload)
    yml = generated_config_path("range_reliability.yaml", config_dir)
    with open(yml, "w") as f:
        f.write("# Generated from real dev data by src/oracle.py. Do not edit by hand.\n")
        yaml.safe_dump({"range_reliability": {c: v["max_reliable_range_m"] for c, v in reliability["cameras"].items()}},
                       f, sort_keys=True)
    return [out_dir / RELIABILITY_JSON, yml]


def reliability_by_camera(reliability: Dict[str, Any]) -> Dict[str, Optional[float]]:
    return {c: v["max_reliable_range_m"] for c, v in reliability["cameras"].items()}


def apply_range_reliability(adapted_dir: Path, reliability: Dict[str, Any]) -> int:
    """Rewrite range_reliable in every frame record. Returns the number of rewritten objects.

    Visible vehicles get True when their range is within the camera's maximum reliable range
    (False when the camera has none); vehicles the camera does not see stay None.
    """
    limits = reliability_by_camera(reliability)
    n = 0
    for path in sorted(Path(adapted_dir, "frames").glob("*/*.jsonl")):
        cam = path.stem
        limit = limits.get(cam)
        lines = []
        with open(path, "r") as f:
            for line in f:
                rec = json.loads(line)
                for o in rec["gt_objects"]:
                    o["range_reliable"] = (None if not o["visible_in_camera"]
                                           else bool(limit is not None and o["range_m"] <= limit))
                    n += 1
                lines.append(json.dumps(rec))
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
    return n


# ------------------------------------------------------------------ measurement noise model
def compute_noise_model(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """sigma = mad_scale * MAD of the corrected centre error per camera and range bin.

    Signed x and y errors of dev keyframes that are not bottom-clipped are pooled, so sigma is a
    per-axis standard deviation suitable for a diagonal Kalman measurement covariance.
    """
    ocfg, bins = cfg["oracle"], cfg["oracle"]["range_bins_m"]
    dev = df[(df["split"] == "dev") & df["hit"] & ~df["bottom_clipped"]] if len(df) else df
    cams: Dict[str, Any] = {}
    for cam in sorted(df["camera"].unique()) if len(df) else []:
        g = _binned(dev[dev["camera"] == cam], bins) if len(dev) else dev
        entries = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            cell = g[(g["bin_lo"] == lo) & (g["bin_hi"] == hi)] if len(g) else g
            sigma = None
            if len(cell):
                e = np.concatenate([cell["err_x_m"].to_numpy(), cell["err_y_m"].to_numpy()])
                sigma = float(ocfg["mad_scale"] * np.median(np.abs(e - np.median(e))))
            entries.append({"range_lo_m": lo, "range_hi_m": hi, "n": int(len(cell)), "sigma_m": sigma})
        cams[cam] = entries
    return {"mad_scale": ocfg["mad_scale"],
            "bottom_clipped_noise_multiplier": ocfg["bottom_clipped_noise_multiplier"],
            "bottom_clipped_multiplier_kind": "prior, not a measurement", "fit_split": "dev", "cameras": cams}


class MeasurementNoiseModel:
    """sigma_xy(camera, range_m, bottom_clipped): per-axis position noise for the Kalman filter."""

    def __init__(self, model: Dict[str, Any]):
        self.model = model

    @classmethod
    def load(cls, path: Path) -> "MeasurementNoiseModel":
        return cls(json.loads(Path(path).read_text()))

    def sigma_xy(self, camera: str, range_m: float, bottom_clipped: bool = False) -> float:
        """Noise sigma in metres. Bins without data use the nearest bin of the same camera that has data;
        bottom-clipped boxes are multiplied by bottom_clipped_noise_multiplier (a prior)."""
        if camera not in self.model["cameras"]:
            raise KeyError("No noise model for camera %s" % camera)
        bins = [b for b in self.model["cameras"][camera] if b["sigma_m"] is not None]
        if not bins:
            raise KeyError("Camera %s has no usable range bin in the noise model" % camera)
        centre = lambda b: 0.5 * (b["range_lo_m"] + b["range_hi_m"])
        containing = [b for b in bins if b["range_lo_m"] <= range_m <= b["range_hi_m"]]
        chosen = containing[0] if containing else min(bins, key=lambda b: abs(centre(b) - range_m))
        sigma = chosen["sigma_m"]
        return sigma * self.model["bottom_clipped_noise_multiplier"] if bottom_clipped else sigma


def write_noise_model(out_dir: Path, model: Dict[str, Any], provenance: str, code_version: str) -> Path:
    """measurement_noise_model.json from real data; a '.synthetic' preview otherwise."""
    out_dir = Path(out_dir)
    payload = dict(model, provenance=provenance, code_version=code_version)
    if provenance != REAL:
        path = out_dir / "measurement_noise_model.synthetic.json"
    else:
        require_real(provenance, NOISE_JSON)
        path = out_dir / NOISE_JSON
    write_json(path, payload)
    return path


# ------------------------------------------------------------------ depth ablation and plots
def depth_ablation(df: pd.DataFrame, range_bins: List[float]) -> pd.DataFrame:
    """Optical-axis depth error: corrected contact point vs the box-width estimator (ablation only)."""
    cols = ["camera", "range_bin", "n", "contact_abs_err_median_m", "contact_abs_err_p90_m",
            "boxwidth_abs_err_median_m", "boxwidth_abs_err_p90_m"]
    ok = df[df["hit"] & ~df["bottom_clipped"] & ~df["truncated"]] if len(df) else df
    if ok.empty:
        return pd.DataFrame(columns=cols)
    b = _binned(ok, range_bins)
    rows = []
    for (cam, lo, hi), g in b.groupby(["camera", "bin_lo", "bin_hi"]):
        ec = (g["depth_contact_m"] - g["true_depth_m"]).abs()
        ew = (g["depth_boxwidth_m"] - g["true_depth_m"]).abs()
        rows.append({"camera": cam, "range_bin": _bin_label(lo, hi), "n": len(g),
                     "contact_abs_err_median_m": float(ec.median()), "contact_abs_err_p90_m": _q90(ec),
                     "boxwidth_abs_err_median_m": float(ew.median()), "boxwidth_abs_err_p90_m": _q90(ew)})
    return pd.DataFrame(rows, columns=cols)


def plot_geometry_error(summary: pd.DataFrame, provenance: str, path: Path) -> None:
    """One panel per camera, log-scale error axis, reliable (not bottom-clipped) boxes only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = summary[~summary["bottom_clipped"]] if len(summary) else summary
    cams = sorted(s["camera"].unique()) if len(s) else []
    fig, axes = plt.subplots(1, max(1, len(cams)), figsize=(3.6 * max(1, len(cams)), 3.8), squeeze=False)
    for ax, cam in zip(axes[0], cams):
        g = s[s["camera"] == cam].sort_values("bin_lo")
        x = 0.5 * (g["bin_lo"] + g["bin_hi"])
        ax.plot(x, g["footprint_dist_p90"].clip(lower=1e-3), "o-", label="footprint distance p90")
        ax.plot(x, g["corrected_err_p90"].clip(lower=1e-3), "s--", label="corrected centre error p90")
        ax.set_yscale("log")
        ax.set_title(cam, fontsize=9)
        ax.set_xlabel("range (m)")
        ax.grid(alpha=0.3, which="both")
    axes[0][0].set_ylabel("error (m, log scale)")
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Contact-point geometry error [%s data]" % provenance, fontsize=10)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ stage entry point
def run_oracle_stage(adapted_dir: Path, cfg: Dict[str, Any], provenance: str,
                     config_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Geometry check -> reliability -> noise model -> annotate frames. Returns the produced objects."""
    from .adapt_dataset import CODE_VERSION
    adapted_dir = Path(adapted_dir)
    df = geometry_check(adapted_dir, cfg)
    tables = adapted_dir / "tables"
    tables.mkdir(exist_ok=True)
    stamp_table(df, provenance).to_csv(tables / "oracle_geometry_check.csv", index=False)
    summary = summarize_geometry(df, cfg["oracle"]["range_bins_m"])
    stamp_table(summary, provenance).to_csv(tables / "oracle_geometry_summary.csv", index=False)
    stamp_table(depth_ablation(df, cfg["oracle"]["range_bins_m"]), provenance).to_csv(
        tables / "oracle_depth_ablation.csv", index=False)
    plot_geometry_error(summary, provenance, adapted_dir / "figures" / "oracle_geometry_error.png")
    reliability = compute_range_reliability(df, cfg)
    noise = compute_noise_model(df, cfg)
    paths = write_range_reliability(adapted_dir, reliability, provenance, CODE_VERSION, config_dir)
    paths.append(write_noise_model(adapted_dir, noise, provenance, CODE_VERSION))
    n = apply_range_reliability(adapted_dir, reliability)
    return {"geometry": df, "summary": summary, "reliability": reliability, "noise": noise,
            "paths": paths, "objects_annotated": n}


# ------------------------------------------------------------------ full oracle run
GeometryFn = Callable[[np.ndarray, np.ndarray, Sequence[float], str], Sequence[float]]
TrackerFn = Callable[[List[Tuple[float, float, float]]], List[Tuple[float, float]]]


def run_full_oracle(adapted_dir: Path, geometry_fn: GeometryFn, tracker_fn: Optional[TrackerFn] = None,
                    scenes: Optional[List[str]] = None) -> pd.DataFrame:
    """Run another member's geometry (and optionally tracker) on the oracle boxes.

    geometry_fn(K, T_truck_cam, bbox_xyxy, label) must return the estimated (x, y) of the vehicle
    centre in the truck frame. tracker_fn receives the time-ordered list of (time_s, x, y) of one
    ground-truth track in one camera and returns the smoothed (x, y) per entry. The result has one
    row per oracle detection with the position error against ground truth.
    """
    adapted_dir = Path(adapted_dir)
    manifest = read_json(adapted_dir / "manifest.json")
    rows = []
    for scene in manifest["scenes"]:
        if scenes and scene not in scenes:
            continue
        for cam in manifest["cameras"]:
            per_track: Dict[str, List[Dict[str, Any]]] = {}
            for fr in iter_frames(adapted_dir, scene, cam):
                K, T = np.array(fr["K"]), np.array(fr["T_truck_cam"])
                truth = {o["track_id"]: o for o in fr["gt_objects"]}
                for d in frame_oracle_detections(fr):
                    xy = geometry_fn(K, T, d["bbox_xyxy"], d["label"])
                    o = truth[d["gt_track_id"]]
                    per_track.setdefault(d["gt_track_id"], []).append({
                        "frame_id": fr["frame_id"], "t": fr["time_s"], "x": float(xy[0]), "y": float(xy[1]),
                        "tx": o["pos_xy"][0], "ty": o["pos_xy"][1], "split": fr["split"],
                        "range_m": o["range_m"]})
            for track, items in per_track.items():
                if tracker_fn is not None:
                    smooth = tracker_fn([(i["t"], i["x"], i["y"]) for i in items])
                    for i, (sx, sy) in zip(items, smooth):
                        i["x"], i["y"] = float(sx), float(sy)
                for i in items:
                    rows.append({"scene": scene, "camera": cam, "track_id": track, **i,
                                 "err_m": float(np.hypot(i["x"] - i["tx"], i["y"] - i["ty"]))})
    return pd.DataFrame(rows)
