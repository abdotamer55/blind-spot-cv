"""Evaluation of the Member 2 module on the adapted nuScenes data (dev scenes by default).

No detector exists yet, so the masks used here are SIMULATED from the ground-truth 3D boxes:

  * silhouette mask  convex hull of the projected 3D box (a stand-in for an instance mask),
  * degraded mask    the same mask with holes, detached speckles and optionally an attached
                     shadow strip below the vehicle (an assumption about detector defects).

Results therefore show how the geometry and the morphology behave, not how a real detector will.
The test split is never read unless it is requested explicitly.

Experiments (names follow the Blueprint):
  A2  raw anchor vs refined anchor      (evaluate_geometry with refine False / True, degraded masks)
  A6  calibration sensitivity           (camera pitch +-1 degree, camera height +-0.1 m)
  extra: assumed heading vs true heading, and the bias of bottom-clipped masks.
"""
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from .adapt_dataset import iter_frames, read_json
from .morphology_geometry import MorphParams, estimate_vehicle, mask_from_bbox
from .truck_frame import box_corners, invert_T, project_box
from .zones import build_zones


# ------------------------------------------------------------------ simulated masks
def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def box_silhouette_mask(K: np.ndarray, T_truck_cam: np.ndarray, center_xyz: Sequence[float],
                        size_wlh: Sequence[float], yaw: float, image_size: Sequence[int]
                        ) -> Optional[np.ndarray]:
    """Filled convex hull of the projected 3D box, clipped to the image. None when nothing is visible."""
    w, h = int(image_size[0]), int(image_size[1])
    info = project_box(K, invert_T(T_truck_cam), box_corners(center_xyz, size_wlh, rot_z(yaw)), (w, h))
    if not info["in_front"] or not info["segments"]:
        return None
    pts = np.vstack(info["segments"]).astype(np.float32)
    hull = cv2.convexHull(pts)
    hull = np.clip(hull, -1e5, 1e5)
    canvas = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(canvas, np.round(hull).astype(np.int32).reshape(-1, 2), 1)
    return canvas.astype(bool) if canvas.any() else None


DEFECT_LEVELS = {"mild": dict(holes=3, speckles=6, shadow=0.0),
                 "heavy": dict(holes=6, speckles=15, shadow=0.12)}


def degrade_mask(mask: np.ndarray, rng: np.random.Generator, level: str) -> np.ndarray:
    """Add detector-like defects: holes inside, speckles around (some below), a shadow strip (heavy)."""
    cfg = DEFECT_LEVELS[level]
    ys, xs = np.nonzero(mask)
    if ys.size < 40:
        return mask
    h, w = mask.shape
    x1, x2, y1, y2 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = x2 - x1 + 1, y2 - y1 + 1
    m = mask.astype(np.uint8).copy()
    for _ in range(cfg["holes"]):
        cx, cy = int(rng.integers(x1, x2 + 1)), int(rng.integers(y1, y2 + 1))
        cv2.circle(m, (cx, cy), int(rng.integers(1, max(2, min(bw, bh) // 10) + 1)), 0, -1)
    for _ in range(cfg["speckles"]):
        cx = int(rng.uniform(x1 - 0.3 * bw, x2 + 0.3 * bw))
        cy = int(rng.uniform(y1 - 0.3 * bh, y2 + 0.4 * bh))
        cv2.circle(m, (cx, cy), int(rng.integers(1, 4)), 1, -1)
    if cfg["shadow"] > 0:
        sh = max(2, int(round(cfg["shadow"] * bh)))
        xa, xb = x1 + int(0.2 * bw), x2 - int(0.2 * bw)
        m[min(h, y2 + 1):min(h, y2 + 1 + sh), max(0, xa):min(w, xb)] = 1
    return m.astype(bool)


def perturb_calibration(T_truck_cam: np.ndarray, pitch_deg: float = 0.0, dz_m: float = 0.0) -> np.ndarray:
    """The calibration the estimator believes: camera pitched by pitch_deg about its own x axis and
    shifted by dz_m along the truck z axis. The images stay as they are."""
    T = np.array(T_truck_cam, dtype=float)
    a = math.radians(pitch_deg)
    c, s = math.cos(a), math.sin(a)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    T[:3, :3] = T[:3, :3] @ Rx
    T[2, 3] += dz_m
    return T


# ------------------------------------------------------------------ evaluation loop
def iter_eval_objects(adapted_dir: Path, splits: Sequence[str] = ("dev",)) -> Iterator[Tuple[Dict, Dict]]:
    """(frame, gt_object) for visible vehicles on dev keyframes of the primary cameras."""
    adapted_dir = Path(adapted_dir)
    manifest = read_json(adapted_dir / "manifest.json")
    for scene in manifest["scenes"]:
        for cam in manifest["cameras"]:
            for fr in iter_frames(adapted_dir, scene, cam):
                if fr["split"] not in splits or not fr["is_keyframe"] or fr.get("is_flipped"):
                    continue
                for o in fr["gt_objects"]:
                    if o["visible_in_camera"] and o["bbox_2d"] is not None:
                        yield fr, o


def evaluate_geometry(adapted_dir: Path, cfg: Dict[str, Any], mask_source: str = "silhouette",
                      noise: Optional[str] = None, refine: bool = True, yaw_source: str = "assumed",
                      pitch_deg: float = 0.0, dz_m: float = 0.0, splits: Sequence[str] = ("dev",),
                      params: Optional[MorphParams] = None, seed: int = 0,
                      max_objects: Optional[int] = None) -> pd.DataFrame:
    """One row per visible object: estimated vs ground-truth centre and zone.

    mask_source 'silhouette' (hull of the projected box) or 'bbox' (filled rectangle).
    noise None | 'mild' | 'heavy'. yaw_source 'assumed' (params.yaw_rad) or 'oracle' (true heading).
    pitch_deg and dz_m perturb the calibration the estimator uses, not the masks.
    """
    zones = build_zones(cfg)
    rows: List[Dict[str, Any]] = []
    for n, (fr, o) in enumerate(iter_eval_objects(adapted_dir, splits)):
        if max_objects and n >= max_objects:
            break
        K, T_true = np.array(fr["K"]), np.array(fr["T_truck_cam"])
        W, H = fr["image_size"]
        if mask_source == "bbox":
            mask = mask_from_bbox(o["bbox_2d"], (H, W))
        else:
            mask = box_silhouette_mask(K, T_true, [o["pos_xy"][0], o["pos_xy"][1], o["center_z"]],
                                       o["size_wlh"], o["yaw"], (W, H))
        base = {"scene": fr["scene"], "camera": fr["camera"], "frame_id": fr["frame_id"],
                "track_id": o["track_id"], "class_name": o["class_name"], "range_m": o["range_m"],
                "bottom_clipped": bool(o["bottom_clipped"]), "truncated": bool(o["truncated"]),
                "gt_zone": o["zone"], "split": fr["split"]}
        if mask is None:
            rows.append(dict(base, valid=False))
            continue
        if noise:
            mask = degrade_mask(mask, np.random.default_rng(seed + n), noise)
        T_est = perturb_calibration(T_true, pitch_deg, dz_m)
        est = estimate_vehicle(K, T_est, mask, o["class_name"], cfg, params, zones, refine,
                               yaw=o["yaw"] if yaw_source == "oracle" else None)
        if est is None:
            rows.append(dict(base, valid=False))
            continue
        gt = np.array(o["pos_xy"], dtype=float)
        e = np.array(est.center_xy) - gt
        cam_xy = T_true[:2, 3]
        ray = gt - cam_xy
        ray = ray / max(float(np.hypot(*ray)), 1e-9)
        rows.append(dict(base, valid=True, est_zone=est.zone, est_clipped=est.bottom_clipped, method=est.method,
                         err_center_m=float(np.hypot(*e)), err_along_m=float(e @ ray),
                         err_across_m=float(e @ np.array([-ray[1], ray[0]]))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ summaries
def _bin_index(range_m: pd.Series, bins: List[float]) -> pd.Series:
    idx = np.clip(np.digitize(range_m, bins[1:-1], right=True), 0, len(bins) - 2)
    return pd.Series(["%g-%g" % (bins[i], bins[i + 1]) for i in idx], index=range_m.index)


def summarize_errors(df: pd.DataFrame, bins: List[float], by_clipped: bool = True) -> pd.DataFrame:
    """Centre error per range bin (and per bottom_clipped flag)."""
    ok = df[df["valid"]].copy() if len(df) else df
    if ok.empty:
        return pd.DataFrame()
    ok["range_bin"] = _bin_index(ok["range_m"], bins)
    keys = ["range_bin"] + (["bottom_clipped"] if by_clipped else [])
    g = ok.groupby(keys)
    out = g.agg(n=("err_center_m", "size"), err_median_m=("err_center_m", "median"),
                err_p90_m=("err_center_m", lambda x: float(np.percentile(x, 90))),
                along_median_m=("err_along_m", "median")).reset_index()
    out["order"] = out["range_bin"].map(lambda s: float(s.split("-")[0]))
    return out.sort_values(["order"] + (["bottom_clipped"] if by_clipped else [])).drop(columns="order")


def zone_report(df: pd.DataFrame) -> Dict[str, float]:
    """Zone agreement with the ground truth, and the in-zone detection quality (left or right vs none)."""
    ok = df[df["valid"]] if len(df) else df
    if ok.empty:
        return {"n": 0}
    gt_in = ok["gt_zone"].isin(["left", "right"])
    est_in = ok["est_zone"].isin(["left", "right"])
    tp, fp, fn = int((gt_in & est_in).sum()), int((~gt_in & est_in).sum()), int((gt_in & ~est_in).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp and prec == prec and rec == rec else float("nan")
    return {"n": int(len(ok)), "zone_agreement": float((ok["gt_zone"] == ok["est_zone"]).mean()),
            "gt_in_zone": int(gt_in.sum()), "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1}


# ------------------------------------------------------------------ the named experiments
def run_a2(adapted_dir: Path, cfg: Dict[str, Any], level: str = "heavy", seed: int = 0,
           splits: Sequence[str] = ("dev",), max_objects: Optional[int] = None) -> Dict[str, pd.DataFrame]:
    """A2: anchor from the raw (degraded) mask vs from the refined mask, with clean masks as the reference."""
    return {"clean_raw": evaluate_geometry(adapted_dir, cfg, noise=None, refine=False, splits=splits,
                                           seed=seed, max_objects=max_objects),
            "degraded_raw": evaluate_geometry(adapted_dir, cfg, noise=level, refine=False, splits=splits,
                                              seed=seed, max_objects=max_objects),
            "degraded_refined": evaluate_geometry(adapted_dir, cfg, noise=level, refine=True, splits=splits,
                                                  seed=seed, max_objects=max_objects)}


A6_CASES = [("baseline", 0.0, 0.0), ("pitch +1 deg", 1.0, 0.0), ("pitch -1 deg", -1.0, 0.0),
            ("height +0.1 m", 0.0, 0.1), ("height -0.1 m", 0.0, -0.1)]


def run_a6(adapted_dir: Path, cfg: Dict[str, Any], splits: Sequence[str] = ("dev",),
           max_objects: Optional[int] = None) -> Dict[str, pd.DataFrame]:
    """A6: calibration sensitivity, clean masks, refined anchor."""
    return {name: evaluate_geometry(adapted_dir, cfg, noise=None, refine=True, pitch_deg=p, dz_m=dz,
                                    splits=splits, max_objects=max_objects) for name, p, dz in A6_CASES}


def run_yaw_check(adapted_dir: Path, cfg: Dict[str, Any], splits: Sequence[str] = ("dev",),
                  max_objects: Optional[int] = None) -> Dict[str, pd.DataFrame]:
    """Cost of assuming yaw = 0: assumed heading vs the true heading (an upper bound, not a method)."""
    return {"assumed_yaw": evaluate_geometry(adapted_dir, cfg, yaw_source="assumed", splits=splits,
                                             max_objects=max_objects),
            "oracle_yaw": evaluate_geometry(adapted_dir, cfg, yaw_source="oracle", splits=splits,
                                            max_objects=max_objects)}


def f1_from_counts(tp: int, fp: int, fn: int) -> Dict[str, float]:
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def run_clipped_shift_cv(adapted_dir: Path, cfg: Dict[str, Any], grid: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
                         splits: Sequence[str] = ("dev",), max_objects: Optional[int] = None
                         ) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Choose the shift of clipped estimates by leave-one-scene-out validation (dev scenes only).

    For every scene, the shift with the best in-zone F1 on the other scenes is applied to the held-out
    scene. Returns (grid table with in-sample scores, per-scene table with the held-out scores).
    """
    runs = {s: evaluate_geometry(adapted_dir, cfg, splits=splits, max_objects=max_objects,
                                 params=MorphParams(clipped_policy="shift", clipped_shift_m=s)) for s in grid}

    def counts(df: pd.DataFrame) -> Tuple[int, int, int]:
        ok = df[df["valid"]]
        g, e = ok["gt_zone"].isin(["left", "right"]), ok["est_zone"].isin(["left", "right"])
        return int((g & e).sum()), int((~g & e).sum()), int((g & ~e).sum())

    grid_rows = [dict(shift_m=s, **dict(zip(("tp", "fp", "fn"), counts(runs[s]))),
                      **f1_from_counts(*counts(runs[s]))) for s in grid]
    scenes = sorted(runs[grid[0]]["scene"].unique())
    cv_rows = []
    for sc in scenes:
        best = max(grid, key=lambda s: f1_from_counts(*counts(runs[s][runs[s]["scene"] != sc]))["f1"])
        tp, fp, fn = counts(runs[best][runs[best]["scene"] == sc])
        tp0, fp0, fn0 = counts(runs[grid[0]][runs[grid[0]]["scene"] == sc])
        cv_rows.append({"held_out_scene": sc, "shift_chosen_m": best, "tp": tp, "fp": fp, "fn": fn,
                        "tp_no_shift": tp0, "fp_no_shift": fp0, "fn_no_shift": fn0})
    return pd.DataFrame(grid_rows), pd.DataFrame(cv_rows)


def compare_table(results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per variant: n, centre error median / p90, zone agreement, in-zone F1."""
    rows = []
    for name, df in results.items():
        ok = df[df["valid"]] if len(df) else df
        z = zone_report(df)
        rows.append({"variant": name, "n": int(len(ok)),
                     "dropped": int(len(df) - len(ok)),
                     "err_median_m": float(ok["err_center_m"].median()) if len(ok) else float("nan"),
                     "err_p90_m": float(np.percentile(ok["err_center_m"], 90)) if len(ok) else float("nan"),
                     "zone_agreement": z.get("zone_agreement", float("nan")),
                     "in_zone_f1": z.get("f1", float("nan")), "gt_in_zone": z.get("gt_in_zone", 0)})
    return pd.DataFrame(rows)


def write_report(out_dir: Path, tables: Dict[str, pd.DataFrame], meta: Dict[str, Any]) -> List[Path]:
    """Write every table as CSV and the run description as JSON."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, df in tables.items():
        p = out_dir / ("%s.csv" % name)
        df.to_csv(p, index=False)
        paths.append(p)
    p = out_dir / "run_meta.json"
    p.write_text(json.dumps(meta, indent=2, default=str))
    paths.append(p)
    return paths
