"""Cross-camera continuity and coverage tables.

track_id is the global instance token, so the same vehicle keeps its id in every camera.

Outputs (below <adapted>/tables unless stated otherwise):
  unified_objects.jsonl          <adapted>/unified_objects.jsonl, one record per scene, keyframe
                                 and track: truck-frame state and the cameras that see it
  track_camera_handover.csv      ordered camera sequence and handover times per track
  zone_coverage.csv              geometric visible zone fraction per camera, per side, and the
                                 unions over primary cameras and over all cameras
  object_coverage.csv            per camera and range bin: share of ground-truth vehicles inside a
                                 zone that the camera sees, truncated share, bottom-clipped share
  figures/uncovered_zone_regions.png
"""
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from .adapt_dataset import _clean, iter_frames, read_json
from .provenance import stamp_table

ZONE_SIDES = ("left", "right")


def _keyframe_observations(adapted_dir: Path, manifest: Dict[str, Any]
                           ) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """(sample time, track) -> truck-frame state and per-camera observations, keyframes of all cameras.

    Keyframes of different cameras are grouped by their dataset sample, which is the common
    annotation instant. Each camera keeps its own timestamp because the cameras are not
    triggered at exactly the same moment.
    """
    groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for scene in manifest["scenes"]:
        for cam, role in manifest["camera_roles"].items():
            for fr in iter_frames(adapted_dir, scene, cam):
                if not fr["is_keyframe"]:
                    continue
                key_time = round(fr["time_s"] * 2) / 2.0           # keyframes are 0.5 s apart
                for o in fr["gt_objects"]:
                    g = groups.setdefault((scene, "%s|%.1f" % (o["track_id"], key_time)), {
                        "scene": scene, "t_key_s": key_time, "track_id": o["track_id"], "obs": {}})
                    g["obs"][cam] = {"role": role, "time_s": fr["time_s"], "pos_xy": o["pos_xy"],
                                     "rel_vel_xy": o["rel_vel_xy"], "range_m": o["range_m"],
                                     "visible": bool(o["visible_in_camera"]),
                                     "timestamp_us": fr["timestamp_us"], "yaw": o["yaw"],
                                     "ego_speed_mps": fr["ego_speed_mps"]}
    return groups


def build_unified_objects(adapted_dir: Path) -> List[Dict[str, Any]]:
    """One record per scene, keyframe time and track with the state seen by each camera."""
    adapted_dir = Path(adapted_dir)
    manifest = read_json(adapted_dir / "manifest.json")
    recs = []
    origin_xy = [float(v) for v in manifest["truck_origin_in_ego"][:2]]
    # One record per vehicle and instant, listing the cameras that see it.
    for g in _keyframe_observations(adapted_dir, manifest).values():
        cams_seeing = sorted(c for c, ob in g["obs"].items() if ob["visible"])
        ref_cam = sorted(g["obs"])[0]
        ref = g["obs"][ref_cam]
        recs.append({"scene": g["scene"], "t_key_s": g["t_key_s"], "track_id": g["track_id"],
                     "pos_xy": ref["pos_xy"], "rel_vel_xy": ref["rel_vel_xy"], "range_m": ref["range_m"],
                     "cameras_seeing": cams_seeing, "truck_origin_xy": origin_xy,
                     "per_camera": {c: {"time_s": ob["time_s"], "pos_xy": ob["pos_xy"],
                                        "timestamp_us": ob["timestamp_us"], "yaw": ob["yaw"],
                                        "ego_speed_mps": ob["ego_speed_mps"]}
                                    for c, ob in sorted(g["obs"].items())}})
    return sorted(recs, key=lambda r: (r["scene"], r["t_key_s"], r["track_id"]))


def compensated_positions(record: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Each camera's truck-frame position expressed in the truck frame of the first camera (sorted).

    A keyframe box is annotated once, at the sample time, so it is the same world point for every
    camera. The truck frame, however, is attached to the ego pose of each camera's own timestamp,
    and the cameras are not triggered at the same instant. The positions therefore differ only by
    the ego motion between the two camera timestamps. That motion is rebuilt from stored values:

    * rotation: the box has one world yaw, so its truck-frame yaw changes by minus the ego yaw
      change, which gives the ego rotation between the two cameras exactly;
    * translation: the ego moves along its heading with its speed for the (absolute) time between
      the two camera timestamps.

    Records without timestamps and yaw (older files) are returned without compensation.
    """
    cams = sorted(record["per_camera"])
    obs = {c: record["per_camera"][c] for c in cams}
    pos = {c: np.array(ob["pos_xy"], dtype=float) for c, ob in obs.items()}
    ref = cams[0]
    if any(k not in obs[c] or obs[c][k] is None for c in cams for k in ("timestamp_us", "yaw")):
        return pos
    origin = np.array(record.get("truck_origin_xy", [0.0, 0.0]), dtype=float)
    out = {ref: pos[ref]}
    for c in cams[1:]:
        delta = obs[ref]["yaw"] - obs[c]["yaw"]                      # ego yaw of camera c minus the reference
        delta = math.atan2(math.sin(delta), math.cos(delta))
        rot = np.array([[math.cos(delta), -math.sin(delta)], [math.sin(delta), math.cos(delta)]])
        speeds = [s for s in (obs[c].get("ego_speed_mps"), obs[ref].get("ego_speed_mps")) if s is not None]
        speed = float(np.mean(speeds)) if speeds else 0.0
        dt = (obs[c]["timestamp_us"] - obs[ref]["timestamp_us"]) * 1e-6
        out[c] = rot @ (pos[c] + origin) + np.array([speed * dt, 0.0]) - origin
    return out


def cross_camera_disagreement(records: List[Dict[str, Any]], max_range_m: float) -> List[Dict[str, Any]]:
    """Largest position disagreement between cameras per record (records within max_range_m only)."""
    rows = []
    for r in records:
        if r["range_m"] > max_range_m or len(r["per_camera"]) < 2:
            continue
        pos = compensated_positions(r)
        pts = np.array(list(pos.values()))
        spread = float(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)))
        rows.append({"scene": r["scene"], "t_key_s": r["t_key_s"], "track_id": r["track_id"],
                     "n_cameras": len(pts), "max_disagreement_m": spread})
    return rows


def handover_table(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Ordered camera sequence of each track. A new row starts whenever the set of seeing cameras changes."""
    by_track: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_track[(r["scene"], r["track_id"])].append(r)
    rows = []
    for (scene, track), recs in sorted(by_track.items()):
        # Walk through the track in time and close a segment when the set of cameras changes.
        recs.sort(key=lambda r: r["t_key_s"])
        step, cur, start = 0, None, None
        for i, r in enumerate(recs):
            cams = "+".join(r["cameras_seeing"]) or "none"
            if cams != cur:
                if cur is not None:
                    rows.append({"scene": scene, "track_id": track, "step": step, "cameras": cur,
                                 "t_start_s": start, "t_end_s": recs[i - 1]["t_key_s"],
                                 "handover_time_s": r["t_key_s"]})
                    step += 1
                cur, start = cams, r["t_key_s"]
        rows.append({"scene": scene, "track_id": track, "step": step, "cameras": cur, "t_start_s": start,
                     "t_end_s": recs[-1]["t_key_s"], "handover_time_s": np.nan})
    return pd.DataFrame(rows, columns=["scene", "track_id", "step", "cameras", "t_start_s", "t_end_s",
                                       "handover_time_s"])


def zone_coverage_table(adapted_dir: Path) -> pd.DataFrame:
    """Geometric visible fraction per scene, camera and side plus the union rows."""
    vis = read_json(Path(adapted_dir) / "visibility_masks.json")
    manifest = read_json(Path(adapted_dir) / "manifest.json")
    rows = []
    for scene, cams in vis.items():
        for side in ZONE_SIDES:
            inside = np.array(next(iter(cams.values()))[side]["inside"], dtype=bool)
            # Fraction of the zone each camera sees, then the union over groups of cameras.
            n_inside = int(inside.sum())
            for cam, grids in cams.items():
                rows.append({"scene": scene, "camera": cam, "role": manifest["camera_roles"][cam],
                             "side": side, "visible_fraction": grids[side]["visible_fraction"]})
            for label, roles in (("union_primary", ("primary",)), ("union_including_auxiliary", ("primary", "auxiliary"))):
                seen = np.zeros_like(inside)
                for cam, grids in cams.items():
                    if manifest["camera_roles"][cam] in roles:
                        seen |= np.array(grids[side]["visible"], dtype=bool)
                rows.append({"scene": scene, "camera": label, "role": "union", "side": side,
                             "visible_fraction": float(seen.sum() / n_inside) if n_inside else 0.0})
    return pd.DataFrame(rows)


def object_coverage_table(adapted_dir: Path, range_bins: List[float]) -> pd.DataFrame:
    """Per camera and range bin: of the keyframe vehicles geometrically inside a zone, how many does
    the camera see, how many of those are truncated or bottom-clipped."""
    adapted_dir = Path(adapted_dir)
    manifest = read_json(adapted_dir / "manifest.json")
    recs = []
    for scene in manifest["scenes"]:
        for cam in manifest["camera_roles"]:
            for fr in iter_frames(adapted_dir, scene, cam):
                if not fr["is_keyframe"]:
                    continue
                for o in fr["gt_objects"]:
                    if o["zone"] != "none":
                        recs.append({"camera": cam, "role": manifest["camera_roles"][cam],
                                     "range_m": o["range_m"], "visible": o["visible_in_camera"],
                                     "truncated": o["truncated"], "bottom_clipped": o["bottom_clipped"]})
    cols = ["camera", "role", "range_bin", "n_in_zone", "n_visible", "visible_share",
            "truncated_share", "bottom_clipped_share"]
    if not recs:
        return pd.DataFrame(columns=cols)
    # Group by camera and range bin.
    df = pd.DataFrame(recs)
    df["range_bin"] = pd.cut(df["range_m"], bins=range_bins, include_lowest=True).astype(str)
    rows = []
    for (cam, role, rb), g in df.groupby(["camera", "role", "range_bin"], observed=True):
        vis = g[g["visible"]]
        rows.append({"camera": cam, "role": role, "range_bin": rb, "n_in_zone": len(g),
                     "n_visible": len(vis), "visible_share": len(vis) / len(g),
                     "truncated_share": float(vis["truncated"].mean()) if len(vis) else np.nan,
                     "bottom_clipped_share": float(vis["bottom_clipped"].mean()) if len(vis) else np.nan})
    return pd.DataFrame(rows, columns=cols)


def uncovered_regions_figure(adapted_dir: Path, cfg: Dict[str, Any], provenance: str, path: Path) -> None:
    """Zone cells that no primary camera sees (red) and cells only auxiliary cameras see (orange)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vis = read_json(Path(adapted_dir) / "visibility_masks.json")
    manifest = read_json(Path(adapted_dir) / "manifest.json")
    scene = sorted(vis)[0]
    cams = vis[scene]
    fig, ax = plt.subplots(figsize=(5, 6))
    for side in ZONE_SIDES:
        g0 = next(iter(cams.values()))[side]
        inside = np.array(g0["inside"], dtype=bool)
        prim = np.zeros_like(inside)
        aux = np.zeros_like(inside)
        for cam, grids in cams.items():
            target = prim if manifest["camera_roles"][cam] == "primary" else aux
            target |= np.array(grids[side]["visible"], dtype=bool)
        c = g0["cell_m"]
        for iy, ix in zip(*np.nonzero(inside)):
            colour = "#b3e5b3" if prim[iy, ix] else ("#ffb74d" if aux[iy, ix] else "#d32f2f")
            x0, y0 = g0["x_min"] + ix * c, g0["y_min"] + iy * c
            ax.add_patch(plt.Rectangle((-(y0 + c), x0), c, c, color=colour, lw=0))
    ax.set_xlim(-6, 6)
    ax.set_ylim(-8, 6)
    ax.set_aspect("equal")
    ax.set_xlabel("lateral (m), left side on the left")
    ax.set_ylabel("forward X (m)")
    ax.set_title("Zone coverage, %s [%s data]\ngreen: primary, orange: auxiliary only, red: uncovered" % (scene, provenance),
                 fontsize=9)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_tracking_and_coverage_tables(adapted_dir: Path, cfg: Dict[str, Any], provenance: str) -> Dict[str, Path]:
    """Write unified_objects.jsonl and the handover and coverage tables."""
    adapted_dir = Path(adapted_dir)
    tables = adapted_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    records = build_unified_objects(adapted_dir)
    out: Dict[str, Path] = {}
    out["unified_objects"] = adapted_dir / "unified_objects.jsonl"
    with open(out["unified_objects"], "w") as f:
        for r in records:
            f.write(json.dumps(_clean(dict(r, provenance=provenance))) + "\n")
    out["handover"] = tables / "track_camera_handover.csv"
    stamp_table(handover_table(records), provenance).to_csv(out["handover"], index=False)
    out["zone_coverage"] = tables / "zone_coverage.csv"
    stamp_table(zone_coverage_table(adapted_dir), provenance).to_csv(out["zone_coverage"], index=False)
    out["object_coverage"] = tables / "object_coverage.csv"
    stamp_table(object_coverage_table(adapted_dir, cfg["oracle"]["range_bins_m"]), provenance).to_csv(
        out["object_coverage"], index=False)
    out["figure"] = adapted_dir / "figures" / "uncovered_zone_regions.png"
    uncovered_regions_figure(adapted_dir, cfg, provenance, out["figure"])
    return out
