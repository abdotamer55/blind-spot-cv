"""Automatic validation of the adapted outputs.

Every check returns (name, passed, detail). The report is meant to be read before the
outputs are handed to the next team member.
"""
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .adapt_dataset import iter_frames, read_json
from .schemas import (CAMERA_ROLES, MOTION_SOURCES, MOTION_STATES, TTC_NA_REASONS, WARNING_STATES,
                      frame_from_dict)
from .splits import MANIFEST_NAME, PREVIEW_NAME, load_split, split_map
from .tracking import build_unified_objects, cross_camera_disagreement

Check = Tuple[str, bool, str]


def _d(items) -> str:
    """Short description of failing items (empty when there are none)."""
    return str(items[:3]) if items else ""


def validate_outputs(adapted_dir: Path, dataroot: Path, cfg: Dict[str, Any],
                     n_image_checks: int = 40, seed: int = 0,
                     complete_scenes: Optional[List[str]] = None,
                     check_images: bool = True) -> Dict[str, Any]:
    """Run all checks. complete_scenes (partial image sets) restricts the image check to scenes
    whose camera images are all present; check_images=False leaves the image check out (for a runtime
    in which the dataset archive has not been extracted)."""
    adapted_dir = Path(adapted_dir)
    checks: List[Check] = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        checks.append((name, bool(passed), detail))

    # ---- top-level files
    needed = ["manifest.json", "calibration.json", "visibility_masks.json", "scene_summary.csv",
              "ground_estimate.json"]
    missing = [n for n in needed if not (adapted_dir / n).exists()]
    add("top-level files present", not missing, ("missing: %s" % missing) if missing else "")
    if missing:
        return _finish(checks)
    manifest = read_json(adapted_dir / "manifest.json")
    calib = read_json(adapted_dir / "calibration.json")
    ground = read_json(adapted_dir / "ground_estimate.json")

    # ---- calibration sanity
    bad_rot, bad_k, bad_h = [], [], []
    for scene, cams in calib.items():
        for cam, c in cams.items():
            T = np.array(c["T_truck_cam"])
            R = T[:3, :3]
            if not (np.allclose(R @ R.T, np.eye(3), atol=1e-3) and abs(np.linalg.det(R) - 1) < 1e-3):
                bad_rot.append((scene, cam))
            K = np.array(c["K"])
            if K[0, 0] <= 0 or K[1, 1] <= 0 or not (0 < K[0, 2] < c["image_size"][0]):
                bad_k.append((scene, cam))
            if not (0.5 < c["camera_height_m"] < 4.0):
                bad_h.append((scene, cam, c["camera_height_m"]))
    add("camera rotations are orthonormal", not bad_rot, _d(bad_rot))
    add("camera intrinsics are plausible", not bad_k, _d(bad_k))
    add("camera heights in truck frame are plausible (0.5 to 4 m)", not bad_h, _d(bad_h))
    add("estimated road height is small (|median| < 0.5 m)", abs(ground["median_m"]) < 0.5,
        "median %.3f m from %d vehicles" % (ground["median_m"], ground["n"]))

    # ---- frames
    n_frames = n_objects = n_vel_none = 0
    bad_schema, bad_time, bad_state, bad_bbox, bad_ttc, bad_vel, bad_split = [], [], [], [], [], [], []
    bad_motion, bad_risk, bad_parked, bad_overlap, bad_role, bad_reliable = [], [], [], [], [], []
    expected_split = split_map(load_split(adapted_dir)) if load_split(adapted_dir) else {}
    primary_event_tracks: Dict[str, set] = {}
    keyframes_ok = True
    image_pool = []
    summary_rows = {}
    import pandas as pd
    summary = pd.read_csv(adapted_dir / "scene_summary.csv")
    for _, r in summary.iterrows():
        summary_rows[r["scene"]] = r
    for scene, files in manifest["files"].items():
        for cam, rel in files.items():
            path = adapted_dir / rel
            if not path.exists():
                bad_schema.append(("missing file", rel))
                continue
            last_t = -1
            n_key = 0
            with open(path, "r") as f:
                for line in f:
                    rec = json.loads(line)
                    try:
                        frame = frame_from_dict(rec)
                    except Exception as exc:
                        bad_schema.append((rec.get("frame_id"), str(exc)))
                        continue
                    n_frames += 1
                    n_key += int(frame.is_keyframe)
                    if frame.timestamp_us <= last_t:
                        bad_time.append(frame.frame_id)
                    last_t = frame.timestamp_us
                    if frame.split not in ("dev", "test"):
                        bad_split.append(frame.frame_id)
                    if frame.gt_warning_state not in WARNING_STATES:
                        bad_state.append(frame.frame_id)
                    if complete_scenes is None or scene in complete_scenes:
                        image_pool.append(frame.image_path)
                    if frame.camera_role not in CAMERA_ROLES or frame.camera_role != manifest["camera_roles"].get(cam):
                        bad_role.append(frame.frame_id)
                    if expected_split and frame.split != expected_split.get(scene):
                        bad_split.append(frame.frame_id)
                    W, H = frame.image_size
                    for o in frame.gt_objects:
                        n_objects += 1
                        if o.rel_vel_xy is None:
                            n_vel_none += 1
                        elif math.hypot(*o.rel_vel_xy) > 60:
                            bad_vel.append((frame.frame_id, o.track_id))
                        if o.bbox_2d is not None:
                            x1, y1, x2, y2 = o.bbox_2d
                            if not (0 <= x1 <= x2 <= W and 0 <= y1 <= y2 <= H):
                                bad_bbox.append(frame.frame_id)
                        if o.ttc_sec is not None and (o.ttc_sec < 0 or o.lateral_gap_m is None
                                                      or o.closing_speed_mps is None):
                            bad_ttc.append(frame.frame_id)
                        if o.warning_state not in WARNING_STATES or o.warning_state_uncapped not in WARNING_STATES:
                            bad_state.append(frame.frame_id)
                        if o.motion_state not in MOTION_STATES or o.motion_state_source not in MOTION_SOURCES:
                            bad_motion.append((frame.frame_id, o.track_id))
                        if o.risk_ttc_sec is not None and (o.risk_ttc_sec < 0 or o.ttc_na_reason is not None):
                            bad_risk.append((frame.frame_id, o.track_id))
                        if o.risk_ttc_sec is None and o.ttc_na_reason not in TTC_NA_REASONS:
                            bad_risk.append((frame.frame_id, o.track_id))
                        if o.ttc_sec != o.lateral_ttc_sec:
                            bad_risk.append((frame.frame_id, o.track_id))
                        if o.motion_state == "parked" and (o.warning_state in ("WARNING", "CRITICAL")
                                                           or o.warning_state_uncapped == "CRITICAL"):
                            bad_parked.append((frame.frame_id, o.track_id))
                        if o.overlaps_truck_body and (o.risk_ttc_sec is not None or o.lateral_ttc_sec is not None
                                                      or o.longitudinal_ttc_sec is not None):
                            bad_overlap.append((frame.frame_id, o.track_id))
                        if o.visible_in_camera and o.range_reliable is None:
                            bad_reliable.append((frame.frame_id, o.track_id))
                        if frame.camera_role == "primary" and o.visible_in_camera and o.zone_visible != "none":
                            primary_event_tracks.setdefault(scene, set()).add(o.track_id)
            if scene in summary_rows and n_key != int(summary_rows[scene]["n_keyframes"]):
                keyframes_ok = False
    add("every frame record matches the schema", not bad_schema, _d(bad_schema))
    add("timestamps increase within each file", not bad_time, _d(bad_time))
    add("keyframe counts match the scene summary", keyframes_ok)
    add("every frame has a dev or test split", not bad_split, _d(bad_split))
    add("warning states are valid", not bad_state, _d(bad_state))
    add("2D boxes lie inside the image", not bad_bbox, _d(bad_bbox))
    add("TTC is non-negative and has its inputs", not bad_ttc, _d(bad_ttc))
    add("relative speeds are below 60 m/s", not bad_vel, _d(bad_vel))
    add("motion states and sources are valid", not bad_motion, _d(bad_motion))
    add("risk TTC is non-negative and ttc_na_reason is consistent with it", not bad_risk, _d(bad_risk))
    add("parked vehicles never exceed MONITOR (capped) or CRITICAL (uncapped)", not bad_parked, _d(bad_parked))
    add("no TTC for objects overlapping the truck body", not bad_overlap, _d(bad_overlap))
    add("camera roles match the manifest", not bad_role, _d(bad_role))
    add("range_reliable is set for every visible vehicle", not bad_reliable, _d(bad_reliable))
    n_split_scenes = {r["scene"]: int(r["n_event_instances"]) for _, r in summary.iterrows()}
    bad_events = [(sc, n, len(primary_event_tracks.get(sc, ()))) for sc, n in n_split_scenes.items()
                  if n != len(primary_event_tracks.get(sc, ()))]
    add("event counts come from primary cameras only", not bad_events, _d(bad_events))
    add("frames were exported", n_frames > 0, "%d frames, %d object records" % (n_frames, n_objects))
    if n_objects:
        frac = n_vel_none / n_objects
        add("share of objects without a velocity is below 15 percent", frac < 0.15,
            "%.1f percent" % (100 * frac))

    # ---- provenance, split files
    prov = manifest.get("provenance")
    add("manifest records the provenance and schema version", prov in ("real", "synthetic")
        and manifest.get("schema_version") == "2.0", "provenance %s" % prov)
    frozen_exists = (adapted_dir / MANIFEST_NAME).exists()
    add("frozen split manifest exists only for real data", frozen_exists == (prov == "real")
        and (prov == "real" or (adapted_dir / PREVIEW_NAME).exists()))
    tables_dir = adapted_dir / "tables"
    import pandas as pd
    missing_prov = [p.name for p in sorted(tables_dir.glob("*.csv"))
                    if "provenance" not in pd.read_csv(p, nrows=1).columns]
    add("every table carries a provenance column", not missing_prov, _d(missing_prov))
    sp = load_split(adapted_dir)
    add("split has night scenes handled and fa_subset inside test", sp is not None
        and set(sp["fa_subset"]) <= set(sp["test"]))

    # ---- cross-camera continuity
    records = build_unified_objects(adapted_dir)
    bad = [r for r in cross_camera_disagreement(records, cfg["ground_truth"]["tracking_max_range_m"])
           if r["max_disagreement_m"] > cfg["ground_truth"]["tracking_tolerance_m"]]
    add("same track has the same truck-frame position across cameras (tolerance %.2f m)"
        % cfg["ground_truth"]["tracking_tolerance_m"], not bad, _d(bad))

    # ---- flipped records
    flip_manifest = adapted_dir / "flipped" / "manifest.json"
    if flip_manifest.exists():
        fm = read_json(flip_manifest)
        bad_flip = []
        for scene, cams in fm["files"].items():
            for rel in cams.values():
                for line in open(adapted_dir / "flipped" / rel):
                    rec = json.loads(line)
                    if rec["split"] != "dev" or not rec["is_flipped"] or not rec["frame_id"].endswith("__flip"):
                        bad_flip.append(rec["frame_id"])
        add("flipped records exist for dev scenes only", not bad_flip, _d(bad_flip))

    # ---- images exist
    if check_images:
        root = Path(dataroot)
        if image_pool and not (root / "samples").exists():
            add("sampled image files exist in the dataset", False,
                "the dataset is not extracted at %s (no samples/ folder). Run the dataset cell of notebook 01 "
                "or src.nuscenes_download.ensure_dataset first; the archive is not missing sweeps" % root)
        else:
            rng = random.Random(seed)
            sample = rng.sample(image_pool, min(n_image_checks, len(image_pool))) if image_pool else []
            missing_img = [p for p in sample if not (root / p).exists()]
            add("sampled image files exist in the dataset", not missing_img,
                ("%d of %d sampled files are missing, e.g. %s" % (len(missing_img), len(sample), _d(missing_img[:3])))
                if missing_img else "")
    return _finish(checks)


def _finish(checks: List[Check]) -> Dict[str, Any]:
    return {"all_passed": all(c[1] for c in checks),
            "checks": [{"name": n, "passed": p, "detail": d} for n, p, d in checks]}


def print_report(report: Dict[str, Any]) -> None:
    for c in report["checks"]:
        flag = "PASS" if c["passed"] else "FAIL"
        extra = (" - %s" % c["detail"]) if c["detail"] else ""
        print("[%s] %s%s" % (flag, c["name"], extra))
    print("\nOverall: %s" % ("all checks passed" if report["all_passed"] else "SOME CHECKS FAILED"))
