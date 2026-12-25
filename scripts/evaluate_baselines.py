"""Member 3 ablations and tracked outputs: tracking gate, measurement noise, raw vs Kalman speed,
BEV Hungarian matching vs ByteTrack, and the oracle experiment (ground-truth 2D boxes).

python scripts/evaluate_baselines.py --project <computer_vision> --raw <nuScenes folder> --weights <fine-tuned .pt>

Writes outputs/ablations/tracking_<split>.csv and outputs/<scene>/<camera>/
{tracks.json, view.json, overlay_frames/}.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src import detector_tracker as dt                          # noqa: E402
from src.config import load_config                              # noqa: E402
from src.morphology_geometry import process_frame_with_meta   # noqa: E402
from src.oracle import MeasurementNoiseModel                    # noqa: E402
from src.schemas import Detection                               # noqa: E402
from src.zones import build_zones, truck_body_polygon           # noqa: E402

CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


# One sequence = the keyframes of one primary camera in one scene, in time order.
def load_sequences(adapted, split):
    for f in sorted(adapted.rglob("CAM_*.jsonl")):
        if "flip" in str(f).lower() or f.stem not in CAMERAS:
            continue
        frames = [json.loads(line) for line in f.open()]
        frames = [r for r in frames if r["is_keyframe"] and r["split"] == split]
        if frames:
            yield sorted(frames, key=lambda r: r["time_s"])


def measure(frame, raw, cfg, noise, max_r, mask_dir, track_model=None):
    """Detector, ground-truth and oracle measurements of one frame.

    With track_model the detections also carry the id that ultralytics ByteTrack gave them.
    """
    dets = dt.detect(raw / frame["image_path"], mask_dir=mask_dir)
    ids = byte_ids(track_model, raw / frame["image_path"], dets) if track_model else [None] * len(dets)
    # Project every mask to the road (Member 2 geometry).
    out, kept, _ = process_frame_with_meta(frame, dets, cfg)
    gts = [g for g in frame["gt_objects"] if g["bbox_2d"]]
    found = []
    for k, i in enumerate(kept):
        box = out.vehicle_3d_boxes[k]
        xy = box.center_xyz[:2]
        r = float(np.hypot(*xy))
        if r > max_r:
            continue
        # Link the detection to a ground-truth vehicle, used only for scoring.
        iou = [dt.box_iou(dets[i].bbox_xyxy, g["bbox_2d"]) for g in gts]
        g = gts[int(np.argmax(iou))] if iou and max(iou) >= 0.5 else None
        sigma = noise.sigma_xy(frame["camera"], r, out.truncated_flags[k])
        found.append({"xy": xy, "sigma": max(sigma, 0.1), "gt": g, "label": dets[i].label,
                      "box": box, "bbox": dets[i].bbox_xyxy, "mask_path": dets[i].mask_path, "zone": out.zone_hits[k], "truncated": out.truncated_flags[k],
                      "byte_id": ids[i]})
    truth = [{"xy": g["pos_xy"], "sigma": 0.5, "gt": g} for g in gts
             if g["visible_in_camera"] and g["range_m"] <= max_r]
    # Oracle experiment (A5): ground-truth 2D boxes through EXACTLY the same geometry and tracker as
    # the detector (including the correction for bottom-clipped vehicles); only the detector differs.
    seen = [g for g in gts if g["visible_in_camera"] and g["bbox_2d"]]
    boxes = [Detection(g["class_name"], 1.0, tuple(g["bbox_2d"]), None, bool(g["truncated"])) for g in seen]
    out_o, kept_o, _ = process_frame_with_meta(frame, boxes, cfg)
    oracle = []
    for k, i in enumerate(kept_o):
        x, y, _ = out_o.vehicle_3d_boxes[k].center_xyz
        r, g = float(np.hypot(x, y)), seen[i]
        if r <= max_r:
            oracle.append({"xy": [x, y], "sigma": max(noise.sigma_xy(frame["camera"], r, g["bottom_clipped"]), 0.1),
                           "gt": g, "label": g["class_name"], "truncated": out_o.truncated_flags[k],
                           "box": out_o.vehicle_3d_boxes[k], "bbox": g["bbox_2d"], "mask_path": None,
                           "zone": out_o.zone_hits[k]})
    return found, truth, oracle


def byte_ids(model, image_path, dets):
    """ByteTrack id (or None) of every detection, found by box overlap."""
    res = model.track(str(image_path), persist=True, tracker="bytetrack.yaml", verbose=False)[0]
    if res.boxes.id is None:
        return [None] * len(dets)
    boxes, ids = res.boxes.xyxy.cpu().numpy().tolist(), res.boxes.id.int().tolist()
    # One-to-one: every ByteTrack id goes to at most one detection (best overlaps first).
    pairs = sorted(((dt.box_iou(d.bbox_xyxy, b), i, j) for i, d in enumerate(dets)
                    for j, b in enumerate(boxes)), reverse=True)
    out, used = [None] * len(dets), set()
    for iou, i, j in pairs:
        if iou >= 0.5 and out[i] is None and j not in used:
            out[i] = ids[j]
            used.add(j)
    return out


class IdKalman:
    """Same Kalman filter, but the association comes from given ids (ByteTrack)."""

    def __init__(self):
        self.tracks, self.hits = {}, {}

    def step(self, t, measurements, ids):
        results = []
        for (x, y, sigma), i in zip(measurements, ids):
            if i is None:
                results.append(None)
                continue
            if i not in self.tracks:
                self.tracks[i] = [dt.KalmanFilter2D(x, y, sigma), t]
                self.hits[i] = 1
            else:
                kf, last = self.tracks[i]
                kf.predict(t - last)
                kf.update(x, y, sigma)
                self.tracks[i][1] = t
                self.hits[i] += 1
            results.append((i, self.tracks[i][0].s.copy()) if self.hits[i] >= 2 else None)
        return results


def save_overlay(image_path, view, out_file):
    """Frame with coloured masks and track ids (grey: track not confirmed yet)."""
    img = cv2.imread(str(image_path))
    if img is None:
        return
    for v in view:
        tid = v["track_id"]
        colour = (160, 160, 160) if tid is None else tuple(
            int(c) for c in np.random.default_rng(tid).integers(60, 255, 3))
        mask = cv2.imread(v["mask_path"], 0) if v["mask_path"] else None
        if mask is not None:
            img[mask > 0] = (0.5 * img[mask > 0] + 0.5 * np.array(colour)).astype(np.uint8)
        x1, y1, x2, y2 = [int(c) for c in v["bbox"]]
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(img, "new" if tid is None else "ID %d" % tid, (x1, max(y1 - 6, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2)
    scale = 960 / img.shape[1]
    cv2.imwrite(str(out_file), cv2.resize(img, None, fx=scale, fy=scale))


def yaw_rate(frames, poses, k):
    """Truck turn rate (rad/s) from the neighbouring ego poses."""
    a, b = frames[max(k - 1, 0)], frames[min(k + 1, len(frames) - 1)]
    def yaw(f):
        w, x, y, z = poses[f["timestamp_us"]]["rotation"]
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    d = yaw(b) - yaw(a)
    span = b["time_s"] - a["time_s"]
    return float(np.arctan2(np.sin(d), np.cos(d)) / span) if span > 0 else 0.0


def run(sequences, source, poses, origin, gate, cfg, fixed_sigma=None, byte=False):
    """Track every sequence. Returns (table row, tracks per sequence)."""
    switches = tracked = total = 0
    zones, body, gcfg = build_zones(cfg), truck_body_polygon(cfg), cfg["ground_truth"]
    err_kalman, err_raw, outputs = [], [], {}
    for frames, data in sequences:
        tracker, history, previous, records = IdKalman() if byte else dt.BEVTracker(gate_m=gate), {}, {}, []
        positions = {}                    # (time, map position) history of every track (for motion_state)
        for frame, items in zip(frames, data[source]):
            pose, t = poses[frame["timestamp_us"]], frame["time_s"]
            speed = frame["ego_speed_mps"]
            # Tracking is done in map coordinates so that the motion of the truck is removed.
            omega = yaw_rate(frames, poses, len(records))
            world = [dt.to_world(pose, origin, m["xy"]) for m in items]
            meas = [(x, y, fixed_sigma or m["sigma"]) for (x, y), m in zip(world, items)]
            results = tracker.step(t, meas, [m["byte_id"] for m in items]) if byte else tracker.step(t, meas)
            targets, view = [], []
            # Convert each confirmed track back to the truck frame and collect the errors.
            for m, z, res in zip(items, world, results):
                g = m["gt"]
                if g:
                    history.setdefault(g["track_id"], []).append(res and res[0])
                entry = {"track_id": None, "label": m.get("label"), "bbox": m.get("bbox"),
                         "mask_path": m.get("mask_path"), "raw_xy": list(m["xy"]),
                         "smooth_xy": None, "raw_vel": None, "kalman_vel": None,
                         "gt_xy": g["pos_xy"] if g else None,
                         "gt_vel": g["rel_vel_xy"] if g else None}
                view.append(entry)
                if res is None:
                    continue
                tid, state = res
                pos = dt.to_truck(pose, origin, state[:2])
                vel = dt.relative_velocity(pose, state[2:], speed or 0.0, omega, pos + origin)
                entry.update(track_id=tid, smooth_xy=pos.tolist(), kalman_vel=vel.tolist())
                if tid in previous and speed is not None and t > previous[tid][0]:
                    last_t, last_z = previous[tid]
                    raw_vel = dt.relative_velocity(pose, (z - last_z) / (t - last_t), speed, omega,
                                                   dt.to_truck(pose, origin, z) + origin)
                    entry["raw_vel"] = raw_vel.tolist()
                    if g and g["rel_vel_xy"] is not None:
                        err_kalman.append(np.linalg.norm(vel - g["rel_vel_xy"]))
                        err_raw.append(np.linalg.norm(raw_vel - g["rel_vel_xy"]))
                previous[tid] = (t, z)
                if source != "gt":
                    # smoothed position -> zone, lateral gap, motion state and TTC (input of Member 4)
                    positions.setdefault(tid, []).append((t, state[:2].copy()))
                    size = m["box"].size_wlh if m["box"] else m["gt"]["size_wlh"]
                    yaw = m["box"].yaw if m["box"] else 0.0
                    moving = dt.motion_state(positions[tid])
                    targets.append(dt.make_target(tid, m["label"], pos.tolist(), vel.tolist(), size, yaw,
                                                  m["truncated"], moving, zones, body, gcfg).to_dict())
            records.append({"frame_id": frame["frame_id"], "time_s": t, "targets": targets,
                            "view": view, "image_path": frame["image_path"]})
        outputs[(frames[0]["scene"], frames[0]["camera"])] = records
        # An id switch is a change of track id for the same ground-truth vehicle.
        for ids in history.values():
            good = [i for i in ids if i is not None]
            total += len(ids)
            tracked += len(good)
            switches += sum(a != b for a, b in zip(good, good[1:]))
    mae = lambda e: round(float(np.mean(e)), 2) if e else None
    row = {"source": source, "matcher": "ByteTrack" if byte else "BEV Hungarian", "gate_m": None if byte else gate,
           "noise": "constant %.2f" % fixed_sigma if fixed_sigma else "by range",
           "id_switches": switches, "tracked": tracked, "total": total,
           "speed_samples": len(err_raw), "speed_mae_raw": mae(err_raw),
           "speed_mae_kalman": mae(err_kalman)}
    return row, outputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True, help="the computer_vision folder")
    ap.add_argument("--raw", type=Path, required=True, help="extracted nuScenes folder")
    ap.add_argument("--weights", type=Path, required=True, help="fine-tuned detector weights")
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--gate", type=float, default=3.0, help="gate used for tracks.json (chosen on dev)")
    args = ap.parse_args()

    adapted = args.project / "data/adapted/nuscenes_mini"
    out_dir = args.project / "outputs"
    (out_dir / "ablations").mkdir(parents=True, exist_ok=True)
    # Fixed inputs: configuration, noise model, manifest and ego poses.
    cfg = load_config()
    max_r = cfg["ground_truth"]["tracking_max_range_m"]
    noise = MeasurementNoiseModel.load(adapted / "measurement_noise_model.json")
    manifest = json.loads((adapted / "manifest.json").read_text())
    origin = np.array(manifest["truck_origin_in_ego"][:2])
    poses = {p["timestamp"]: p for p in
             json.loads(next(args.raw.rglob("ego_pose.json")).read_text())}
    dt.load_model(args.weights)

    # Detect once per split, then reuse the measurements for every tracker setting.
    for split in args.splits:
        sequences = []
        for frames in load_sequences(adapted, split):
            print("detecting", frames[0]["scene"], frames[0]["camera"], flush=True)
            from ultralytics import YOLO
            byte_model = YOLO(str(args.weights))        # fresh tracker state for every sequence
            parts = [measure(f, args.raw, cfg, noise, max_r, out_dir / "masks", byte_model) for f in frames]
            sequences.append((frames, {"detector": [p[0] for p in parts], "gt": [p[1] for p in parts],
                                       "oracle": [p[2] for p in parts]}))
        sigmas = [m["sigma"] for _, d in sequences for items in d["detector"] for m in items]
        constant = float(np.median(sigmas)) if sigmas else 1.0
        rows = []
        for gate in (2.0, 3.0, 5.0):
            rows.append(run(sequences, "gt", poses, origin, gate, cfg)[0])
            rows.append(run(sequences, "detector", poses, origin, gate, cfg)[0])
            rows.append(run(sequences, "detector", poses, origin, gate, cfg, constant)[0])
        rows.append(run(sequences, "detector", poses, origin, args.gate, cfg, byte=True)[0])
        rows.append(run(sequences, "oracle", poses, origin, args.gate, cfg)[0])
        table = pd.DataFrame(rows)
        table.to_csv(out_dir / "ablations" / ("tracking_%s.csv" % split), index=False)
        print(table.to_string(index=False))

        # Save tracks and overlay images with the chosen gate.
        for source in ("detector", "oracle"):
            for (scene, cam), records in run(sequences, source, poses, origin, args.gate, cfg)[1].items():
                folder = (out_dir if source == "detector" else out_dir / "oracle") / scene / cam
                (folder / "overlay_frames").mkdir(parents=True, exist_ok=True)
                views = []
                for n, rec in enumerate(records):
                    view, image_path = rec.pop("view"), rec.pop("image_path")
                    if source == "detector":
                        save_overlay(args.raw / image_path, view, folder / "overlay_frames" / ("%03d.jpg" % n))
                    views.append({"time_s": rec["time_s"], "objects": view})
                (folder / "view.json").write_text(json.dumps(views))
                (folder / "tracks.json").write_text(json.dumps(records))


if __name__ == "__main__":
    main()
