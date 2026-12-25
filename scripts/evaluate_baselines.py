"""Member 3 ablations: tracking gate, measurement noise, raw vs Kalman speed.

python scripts/evaluate_baselines.py --shared <CV2_Project> --raw <nuScenes folder>
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import detector_tracker as dt
from src.morphology_geometry import process_frame_with_meta
from src.oracle import MeasurementNoiseModel
from src.zones import build_zones, truck_body_polygon

CAMERAS = ("CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def load_sequences(adapted, split):
    for f in sorted(adapted.rglob("CAM_*.jsonl")):
        if "flip" in str(f).lower() or f.stem not in CAMERAS:
            continue
        frames = [json.loads(line) for line in f.open()]
        frames = [r for r in frames if r["is_keyframe"] and r["split"] == split]
        if frames:
            yield sorted(frames, key=lambda r: r["time_s"])


def add_recall(rows, dets, frame, condition):
    """One row per visible ground-truth vehicle: did a detection overlap it (IoU >= 0.5)?"""
    used = set()
    for g in frame["gt_objects"]:
        if not (g["visible_in_camera"] and g["bbox_2d"]):
            continue
        ious = [0 if i in used else dt.box_iou(d.bbox_xyxy, g["bbox_2d"])
                for i, d in enumerate(dets)]
        found = bool(ious) and max(ious) >= 0.5
        if found:
            used.add(int(np.argmax(ious)))
        r = g["range_m"]
        rows.append({"scene": frame["scene"], "condition": condition, "truncated": g["truncated"], "found": found,
                     "range": "0-10" if r < 10 else "10-20" if r < 20
                     else "20-30" if r < 30 else "30+"})


def measure(frame, raw, cfg, noise, max_r, recall_rows, condition):
    """Detector measurements and ground-truth measurements of one frame."""
    dets = dt.detect(raw / frame["image_path"])
    out, kept, _ = process_frame_with_meta(frame, dets, cfg)
    gts = [g for g in frame["gt_objects"] if g["bbox_2d"]]
    add_recall(recall_rows, dets, frame, condition)
    found = []
    for k, i in enumerate(kept):
        box = out.vehicle_3d_boxes[k]
        xy = box.center_xyz[:2]
        r = float(np.hypot(*xy))
        if r > max_r:
            continue
        iou = [dt.box_iou(dets[i].bbox_xyxy, g["bbox_2d"]) for g in gts]
        g = gts[int(np.argmax(iou))] if iou and max(iou) >= 0.5 else None
        sigma = noise.sigma_xy(frame["camera"], r, out.truncated_flags[k])
        found.append({"xy": xy, "sigma": max(sigma, 0.1), "gt": g, "label": dets[i].label,
                      "box": box, "bbox": dets[i].bbox_xyxy, "mask_path": dets[i].mask_path, "zone": out.zone_hits[k], "truncated": out.truncated_flags[k]})
    truth = [{"xy": g["pos_xy"], "sigma": 0.5, "gt": g} for g in gts
             if g["visible_in_camera"] and g["range_m"] <= max_r]
    return found, truth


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


def run(sequences, source, poses, origin, gate, fixed_sigma=None, gate_new=6.0, world_rules=None):
    """Track every sequence. Returns (table row, tracks per sequence)."""
    switches = tracked = total = 0
    zone_ok, gap_error = [], []
    err_kalman, err_raw, outputs = [], [], {}
    for frames, data in sequences:
        tracker, history, previous, records = dt.BEVTracker(gate_m=gate, gate_new=gate_new), {}, {}, []
        for frame, items in zip(frames, data[source]):
            pose, t = poses[frame["timestamp_us"]], frame["time_s"]
            speed = frame["ego_speed_mps"]
            omega = yaw_rate(frames, poses, len(records))
            world = [dt.to_world(pose, origin, m["xy"]) for m in items]
            results = tracker.step(t, [(x, y, fixed_sigma or m["sigma"])
                                       for (x, y), m in zip(world, items)])
            targets, view = [], []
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
                if tid in previous and speed is not None:
                    last_t, last_z = previous[tid]
                    raw_vel = dt.relative_velocity(pose, (z - last_z) / (t - last_t), speed, omega,
                                                   dt.to_truck(pose, origin, z) + origin)
                    entry["raw_vel"] = raw_vel.tolist()
                    if g and g["rel_vel_xy"] is not None:
                        err_kalman.append(np.linalg.norm(vel - g["rel_vel_xy"]))
                        err_raw.append(np.linalg.norm(raw_vel - g["rel_vel_xy"]))
                previous[tid] = (t, z)
                if source == "detector" and world_rules:
                    target = dt.make_target(tid, m["label"], state, pose, origin, speed, omega,
                                            m["box"], m["truncated"], *world_rules)
                    targets.append(target.to_dict())
                    if g:
                        zone_ok.append(target.zone == g["zone"])
                        if target.lateral_gap_m is not None and g["lateral_gap_m"] is not None:
                            gap_error.append(abs(target.lateral_gap_m - g["lateral_gap_m"]))
            records.append({"frame_id": frame["frame_id"], "time_s": t, "targets": targets,
                            "view": view, "image_path": frame["image_path"]})
        outputs[(frames[0]["scene"], frames[0]["camera"])] = records
        for ids in history.values():
            good = [i for i in ids if i is not None]
            total += len(ids)
            tracked += len(good)
            switches += sum(a != b for a, b in zip(good, good[1:]))
    mae = lambda e: round(float(np.mean(e)), 2) if e else None
    row = {"source": source, "gate_m": gate,
           "noise": "constant %.2f" % fixed_sigma if fixed_sigma else "by range",
           "id_switches": switches, "tracked": tracked, "total": total,
           "speed_samples": len(err_raw), "speed_mae_raw": mae(err_raw),
           "speed_mae_kalman": mae(err_kalman),
           "zone_accuracy": mae(zone_ok), "lateral_gap_mae_m": mae(gap_error)}
    return row, outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--weights", default=None, help="default: the fine-tuned weights")
    ap.add_argument("--out", default="outputs", help="folder under member3_detection_tracking")
    ap.add_argument("--gate", type=float, default=3.0, help="gate used for tracks.json")
    args = ap.parse_args()

    dt.load_model(args.weights)
    adapted = args.shared / "data/adapted/nuscenes_mini"
    cfg = yaml.safe_load(open("configs/system_config.yaml", encoding="utf-8"))
    max_r = cfg["ground_truth"]["tracking_max_range_m"]
    noise = MeasurementNoiseModel.load(next(adapted.rglob("measurement_noise_model.json")))
    manifest = json.loads(next(adapted.rglob("manifest.json")).read_text())
    origin = np.array(manifest["truck_origin_in_ego"][:2])
    # same zones and thresholds as the ground truth
    rules = manifest["config"]
    world_rules = (rules, build_zones(rules), truck_body_polygon(rules))
    poses = {p["timestamp"]: p for p in
             json.loads(next(args.raw.rglob("ego_pose.json")).read_text())}

    descriptions = {s["name"]: s["description"].lower() for s in
                    json.loads(next(args.raw.rglob("scene.json")).read_text())}

    sequences, recall_rows = [], []
    for frames in load_sequences(adapted, args.split):
        print("detecting", frames[0]["scene"], frames[0]["camera"], flush=True)
        text = descriptions[frames[0]["scene"]]
        condition = "night" if "night" in text else "rain" if "rain" in text else "day"
        pairs = [measure(f, args.raw, cfg, noise, max_r, recall_rows, condition)
                 for f in frames]
        sequences.append((frames, {"detector": [p[0] for p in pairs], "gt": [p[1] for p in pairs]}))

    sigmas = [m["sigma"] for _, d in sequences for items in d["detector"] for m in items]
    constant = float(np.median(sigmas))
    rows = []
    # settings are compared on dev only; other splits run the frozen gate
    for gate in ((2.0, 3.0, 5.0) if args.split == "dev" else (args.gate,)):
        rows.append(run(sequences, "gt", poses, origin, gate)[0])
        rows.append(run(sequences, "detector", poses, origin, gate, world_rules=world_rules)[0])
        rows.append(run(sequences, "detector", poses, origin, gate, constant)[0])

    out_dir = args.shared / "member3_detection_tracking" / args.out
    (out_dir / "ablations").mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "ablations" / ("tracking_%s.csv" % args.split), index=False)
    if args.split == "dev":
        sweep = [dict(gate_new=g, **run(sequences, src, poses, origin, args.gate, gate_new=g)[0])
                 for g in (args.gate, 6.0, 10.0) for src in ("gt", "detector")]
        pd.DataFrame(sweep).to_csv(out_dir / "ablations/tracking_gate_new_dev.csv", index=False)
    recall = pd.DataFrame(recall_rows)
    for column in ("scene", "condition", "range", "truncated"):
        part = recall.groupby(column)["found"].agg(recall="mean", objects="size").round(3)
        part.to_csv(out_dir / "ablations" / ("recall_by_%s_%s.csv" % (column, args.split)))
        print(part, "\n")
    for (scene, cam), records in run(sequences, "detector", poses, origin, args.gate,
                                  world_rules=world_rules)[1].items():
        folder = out_dir / scene / cam
        (folder / "overlay_frames").mkdir(parents=True, exist_ok=True)
        views = []
        for n, rec in enumerate(records):
            view, image_path = rec.pop("view"), rec.pop("image_path")
            save_overlay(args.raw / image_path, view, folder / "overlay_frames" / ("%03d.jpg" % n))
            views.append({"time_s": rec["time_s"], "objects": view})
        (folder / "view.json").write_text(json.dumps(views))
        (folder / "tracks.json").write_text(json.dumps(records))
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
