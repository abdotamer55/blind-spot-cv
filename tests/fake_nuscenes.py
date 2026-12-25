"""Builds a small synthetic dataset with the exact nuScenes table layout.

It is used only by the automated tests. The world is simple and analytic so that the
expected ground truth is known in closed form:

* the ego vehicle drives straight at a constant speed with a non-zero heading,
* the ego origin is 0.1 m above the road, so the estimated road height must be -0.1 m,
* a few vehicles move at constant velocity relative to the ego vehicle.
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from pyquaternion import Quaternion

W, H = 1600, 900
FX = 1260.0
T0 = 1_500_000_000_000_000          # microseconds
SAMPLE_DT_US = 500_000
SWEEP_DT_US = 83_333
CAM_KEY_OFFSET_US = 12_000
N_SAMPLES = 5

CAMERAS = {  # translation in ego, yaw of the optical axis in degrees
    "CAM_FRONT": ([1.72, 0.0, 1.54], 0.0),
    "CAM_FRONT_LEFT": ([1.58, 0.50, 1.51], 55.0),
    "CAM_FRONT_RIGHT": ([1.58, -0.50, 1.51], -55.0),
    "CAM_BACK_LEFT": ([1.04, 0.48, 1.59], 110.0),
    "CAM_BACK_RIGHT": ([1.05, -0.48, 1.59], -110.0),
    "CAM_BACK": ([0.05, 0.0, 1.56], 180.0),
}
R_FORWARD = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)  # camera axes in ego frame


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# relative motion in the ego frame: x0, y0 (at t=0), vx, vy, class, size wlh, attribute
OBJECTS_DAY = {
    "A_left_overtaking": (-8.0, 3.5, 2.0, 0.0, "vehicle.car", [1.9, 4.5, 1.5], "vehicle.moving"),
    "B_right_drifting": (-2.0, -3.5, -1.0, 0.3, "vehicle.car", [1.9, 4.5, 1.5], "vehicle.moving"),
    "C_parked_left": (30.0, 5.9, -10.0, 0.0, "vehicle.car", [1.9, 4.5, 1.5], "vehicle.parked"),
    "D_far": (80.0, 3.5, 0.0, 0.0, "vehicle.car", [1.9, 4.5, 1.5], "vehicle.moving"),
    "F_same_lane_truck": (-12.0, 0.0, 0.0, 0.0, "vehicle.truck", [2.5, 8.0, 3.2], "vehicle.moving"),
    "E_pedestrian": (3.0, 2.0, 0.0, 0.0, "human.pedestrian.adult", [0.6, 0.6, 1.7], "pedestrian.moving"),
}
OBJECTS_NIGHT = {
    "A_left_overtaking": (-6.0, 3.5, 3.0, 0.0, "vehicle.car", [1.9, 4.5, 1.5], "vehicle.moving"),
}


def _tok(prefix, *idx):
    return "%s_%s" % (prefix, "_".join(str(i) for i in idx))


def build(root: Path, ego_speed=10.0, ego_yaw=0.3, ego_origin_above_road=0.1,
          cam_offsets_us=None, ego_yaw_rate=0.0):
    """Build the fake dataset. cam_offsets_us gives each camera its own keyframe timestamp offset (real
    cameras are not triggered at the same instant); ego_yaw_rate (rad/s) makes the first scene drive a curve."""
    root = Path(root)
    if root.exists():
        shutil.rmtree(root)
    ver = root / "v1.0-mini"
    ver.mkdir(parents=True)
    (root / "maps").mkdir()
    cv2.imwrite(str(root / "maps" / "fake_map.png"), np.zeros((10, 10), np.uint8))
    with open(root / "SYNTHETIC_FIXTURE.json", "w") as f:
        json.dump({"provenance": "synthetic", "generator": "tests/fake_nuscenes.py"}, f)
    black = root / "_black.jpg"
    cv2.imwrite(str(black), np.zeros((H, W, 3), np.uint8))

    tables = {k: [] for k in ["category", "attribute", "visibility", "instance", "sensor",
                              "calibrated_sensor", "ego_pose", "log", "scene", "sample",
                              "sample_data", "sample_annotation", "map"]}
    cats = {"vehicle.car": "cat_car", "vehicle.truck": "cat_truck", "human.pedestrian.adult": "cat_ped"}
    for name, tok in cats.items():
        tables["category"].append({"token": tok, "name": name, "description": ""})
    for name in ["vehicle.moving", "vehicle.parked", "vehicle.stopped", "pedestrian.moving"]:
        tables["attribute"].append({"token": "attr_" + name, "name": name, "description": ""})
    for i, lvl in enumerate(["v0-40", "v40-60", "v60-80", "v80-100"], start=1):
        tables["visibility"].append({"token": str(i), "level": lvl, "description": ""})

    cs_tok = {}
    for ch, (trans, yaw_deg) in CAMERAS.items():
        tables["sensor"].append({"token": "sensor_" + ch, "channel": ch, "modality": "camera"})
        R = rz(np.deg2rad(yaw_deg)) @ R_FORWARD
        K = [[FX, 0, W / 2], [0, FX, H / 2], [0, 0, 1]]
        cs_tok[ch] = "cs_" + ch
        tables["calibrated_sensor"].append({
            "token": cs_tok[ch], "sensor_token": "sensor_" + ch, "translation": trans,
            "rotation": Quaternion(matrix=R).elements.tolist(), "camera_intrinsic": K})

    scenes = [("scene-0001", "day driving, parked cars, overtaking", OBJECTS_DAY),
              ("scene-0002", "night, wet road", OBJECTS_NIGHT)]
    tables["map"].append({"token": "map_0", "log_tokens": ["log_0", "log_1"], "category": "semantic_prior",
                          "filename": "maps/fake_map.png"})
    ann_count = 0
    for si, (sname, desc, objs) in enumerate(scenes):
        log_tok = "log_%d" % si
        tables["log"].append({"token": log_tok, "logfile": "fake", "vehicle": "fake",
                              "date_captured": "2026-01-01", "location": "fake"})
        scene_tok = "scene_%d" % si
        sample_toks = [_tok("sample", si, k) for k in range(N_SAMPLES)]
        tables["scene"].append({"token": scene_tok, "log_token": log_tok, "nbr_samples": N_SAMPLES,
                                "first_sample_token": sample_toks[0], "last_sample_token": sample_toks[-1],
                                "name": sname, "description": desc})
        speed = ego_speed if si == 0 else 8.0
        yaw = ego_yaw if si == 0 else 1.0
        R_ego = rz(yaw)
        q_ego = Quaternion(matrix=R_ego).elements.tolist()
        p0 = np.array([100.0 + 50 * si, 200.0, ego_origin_above_road])
        fwd = R_ego @ np.array([1.0, 0, 0])

        w_rate = ego_yaw_rate if si == 0 else 0.0

        def psi_at(t_us):
            return yaw + w_rate * (t_us - T0) * 1e-6

        def q_at(t_us):
            return q_ego if w_rate == 0.0 else Quaternion(matrix=rz(psi_at(t_us))).elements.tolist()

        def ego_pos(t_us):
            dt_s = (t_us - T0) * 1e-6
            if w_rate == 0.0:
                return p0 + speed * dt_s * fwd
            ps = psi_at(t_us)
            return p0 + (speed / w_rate) * np.array([np.sin(ps) - np.sin(yaw), -(np.cos(ps) - np.cos(yaw)), 0.0])

        for k in range(N_SAMPLES):
            tables["sample"].append({
                "token": sample_toks[k], "timestamp": T0 + k * SAMPLE_DT_US,
                "prev": sample_toks[k - 1] if k > 0 else "",
                "next": sample_toks[k + 1] if k < N_SAMPLES - 1 else "", "scene_token": scene_tok})

        # annotations
        inst_anns = {}
        for oname, (x0, y0, vx, vy, cat, size, attr) in objs.items():
            itok = "inst_%d_%s" % (si, oname)
            toks = []
            for k in range(N_SAMPLES):
                t_us = T0 + k * SAMPLE_DT_US
                dt = (t_us - T0) * 1e-6
                rel = np.array([x0 + vx * dt, y0 + vy * dt, 0.0])
                center_g = ego_pos(t_us) + rz(psi_at(t_us)) @ rel
                center_g[2] = size[2] / 2.0      # bottom of the box sits on the road (global z = 0)
                toks.append(_tok("ann", si, oname, k))
                tables["sample_annotation"].append({
                    "token": toks[-1], "sample_token": sample_toks[k], "instance_token": itok,
                    "visibility_token": "4", "attribute_tokens": ["attr_" + attr],
                    "translation": center_g.tolist(), "size": size, "rotation": q_ego,
                    "prev": "", "next": "", "num_lidar_pts": 50, "num_radar_pts": 0})
                ann_count += 1
            for k in range(N_SAMPLES):
                rec = next(r for r in tables["sample_annotation"] if r["token"] == toks[k])
                rec["prev"] = toks[k - 1] if k > 0 else ""
                rec["next"] = toks[k + 1] if k < N_SAMPLES - 1 else ""
            tables["instance"].append({"token": itok, "category_token": cats[cat],
                                       "nbr_annotations": N_SAMPLES, "first_annotation_token": toks[0],
                                       "last_annotation_token": toks[-1]})

        # camera frames
        for ch in CAMERAS:
            seq = []
            for k in range(N_SAMPLES):
                key_ts = T0 + k * SAMPLE_DT_US + (CAM_KEY_OFFSET_US if cam_offsets_us is None else cam_offsets_us[ch])
                seq.append((key_ts, True, k))
                if k < N_SAMPLES - 1:
                    for j in range(1, 6):
                        seq.append((key_ts + j * SWEEP_DT_US, False, k))
            (root / "samples" / ch).mkdir(parents=True, exist_ok=True)
            (root / "sweeps" / ch).mkdir(parents=True, exist_ok=True)
            for n, (ts, is_key, k) in enumerate(seq):
                sd_tok = _tok("sd", si, ch, n)
                ep_tok = _tok("ego", si, ch, n)
                tables["ego_pose"].append({"token": ep_tok, "timestamp": ts, "rotation": q_at(ts),
                                           "translation": ego_pos(ts).tolist()})
                folder = "samples" if is_key else "sweeps"
                fname = "%s/%s/%s__%d.jpg" % (folder, ch, sname, ts)
                shutil.copy(black, root / fname)
                tables["sample_data"].append({
                    "token": sd_tok, "sample_token": sample_toks[k], "ego_pose_token": ep_tok,
                    "calibrated_sensor_token": cs_tok[ch], "timestamp": ts, "fileformat": "jpg",
                    "is_key_frame": is_key, "height": H, "width": W, "filename": fname,
                    "prev": _tok("sd", si, ch, n - 1) if n > 0 else "",
                    "next": _tok("sd", si, ch, n + 1) if n < len(seq) - 1 else ""})
    black.unlink()
    for name, recs in tables.items():
        with open(ver / ("%s.json" % name), "w") as f:
            json.dump(recs, f)
    return {"root": root, "version": "v1.0-mini", "ego_origin_above_road": ego_origin_above_road,
            "scenes": [s[0] for s in scenes], "objects_day": OBJECTS_DAY}


if __name__ == "__main__":
    import sys
    build(Path(sys.argv[1]))
