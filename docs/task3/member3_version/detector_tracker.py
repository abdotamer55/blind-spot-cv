"""Member 3: detection, tracking, Kalman filtering and the per-target outputs."""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from shapely.geometry import Polygon

from src.adapt_dataset import derive_motion_state
from src.schemas import Box3D, Detection, TrackedTarget
from src.truck_frame import footprint_corners
from src.zones import assess_zone_relation

VEHICLES = ("car", "truck", "bus", "motorcycle")
# fine-tuned on the dev scenes by scripts/train_detector.py
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "yolov8n_seg_dev.pt"
_model = None


def load_model(weights=None):
    """The first call chooses the weights; later calls without weights reuse that model."""
    global _model
    if weights is not None or _model is None:
        path = str(weights or DEFAULT_WEIGHTS)
        if path != "yolov8n-seg.pt" and not Path(path).exists():
            raise FileNotFoundError(f"No weights at {path}. Run scripts/train_detector.py first.")
        from ultralytics import YOLO
        _model = YOLO(path)
    return _model


def detect(image_path, mask_dir="outputs/masks", conf=0.25, border=2):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = image.shape[:2]

    model = load_model()
    wanted = [i for i, name in model.names.items() if name in VEHICLES]
    result = model.predict(
        image, conf=conf, classes=wanted,
        retina_masks=True, verbose=False)[0]
    if result.masks is None:
        return []

    mask_dir = Path(mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5(str(image_path).encode()).hexdigest()[:8]

    detections = []
    for i, (box, m) in enumerate(zip(result.boxes, result.masks.data)):
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        mask = (m.cpu().numpy() > 0.5).astype(np.uint8) * 255

        mask_path = mask_dir / f"{Path(image_path).stem}_{key}_{i}.png"
        if not cv2.imwrite(str(mask_path), mask):
            raise IOError(f"Cannot save mask: {mask_path}")

        truncated = (x1 <= border or y1 <= border
                     or x2 >= w - border or y2 >= h - border)
        detections.append(Detection(
            label=model.names[int(box.cls[0])],
            score=float(box.conf[0]),
            bbox_xyxy=(x1, y1, x2, y2),
            mask_path=str(mask_path),
            truncated=truncated,
            gt_track_id=None))
    return detections


# ------------------------------------------------------------------ Kalman filter
class KalmanFilter2D:
    """Constant-velocity filter. State: [x, y, vx, vy] in the truck frame."""

    def __init__(self, x, y, sigma=1.0, accel_std=1.0):
        self.s = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([sigma**2, sigma**2, 100.0, 100.0])  # velocity unknown at start
        self.accel_std = accel_std
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def predict(self, dt):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + G @ G.T * self.accel_std**2

    def update(self, x, y, sigma):
        R = np.eye(2) * sigma**2
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.s = self.s + K @ (np.array([x, y]) - self.H @ self.s)
        self.P = (np.eye(4) - K @ self.H) @ self.P


def make_tracker_fn(noise_model=None, camera=None, default_sigma=1.0, accel_std=1.0):
    """tracker_fn([(t, x, y), ...]) -> [(x, y), ...], the shape run_full_oracle expects."""

    def sigma_for(x, y):
        if noise_model is None:
            return default_sigma
        return max(noise_model.sigma_xy(camera, float(np.hypot(x, y))), 0.1)

    def tracker_fn(items):
        kf, last_t, out = None, None, []
        for t, x, y in items:
            seen = bool(np.isfinite(x) and np.isfinite(y))
            if kf is None:
                if seen:
                    kf, last_t = KalmanFilter2D(x, y, sigma_for(x, y), accel_std), t
                out.append((x, y))
                continue
            kf.predict(t - last_t)
            last_t = t
            if seen:
                kf.update(x, y, sigma_for(x, y))
            out.append((float(kf.s[0]), float(kf.s[1])))
        return out

    return tracker_fn


# ------------------------------------------------------------------ tracking
class BEVTracker:
    """Hungarian matching on the ground plane, one Kalman filter per vehicle.

    Use one tracker per (scene, camera), with frames in time order.
    """

    def __init__(self, gate_m=3.0, min_hits=2, max_misses=3, accel_std=1.0, gate_new=6.0):
        self.gate_m, self.min_hits = gate_m, min_hits
        self.gate_new = gate_new
        self.max_misses, self.accel_std = max_misses, accel_std
        self.tracks, self.next_id, self.last_t = [], 1, None

    def step(self, t, measurements, ego_speed=0.0):
        """measurements: [(x, y, sigma), ...]. Returns one (id, state) or None per measurement.

        None means the track is new and not confirmed yet. state is [x, y, vx, vy].
        """
        from scipy.optimize import linear_sum_assignment

        if self.last_t is not None:
            for tr in self.tracks:
                tr["kf"].predict(t - self.last_t)
        self.last_t = t

        matched = {}  # measurement index -> track
        # tracks with 2+ hits first, then new tracks (velocity unknown, wider gate)
        for is_new, gate in ((False, self.gate_m), (True, self.gate_new or self.gate_m)):
            group = [tr for tr in self.tracks if (tr["hits"] == 1) == is_new]
            free = [i for i in range(len(measurements)) if i not in matched]
            if not group or not free:
                continue
            cost = np.array([[np.hypot(tr["kf"].s[0] - measurements[i][0],
                                       tr["kf"].s[1] - measurements[i][1]) for i in free]
                             for tr in group])
            rows, cols = linear_sum_assignment(np.minimum(cost, gate))
            for r, c in zip(rows, cols):
                if cost[r, c] <= gate:
                    matched[free[c]] = group[r]

        seen = {id(tr) for tr in matched.values()}
        for tr in self.tracks:
            if id(tr) not in seen:
                tr["misses"] += 1
        self.tracks = [tr for tr in self.tracks if tr["misses"] <= self.max_misses]

        results = []
        for i, (x, y, sigma) in enumerate(measurements):
            tr = matched.get(i)
            if tr is None:
                tr = {"kf": KalmanFilter2D(x, y, sigma, self.accel_std),
                      "id": None, "hits": 1, "misses": 0}
                tr["kf"].s[2] = -ego_speed  # assume parked until a second hit
                self.tracks.append(tr)
            else:
                tr["kf"].update(x, y, sigma)
                tr["hits"] += 1
                tr["misses"] = 0
            if tr["id"] is None and tr["hits"] >= self.min_hits:
                tr["id"], self.next_id = self.next_id, self.next_id + 1
            results.append(None if tr["id"] is None else (tr["id"], tr["kf"].s.copy()))
        return results


def box_iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


# ------------------------------------------------------------------ fixed map (ego pose)
# Tracking in map coordinates removes the truck's own motion and turning.
# pose: one record of nuScenes ego_pose.json. origin: truck_origin_in_ego (x, y).
def _rotation(pose):
    w, x, y, z = pose["rotation"]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])


def to_world(pose, origin, xy):
    return np.asarray(pose["translation"][:2]) + _rotation(pose) @ (np.asarray(xy) + origin)


def to_truck(pose, origin, xy_world):
    return _rotation(pose).T @ (np.asarray(xy_world) - pose["translation"][:2]) - origin


def relative_velocity(pose, v_world, ego_speed, omega, r_ego):
    """Map velocity -> velocity relative to the truck, in truck axes."""
    turn = omega * np.array([r_ego[1], -r_ego[0]])  # same rule as adapt_dataset.py
    return _rotation(pose).T @ np.asarray(v_world) - np.array([ego_speed, 0.0]) + turn


# ------------------------------------------------------------------ outputs for Member 4
def make_target(track_id, label, state, pose, origin, ego_speed, omega, box, truncated,
                cfg, zones, body):
    """TrackedTarget computed from the Kalman state with the same rules as the ground truth.

    state: [x, y, vx, vy] in map coordinates. motion_state is moving or stopped (from the
    speed); parked cannot be told apart from stopped without dataset attributes.
    ego_speed None means the relative velocity is unknown, so no TTC is given.
    """
    pos = to_truck(pose, origin, state[:2])
    gcfg = cfg["ground_truth"]
    rel = None
    if ego_speed is not None:
        rel = relative_velocity(pose, state[2:], ego_speed, omega, pos + origin)
    motion, _ = derive_motion_state([], float(np.hypot(*state[2:])),
                                    gcfg["moving_speed_threshold_mps"])
    yaw = box.yaw
    if motion == "moving":
        heading = _rotation(pose).T @ state[2:]
        yaw = float(np.arctan2(heading[1], heading[0]))
    center = [float(pos[0]), float(pos[1]), float(box.center_xyz[2])]
    footprint = Polygon(footprint_corners(center[:2], box.size_wlh, yaw))
    zone = assess_zone_relation(footprint, rel, zones, body, motion, gcfg)
    velocity = [float("nan")] * 2 if rel is None else [float(v) for v in rel]
    return TrackedTarget(
        track_id=track_id, label=label, pos_xy=center[:2], vel_xy=velocity,
        box_3d=Box3D(center, box.size_wlh, yaw, label), zone=zone["zone"],
        lateral_gap_m=zone["lateral_gap_m"], truncated=bool(truncated),
        ttc_sec=zone["lateral_ttc_sec"], motion_state=motion,
        lateral_ttc_sec=zone["lateral_ttc_sec"],
        longitudinal_ttc_sec=zone["longitudinal_ttc_sec"], risk_ttc_sec=zone["risk_ttc_sec"])
