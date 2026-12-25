"""Member 3: vehicle detection, Kalman filtering and tracking.

The detector is a YOLOv8n-seg model fine-tuned on the dev scenes only (src/detector_finetune.py).
The project policy forbids using a ready-made model without customisation.
"""
import hashlib
from pathlib import Path

import cv2
import numpy as np

from shapely.geometry import Polygon

from .schemas import Box3D, Detection, TrackedTarget
from .truck_frame import footprint_corners
from .zones import assess_zone_relation

# COCO class ids used by YOLOv8
CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
_model = None
_model_weights = None


def load_model(weights=None):
    """Load (once) the segmentation model. weights=None keeps the model that is already loaded.

    The fine-tuned weights must be given on the first call. There is no silent fallback to the
    untrained COCO weights, because that would break the model policy.
    """
    global _model, _model_weights
    if weights is not None and str(weights) != _model_weights:
        from ultralytics import YOLO
        _model, _model_weights = YOLO(str(weights)), str(weights)
    if _model is None:
        raise RuntimeError("No detector loaded. Call load_model(<fine-tuned weights>) first.")
    return _model


def detect(image_path, mask_dir="outputs/masks", conf=0.25, border=2):
    # Read the frame once; its size is needed for the truncation flag.
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    h, w = image.shape[:2]

    model = load_model()
    wanted = [i for i, n in model.names.items() if n in CLASSES.values()]
    result = model.predict(image, conf=conf, classes=wanted, retina_masks=True, verbose=False)[0]
    if result.masks is None:
        return []

    # A short hash of the path keeps mask file names unique across folders.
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

        # A box touching the image border is treated as a truncated vehicle.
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
        # Motion model: position += velocity * dt, with random acceleration as process noise.
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + G @ G.T * self.accel_std**2

    def update(self, x, y, sigma):
        # Standard Kalman correction; only the position is measured.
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

        # 1. Move every existing track to the current time.
        if self.last_t is not None:
            for tr in self.tracks:
                tr["kf"].predict(t - self.last_t)
        self.last_t = t

        # 2. Associate measurements with tracks.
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

        # 3. Drop tracks that were not seen for too long.
        seen = {id(tr) for tr in matched.values()}
        for tr in self.tracks:
            if id(tr) not in seen:
                tr["misses"] += 1
        self.tracks = [tr for tr in self.tracks if tr["misses"] <= self.max_misses]

        # 4. Update matched tracks, start new ones and give ids to confirmed tracks.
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


# Intersection over union of two boxes given as (x1, y1, x2, y2).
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


# ------------------------------------------------------------------ output for Member 4
# Chosen on the dev scenes only. Detector positions are noisy (about 1.3 m), so the speed must be
# measured over a time window and the threshold is far above the ground-truth value of 0.5 m/s.
MOTION_WINDOW_S = 1.5
MOTION_SPEED_MPS = 4.0


def motion_state(history, window_s=MOTION_WINDOW_S, speed_mps=MOTION_SPEED_MPS):
    """moving | stopped | unknown from the map positions of one track: [(time, (x, y)), ...].

    The speed is the slope of a straight line fitted to the positions of the last window_s seconds.
    A parked vehicle and a vehicle that stands in traffic look the same to the camera, so both are
    reported as stopped.
    """
    if len(history) < 2:
        return "unknown"
    now = history[-1][0]
    recent = [h for h in history if now - h[0] <= window_s + 1e-6]
    if len(recent) < 2:
        recent = history[-2:]
    t = np.array([h[0] for h in recent])
    xy = np.array([h[1] for h in recent], dtype=float)
    t = t - t.mean()
    slope = t @ (xy - xy.mean(axis=0)) / max(float(t @ t), 1e-9)
    return "moving" if float(np.linalg.norm(slope)) > speed_mps else "stopped"


def make_target(track_id, label, pos_xy, vel_xy, size_wlh, yaw, truncated, state, zones, body, gcfg):
    """TrackedTarget built from the SMOOTHED position, with zone, lateral gap and TTC filled in.

    Uses the same rules as the ground truth (zones.assess_zone_relation), so that both sides of the
    evaluation share one definition. vel_xy is None while the velocity is still unknown.
    """
    footprint = Polygon(footprint_corners(pos_xy, size_wlh, yaw))
    vel = None if vel_xy is None else np.asarray(vel_xy, dtype=float)
    rel = assess_zone_relation(footprint, vel, zones, body, state, gcfg)
    box = Box3D([float(pos_xy[0]), float(pos_xy[1]), size_wlh[2] / 2.0], list(size_wlh), float(yaw), label)
    return TrackedTarget(
        int(track_id), label, [float(pos_xy[0]), float(pos_xy[1])],
        [0.0, 0.0] if vel is None else [float(vel[0]), float(vel[1])], box, rel["zone"],
        rel["lateral_gap_m"], bool(truncated), rel["lateral_ttc_sec"], state,
        rel["lateral_ttc_sec"], rel["longitudinal_ttc_sec"], rel["risk_ttc_sec"])
