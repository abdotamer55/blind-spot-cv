"""Rigid transforms, camera projection and 3D box geometry.

Conventions
-----------
* Quaternions are stored as [w, x, y, z] (dataset convention).
* Camera frame: x right, y down, z forward (optical axis).
* Truck frame: x forward, y left, z up, origin on the road under the rear axle.
* A transform T_a_b is a 4x4 matrix that maps points expressed in frame b to frame a.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ------------------------------------------------------------------ rotations and poses
def quat_to_rot(q: Sequence[float]) -> np.ndarray:
    """Rotation matrix of a unit quaternion given as [w, x, y, z]."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_slerp(q0: Sequence[float], q1: Sequence[float], a: float) -> np.ndarray:
    """Spherical linear interpolation between two quaternions, a in [0, 1]."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0.0:
        q1 = -q1
        d = -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th0 = np.arccos(d)
        th = th0 * a
        q = (np.sin(th0 - th) / np.sin(th0)) * q0 + (np.sin(th) / np.sin(th0)) * q1
    return q / np.linalg.norm(q)


def make_T(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to an (N, 3) array of points."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    return pts @ T[:3, :3].T + T[:3, 3]


def yaw_from_rot(R: np.ndarray) -> float:
    """Heading of the local x axis in the xy plane, radians."""
    v = R @ np.array([1.0, 0.0, 0.0])
    return float(np.arctan2(v[1], v[0]))


# ------------------------------------------------------------------ camera projection
def project_to_image(K: np.ndarray, pts_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project camera-frame points. Returns (uv of shape (N, 2), depth of shape (N,)).

    uv is only meaningful for points with positive depth.
    """
    pts_cam = np.atleast_2d(np.asarray(pts_cam, dtype=float))
    depth = pts_cam[:, 2].copy()
    safe = np.where(np.abs(depth) < 1e-9, 1e-9, depth)
    uv = np.empty((pts_cam.shape[0], 2))
    uv[:, 0] = K[0, 0] * pts_cam[:, 0] / safe + K[0, 2]
    uv[:, 1] = K[1, 1] * pts_cam[:, 1] / safe + K[1, 2]
    return uv, depth


def pixel_to_ground(K: np.ndarray, T_truck_cam: np.ndarray, u: float, v: float,
                    ground_z: float = 0.0) -> Optional[np.ndarray]:
    """Intersect the viewing ray of pixel (u, v) with the plane z = ground_z in the truck frame.

    Returns the 3D point or None when the ray does not hit the plane in front of the camera.
    """
    ray_cam = np.linalg.solve(K, np.array([u, v, 1.0]))
    R = T_truck_cam[:3, :3]
    c = T_truck_cam[:3, 3]
    d = R @ ray_cam
    if abs(d[2]) < 1e-9:
        return None
    s = (ground_z - c[2]) / d[2]
    if s <= 0:
        return None
    return c + s * d


# ------------------------------------------------------------------ 3D boxes
# Corner order follows the nuScenes devkit: indices 0-3 are the front face (x > 0),
# 4-7 the rear face; indices 0, 1, 4, 5 are on top, 2, 3, 6, 7 on the bottom.
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]


def box_corners(center: Sequence[float], size_wlh: Sequence[float], R: np.ndarray) -> np.ndarray:
    """Eight corners of an oriented box, shape (8, 3). size is [width, length, height]."""
    w, l, h = size_wlh
    x = l / 2.0 * np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=float)
    y = w / 2.0 * np.array([1, -1, -1, 1, 1, -1, -1, 1], dtype=float)
    z = h / 2.0 * np.array([1, 1, -1, -1, 1, 1, -1, -1], dtype=float)
    corners = R @ np.vstack((x, y, z))
    return corners.T + np.asarray(center, dtype=float)


def footprint_corners(center_xy: Sequence[float], size_wlh: Sequence[float], yaw: float) -> np.ndarray:
    """Four ground corners (4, 2) of a box with heading yaw."""
    w, l, _ = size_wlh
    local = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]])
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return local @ rot.T + np.asarray(center_xy, dtype=float)


def clip_segment_to_near(p0: np.ndarray, p1: np.ndarray, near: float
                         ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Clip a camera-frame segment to the half space z >= near."""
    z0, z1 = p0[2], p1[2]
    if z0 < near and z1 < near:
        return None
    if z0 >= near and z1 >= near:
        return p0, p1
    t = (near - z0) / (z1 - z0)
    p_new = p0 + t * (p1 - p0)
    return (p_new, p1) if z0 < near else (p0, p_new)


def project_box(K: np.ndarray, T_cam_truck: np.ndarray, corners_truck: np.ndarray,
                image_size: Sequence[int], near: float = 0.1) -> Dict[str, object]:
    """Project a 3D box into an image.

    Edges are clipped against the camera near plane so that boxes partly behind the
    camera are handled. Returns the unclipped 2D box, the box clipped to the image,
    the truncation ratio and the projected edge segments.
    """
    W, H = image_size
    corners_cam = transform_points(T_cam_truck, corners_truck)
    segments = []
    pts = []
    for i, j in BOX_EDGES:
        clipped = clip_segment_to_near(corners_cam[i], corners_cam[j], near)
        if clipped is None:
            continue
        uv, _ = project_to_image(K, np.vstack(clipped))
        segments.append(uv)
        pts.append(uv)
    if not pts:
        return {"in_front": False, "bbox_full": None, "bbox_clipped": None,
                "truncation": 1.0, "segments": [], "min_depth": float(corners_cam[:, 2].min())}
    pts = np.vstack(pts)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    full_area = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
    cx1, cy1 = max(x1, 0.0), max(y1, 0.0)
    cx2, cy2 = min(x2, float(W)), min(y2, float(H))
    clipped_area = max(cx2 - cx1, 0.0) * max(cy2 - cy1, 0.0)
    truncation = 1.0 - clipped_area / full_area if full_area > 1e-9 else 1.0
    bbox_clipped = [float(cx1), float(cy1), float(cx2), float(cy2)] if clipped_area > 0 else None
    return {"in_front": True, "bbox_full": [float(x1), float(y1), float(x2), float(y2)],
            "bbox_clipped": bbox_clipped, "clipped_area": float(clipped_area),
            "truncation": float(truncation), "segments": segments,
            "min_depth": float(corners_cam[:, 2].min())}


def project_polyline_ground(K: np.ndarray, T_cam_truck: np.ndarray, vertices_xy: np.ndarray,
                            z: float = 0.0, near: float = 0.1) -> List[np.ndarray]:
    """Project a closed polygon lying at height z into the image as a list of segments (2, 2)."""
    n = len(vertices_xy)
    pts3 = np.column_stack([np.asarray(vertices_xy, dtype=float), np.full(n, z)])
    cam = transform_points(T_cam_truck, pts3)
    out = []
    for i in range(n):
        clipped = clip_segment_to_near(cam[i], cam[(i + 1) % n], near)
        if clipped is None:
            continue
        uv, _ = project_to_image(K, np.vstack(clipped))
        out.append(uv)
    return out
