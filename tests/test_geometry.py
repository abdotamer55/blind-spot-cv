import numpy as np
from pyquaternion import Quaternion

from src.truck_frame import (box_corners, clip_segment_to_near, footprint_corners, invert_T, make_T,
                             pixel_to_ground, project_box, project_to_image, quat_slerp, quat_to_rot,
                             transform_points, yaw_from_rot)


def test_quaternion_matches_pyquaternion():
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        assert np.allclose(quat_to_rot(q), Quaternion(q).rotation_matrix, atol=1e-12)


def test_slerp_matches_pyquaternion():
    rng = np.random.default_rng(2)
    for _ in range(100):
        a, b = rng.normal(size=4), rng.normal(size=4)
        a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
        t = rng.uniform()
        ref = Quaternion.slerp(Quaternion(a), Quaternion(b), amount=t).elements
        ours = quat_slerp(a, b, t)
        assert np.allclose(ours, ref, atol=1e-9) or np.allclose(ours, -ref, atol=1e-9)


def test_transform_inverse_roundtrip():
    rng = np.random.default_rng(3)
    q = rng.normal(size=4)
    T = make_T(quat_to_rot(q), rng.normal(size=3))
    pts = rng.normal(size=(10, 3))
    assert np.allclose(transform_points(invert_T(T), transform_points(T, pts)), pts)


def _camera():
    K = np.array([[1260.0, 0, 800], [0, 1260.0, 450], [0, 0, 1]])
    # camera 1.5 m above the road looking along +x, tilted slightly downward
    R_fwd = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    pitch = np.deg2rad(5)
    Rp = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    return K, make_T(Rp @ R_fwd, [1.0, 0.2, 1.5])


def test_ground_projection_roundtrip():
    K, T = _camera()
    for x, y in [(8.0, 0.0), (15.0, -3.0), (12.0, 4.0)]:
        cam = transform_points(invert_T(T), np.array([[x, y, 0.0]]))
        uv, depth = project_to_image(K, cam)
        assert depth[0] > 0
        g = pixel_to_ground(K, T, uv[0, 0], uv[0, 1], 0.0)
        assert np.allclose(g, [x, y, 0.0], atol=1e-6)


def test_ground_projection_rejects_sky_pixels():
    K, T = _camera()
    assert pixel_to_ground(K, T, 800, 10, 0.0) is None


def test_box_corner_order_and_footprint():
    R = np.eye(3)
    c = box_corners([0, 0, 0.75], [2.0, 4.0, 1.5], R)
    assert c.shape == (8, 3)
    assert np.allclose(c[[2, 3, 6, 7], 2], 0.0)       # bottom corners
    assert np.allclose(c[[0, 1, 4, 5], 2], 1.5)       # top corners
    fp = footprint_corners([0, 0], [2.0, 4.0, 1.5], 0.0)
    assert np.allclose(sorted(map(tuple, fp)), sorted(map(tuple, c[[2, 3, 6, 7], :2])))
    assert abs(yaw_from_rot(np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])) - np.pi / 2) < 1e-12


def test_near_plane_clipping():
    a, b = np.array([0, 0, -1.0]), np.array([0, 0, 3.0])
    seg = clip_segment_to_near(a, b, 0.1)
    assert abs(seg[0][2] - 0.1) < 1e-12 and abs(seg[1][2] - 3.0) < 1e-12
    assert clip_segment_to_near(np.array([0, 0, -2.0]), np.array([0, 0, -1.0]), 0.1) is None


def test_project_box_truncation():
    K, T = _camera()
    T_cam_truck = invert_T(T)
    inside = project_box(K, T_cam_truck, box_corners([12, 0, 0.75], [1.9, 4.5, 1.5], np.eye(3)), (1600, 900))
    assert inside["bbox_clipped"] is not None and inside["truncation"] < 0.01
    # a box very close to the camera is cut by the image border
    near = project_box(K, T_cam_truck, box_corners([3.0, 0.5, 0.75], [1.9, 4.5, 1.5], np.eye(3)), (1600, 900))
    assert near["truncation"] > 0.2
    behind = project_box(K, T_cam_truck, box_corners([-10, 0, 0.75], [1.9, 4.5, 1.5], np.eye(3)), (1600, 900))
    assert behind["bbox_clipped"] is None
