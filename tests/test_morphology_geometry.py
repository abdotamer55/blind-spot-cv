"""Tests of the Member 2 module: morphology, anchor, ground point, footprint, zone and contract."""
import json

import numpy as np
import pytest
from shapely.geometry import Polygon

from src.morph_eval import (box_silhouette_mask, degrade_mask, perturb_calibration, summarize_errors,
                            zone_report)
from src.morphology_geometry import (CLASS_PRIORS_WLH, MorphParams, contact_pixel, estimate_vehicle,
                                     make_geometry_fn, mask_from_bbox, pick_zone, process_frame,
                                     process_frame_with_meta, refine_mask)
from src.schemas import Detection, MorphGeometryOutput
from src.truck_frame import footprint_corners, pixel_to_ground
from src.zones import build_zones

W, H = 1600, 900
KNOWN = MorphParams(centre_model="corner")          # the synthetic cars have exactly the assumed heading
K = np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 450.0], [0.0, 0.0, 1.0]])
# Camera 1.6 m above the road at x = 4 m (front of the zone), looking backwards (-x).
# Camera x = truck +y, camera y = truck -z, camera z = truck -x.
T_CAM = np.eye(4)
T_CAM[:3, :3] = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
T_CAM[:3, 3] = [4.0, 0.0, 1.6]


def car_mask(cx, cy, label="car", yaw=0.0):
    w, l, h = CLASS_PRIORS_WLH[label]
    return box_silhouette_mask(K, T_CAM, [cx, cy, h / 2.0], [w, l, h], yaw, (W, H))


def car_mask_at(T, cx, cy):
    w, l, h = CLASS_PRIORS_WLH["car"]
    return box_silhouette_mask(K, T, [cx, cy, h / 2.0], [w, l, h], 0.0, (W, H))


def frame():
    return {"frame_id": "f_test", "K": K.tolist(), "T_truck_cam": T_CAM.tolist(), "image_size": [W, H]}


def bbox_of(mask):
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


# ------------------------------------------------------------------ morphology
def test_refine_removes_speckle_and_fills_hole():
    m = np.zeros((100, 100), dtype=bool)
    m[30:70, 30:70] = True
    m[48:51, 48:51] = False            # hole
    m[5:8, 5:8] = True                 # detached speckle
    r = refine_mask(m)
    assert not r[5:8, 5:8].any()
    assert r[48:51, 48:51].all()
    assert r[32:68, 32:68].all()
    assert r.sum() >= 0.99 * 40 * 40            # only the four corner pixels are rounded off


def test_refine_keeps_rows_at_the_image_border():
    m = np.zeros((100, 100), dtype=bool)
    m[60:100, 30:70] = True            # touches the bottom row
    r = refine_mask(m)
    assert r[99, 31:69].all()                   # the bottom row survives
    assert r.sum() >= m.sum() - 4               # at most the four corner pixels are rounded off


def test_refine_empty_mask():
    assert not refine_mask(np.zeros((10, 10), dtype=bool)).any()


def test_contact_pixel_known_rectangle():
    m = np.zeros((100, 100), dtype=bool)
    m[20:50, 40:60] = True
    u, v, clipped = contact_pixel(m)
    assert (u, v, clipped) == (50.0, 50.0, False)


def test_contact_pixel_flags_bottom_clipping():
    m = np.zeros((100, 100), dtype=bool)
    m[60:100, 40:60] = True
    assert contact_pixel(m)[2] is True
    assert contact_pixel(np.zeros((10, 10), dtype=bool)) is None


def test_contact_pixel_crop_offsets():
    m = np.zeros((100, 100), dtype=bool)
    m[20:50, 40:60] = True
    crop = m[10:60, 30:70]
    assert contact_pixel(crop, image_h=100, x_offset=30, y_offset=10) == contact_pixel(m)


def test_bbox_mask_gives_bottom_centre_anchor():
    m = mask_from_bbox([700.0, 400.0, 900.0, 500.0], (H, W))
    u, v, _ = contact_pixel(m)
    assert (u, v) == (800.0, 500.0)


# ------------------------------------------------------------------ geometry
def test_pixel_to_ground_matches_hand_computation():
    # a pixel 150 rows below the principal point looks down at atan(150/1200); the ray meets the
    # road at 1.6 / (150/1200) = 12.8 m behind the camera, which stands at x = 4
    g = pixel_to_ground(K, T_CAM, 800.0, 600.0, 0.0)
    assert g[0] == pytest.approx(4.0 - 12.8, abs=1e-6)
    assert g[1] == pytest.approx(0.0, abs=1e-9)
    assert g[2] == pytest.approx(0.0, abs=1e-9)


def test_pixel_above_horizon_has_no_ground_point():
    assert pixel_to_ground(K, T_CAM, 800.0, 300.0, 0.0) is None


def test_round_trip_car_in_left_zone(cfg):
    mask = car_mask(-6.0, 3.0)
    est = estimate_vehicle(K, T_CAM, mask, "car", cfg, KNOWN)
    assert est is not None
    err = np.hypot(est.center_xy[0] + 6.0, est.center_xy[1] - 3.0)
    assert err < 0.2
    assert est.zone == "left"
    assert est.bottom_clipped is False
    assert est.box.label == "car" and est.box.size_wlh == [1.9, 4.5, 1.5]


def test_round_trip_car_in_right_zone(cfg):
    est = estimate_vehicle(K, T_CAM, car_mask(-6.0, -3.0), "car", cfg)
    assert est.zone == "right"


def test_far_car_is_outside_the_zones(cfg):
    T = T_CAM.copy()
    T[0, 3] = 8.0                                              # farther back so the whole car is in view
    est = estimate_vehicle(K, T, car_mask_at(T, -6.0, 7.5), "car", cfg, KNOWN)
    assert est is not None and est.zone == "none"
    assert est.center_xy[1] == pytest.approx(7.5, abs=0.5)


def test_mask_cut_by_the_image_side_biases_the_position(cfg):
    """Documented limit: a car cut by the left or right image edge is placed too close to the optical axis."""
    est = estimate_vehicle(K, T_CAM, car_mask(-6.0, 6.5), "car", cfg, KNOWN)
    assert est is not None and est.center_xy[1] < 6.5 - 0.5


def test_corner_model_beats_view_ray_for_a_face_on_car(cfg):
    """A car seen end-on: the contact point is the middle of its near face, not a corner."""
    mask = car_mask(-6.0, 3.0)
    errs = {}
    for model in ("corner", "view_ray"):
        est = estimate_vehicle(K, T_CAM, mask, "car", cfg, MorphParams(centre_model=model))
        errs[model] = float(np.hypot(est.center_xy[0] + 6.0, est.center_xy[1] - 3.0))
    assert errs["corner"] < errs["view_ray"]


def test_extreme_corner_centre_for_known_cases():
    from src.morphology_geometry import center_from_extreme_corner
    # camera looks along -x at a car aligned with x: centre is half a length farther along -x
    c = center_from_extreme_corner([-4.0, 3.0], [-1.0, 0.0], 0.0, 4.5, 1.9)
    assert np.allclose(c, [-6.25, 3.0])
    # camera looks along +y at the same car: the near side is the long side, centre is half a width farther
    c = center_from_extreme_corner([-4.0, 3.0], [0.0, 1.0], 0.0, 4.5, 1.9)
    assert np.allclose(c, [-4.0, 3.95])
    # a diagonal view puts the contact on a corner: shift by half a length and half a width
    d = np.array([-1.0, 1.0]) / np.sqrt(2.0)
    c = center_from_extreme_corner([-4.0, 3.0], d, 0.0, 4.5, 1.9)
    assert np.allclose(c, [-4.0 - 2.25, 3.0 + 0.95])


def test_pick_zone_threshold(cfg):
    zones = build_zones(cfg)
    inside = Polygon(footprint_corners([-2.0, 3.5], (1.9, 4.5, 1.5), 0.0))
    sliver = Polygon(footprint_corners([-2.0, 5.74], (1.9, 4.5, 1.5), 0.0))
    assert pick_zone(inside, zones, 0.05) == "left"
    assert pick_zone(sliver, zones, 0.05) == "none"


def test_zone_cars_seen_from_the_rear_of_the_truck_are_bottom_clipped(cfg):
    """A 1.6 m camera cannot see the road closer than about 4.3 m, so a car beside the truck loses its
    contact point. This is the situation the truncated flag exists for."""
    T = T_CAM.copy()
    T[0, 3] = 0.0                                              # camera at the truck origin
    est = estimate_vehicle(K, T, car_mask_at(T, -6.0, 3.0), "car", cfg)
    assert est is not None and est.bottom_clipped is True


def test_empty_mask_returns_none(cfg):
    assert estimate_vehicle(K, T_CAM, np.zeros((H, W), dtype=bool), "car", cfg) is None


# ------------------------------------------------------------------ the frame contract
def test_process_frame_contract(cfg):
    m1, m2 = car_mask(-6.0, 3.0), car_mask(-9.0, -3.0, "truck")
    dets = [Detection("car", 0.9, bbox_of(m1), truncated=True),
            Detection("truck", 0.8, bbox_of(m2)),
            Detection("car", 0.7, [700.0, 100.0, 900.0, 300.0])]     # above the horizon
    out, kept, dropped = process_frame_with_meta(frame(), dets, cfg, masks=[m1, m2, None])
    assert isinstance(out, MorphGeometryOutput)
    assert kept == [0, 1] and dropped == [2]
    n = len(kept)
    assert len(out.ground_points_xy) == len(out.truncated_flags) == len(out.vehicle_3d_boxes) \
        == len(out.zone_hits) == n
    assert out.frame_id == "f_test"
    assert out.truncated_flags == [True, False]
    assert out.zone_hits == ["left", "right"]
    assert [b.label for b in out.vehicle_3d_boxes] == ["car", "truck"]
    json.dumps(out.to_dict())                                     # plain JSON types only


def test_process_frame_without_detections(cfg):
    out = process_frame(frame(), [], cfg)
    assert out.to_dict() == {"frame_id": "f_test", "ground_points_xy": [], "truncated_flags": [],
                             "vehicle_3d_boxes": [], "zone_hits": []}


def test_process_frame_without_masks_uses_the_bbox(cfg):
    det = Detection("car", 1.0, [700.0, 400.0, 900.0, 500.0])
    out = process_frame(frame(), [det], cfg)
    assert len(out.vehicle_3d_boxes) == 1


def test_bottom_clipped_mask_is_flagged_in_the_output(cfg):
    det = Detection("car", 1.0, [700.0, 800.0, 900.0, 900.0])      # touches the image bottom
    out = process_frame(frame(), [det], cfg)
    assert out.truncated_flags == [True]


def test_geometry_fn_matches_the_bbox_pipeline(cfg):
    box = [700.0, 400.0, 900.0, 500.0]
    fn = make_geometry_fn(cfg)
    cx, cy = fn(K, T_CAM, box, "car")
    est = estimate_vehicle(K, T_CAM, mask_from_bbox(box, (H, W)), "car", cfg)
    assert (cx, cy) == pytest.approx(tuple(est.center_xy), abs=1e-6)
    assert all(np.isnan(fn(K, T_CAM, [700.0, 100.0, 900.0, 300.0], "car")))


# ------------------------------------------------------------------ evaluation helpers
def test_perturb_calibration_keeps_a_rotation():
    T = perturb_calibration(T_CAM, 1.0, 0.1)
    R = T[:3, :3]
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert T[2, 3] == pytest.approx(1.7)
    assert np.allclose(perturb_calibration(T_CAM, 0.0, 0.0), T_CAM)


def test_morphology_helps_on_degraded_masks(cfg):
    """Over many seeds the refined anchor is closer to the truth than the raw anchor."""
    base = car_mask(-6.0, 3.0)
    raw_err, ref_err = [], []
    for seed in range(40):
        m = degrade_mask(base, np.random.default_rng(seed), "mild")
        for refine, store in ((False, raw_err), (True, ref_err)):
            est = estimate_vehicle(K, T_CAM, m, "car", cfg, KNOWN, refine=refine)
            store.append(np.hypot(est.center_xy[0] + 6.0, est.center_xy[1] - 3.0))
    assert np.mean(ref_err) < np.mean(raw_err)
    assert np.mean(ref_err) < 0.3


def test_zone_report_counts():
    import pandas as pd
    df = pd.DataFrame({"valid": [True, True, True, True],
                       "gt_zone": ["left", "left", "none", "right"],
                       "est_zone": ["left", "none", "left", "right"]})
    z = zone_report(df)
    assert (z["tp"], z["fp"], z["fn"]) == (2, 1, 1)
    assert z["zone_agreement"] == pytest.approx(0.5)
    assert z["precision"] == pytest.approx(2 / 3) and z["recall"] == pytest.approx(2 / 3)


def test_summarize_errors_bins():
    import pandas as pd
    df = pd.DataFrame({"valid": [True] * 4, "range_m": [2.0, 3.0, 12.0, 13.0],
                       "bottom_clipped": [False] * 4, "err_center_m": [0.1, 0.3, 1.0, 2.0],
                       "err_along_m": [0.0] * 4})
    s = summarize_errors(df, [0, 5, 10, 15])
    assert list(s["range_bin"]) == ["0-5", "10-15"]
    assert list(s["n"]) == [2, 2]


def test_width_policy_recovers_a_clipped_car(cfg):
    """With the contact point lost, depth from the mask width places the car much closer to the truth."""
    T = T_CAM.copy()
    T[0, 3] = 0.0
    mask = car_mask_at(T, -6.0, 1.2)
    contact = estimate_vehicle(K, T, mask, "car", cfg, MorphParams(clipped_policy="contact"))
    width = estimate_vehicle(K, T, mask, "car", cfg, MorphParams(clipped_policy="width"))
    assert contact.bottom_clipped and width.method == "width" and contact.method == "contact"
    err = lambda e: float(np.hypot(e.center_xy[0] + 6.0, e.center_xy[1] - 1.2))
    assert err(width) < err(contact)


def test_width_policy_ignores_masks_cut_by_the_side(cfg):
    T = T_CAM.copy()
    T[0, 3] = 0.0
    mask = car_mask_at(T, -4.0, 3.0)                          # runs off the right edge
    est = estimate_vehicle(K, T, mask, "car", cfg, MorphParams(clipped_policy="width"))
    assert est.method == "contact"


def test_shift_policy_moves_a_clipped_estimate_toward_the_camera(cfg):
    T = T_CAM.copy()
    T[0, 3] = 0.0
    mask = car_mask_at(T, -6.0, 1.2)
    plain = estimate_vehicle(K, T, mask, "car", cfg, MorphParams(clipped_policy="contact"))
    moved = estimate_vehicle(K, T, mask, "car", cfg, MorphParams(clipped_policy="shift", clipped_shift_m=2.0))
    cam = T[:2, 3]
    d0 = np.hypot(*(np.array(plain.center_xy) - cam))
    d1 = np.hypot(*(np.array(moved.center_xy) - cam))
    assert d0 - d1 == pytest.approx(2.0, abs=1e-6)
    assert moved.method == "shift"


def test_shift_policy_leaves_unclipped_estimates_alone(cfg):
    mask = car_mask(-6.0, 3.0)
    a = estimate_vehicle(K, T_CAM, mask, "car", cfg, MorphParams(clipped_policy="contact"))
    b = estimate_vehicle(K, T_CAM, mask, "car", cfg, MorphParams(clipped_policy="shift", clipped_shift_m=2.0))
    assert a.center_xy == b.center_xy and b.method == "contact"


def test_f1_from_counts():
    from src.morph_eval import f1_from_counts
    r = f1_from_counts(8, 2, 2)
    assert r["precision"] == pytest.approx(0.8) and r["recall"] == pytest.approx(0.8) and r["f1"] == pytest.approx(0.8)
    assert f1_from_counts(0, 0, 5)["f1"] == 0.0
