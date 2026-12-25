import numpy as np
import pytest
from shapely.geometry import Polygon

from src.adapt_dataset import BoxState, build_gt_objects, ego_velocity, ego_yaw_rates
from src.adapt_dataset import derive_motion_state
from src.zones import (assess_zone_relation, build_zones, compute_visibility, max_state,
                       object_warning_state, truck_body_polygon, visible_region)
from src.truck_frame import footprint_corners


def fp(x, y, yaw=0.0, size=(1.9, 4.5, 1.5)):
    return Polygon(footprint_corners([x, y], size, yaw))


def assess(poly, vel, cfg, motion="moving"):
    return assess_zone_relation(poly, None if vel is None else np.array(vel), build_zones(cfg),
                                truck_body_polygon(cfg), motion, cfg["ground_truth"])


def test_zone_membership(cfg):
    assert assess(fp(-2, 3.5), [0, 0], cfg)["zone"] == "left"
    assert assess(fp(-2, -3.5), [0, 0], cfg)["zone"] == "right"
    assert assess(fp(-2, 10.0), [0, 0], cfg)["zone"] == "none"
    assert assess(fp(30, 3.5), [0, 0], cfg)["zone"] == "none"


def test_zone_overlap_threshold(cfg):
    # footprint 1.9 m wide: centre at y=5.74 puts its inner edge at 4.79, a sliver of 0.01 m inside
    assert assess(fp(-2, 5.74), [0, 0], cfg)["zone"] == "none"


def test_lateral_ttc_left_and_right(cfg):
    r = assess(fp(-2, 4.0), [0.0, -0.5], cfg)
    assert r["lateral_gap_m"] == pytest.approx(4.0 - 0.95 - 1.275)
    assert r["closing_speed_mps"] == pytest.approx(0.5)
    assert r["lateral_ttc_sec"] == pytest.approx(r["lateral_gap_m"] / 0.5)
    assert r["risk_ttc_sec"] == pytest.approx(r["lateral_ttc_sec"]) and r["ttc_na_reason"] is None
    r = assess(fp(-2, -4.0), [0.0, 0.5], cfg)
    assert r["closing_speed_mps"] == pytest.approx(0.5) and r["lateral_ttc_sec"] is not None
    r = assess(fp(-2, 4.0), [0.0, 0.5], cfg)
    assert r["closing_speed_mps"] < 0 and r["risk_ttc_sec"] is None and r["ttc_na_reason"] == "diverging"


def test_body_overlap_gets_no_ttc_and_no_zero_gap(cfg):
    r = assess(fp(2.0, 0.5), [0.0, -1.0], cfg)
    assert r["overlaps_truck_body"] and r["lateral_gap_m"] is None
    assert r["risk_ttc_sec"] is None and r["ttc_na_reason"] == "same_lane_overlap"


def test_same_lane_follower_is_outside_the_conflict_path(cfg):
    r = assess(fp(-12, 0.0), [0.0, 0.0], cfg)
    assert not r["overlaps_truck_body"] and r["lateral_gap_m"] is None
    assert r["risk_ttc_sec"] is None and r["ttc_na_reason"] == "outside_conflict_path"


def test_longitudinal_ttc_from_behind_and_ahead(cfg):
    r = assess(fp(-14, 3.5), [3.0, 0.0], cfg)               # faster car approaching the zone from behind
    assert r["longitudinal_ttc_sec"] == pytest.approx((-6.0 - (-14 + 2.25)) / 3.0)
    assert r["lateral_ttc_sec"] is None and r["risk_ttc_sec"] == pytest.approx(r["longitudinal_ttc_sec"])
    r = assess(fp(20, 3.5), [-4.0, 0.0], cfg)               # truck catching up with a slower car ahead
    assert r["longitudinal_ttc_sec"] == pytest.approx((20 - 2.25 - 4.0) / 4.0)


def test_ttc_na_reasons(cfg):
    assert assess(fp(-14, 3.5), [-3.0, 0.0], cfg)["ttc_na_reason"] == "diverging"
    assert assess(fp(-14, 3.5), [0.05, 0.0], cfg)["ttc_na_reason"] == "insufficient_closing_speed"
    r = assess(fp(-30, 3.5), [1.0, 0.0], cfg)
    assert r["ttc_na_reason"] == "beyond_horizon" and r["longitudinal_ttc_sec"] > 10 and r["risk_ttc_sec"] is None
    assert assess(fp(-2, 3.5), None, cfg)["ttc_na_reason"] == "unknown_velocity"
    assert assess(fp(-2, 12.0), [0.0, -2.0], cfg)["ttc_na_reason"] == "outside_conflict_path"


def test_reason_precedence(cfg):
    # unknown velocity beats same-lane overlap
    assert assess(fp(2.0, 0.5), None, cfg)["ttc_na_reason"] == "unknown_velocity"


def test_parked_objects_have_components_but_no_risk(cfg):
    r = assess(fp(-14, 3.5), [10.0, 0.0], cfg, motion="parked")
    assert r["longitudinal_ttc_sec"] is not None
    assert r["risk_ttc_sec"] is None and r["ttc_na_reason"] == "parked_object"


def test_stopped_and_unknown_get_risk(cfg):
    for motion in ("stopped", "unknown", "moving"):
        assert assess(fp(-14, 3.5), [3.0, 0.0], cfg, motion)["risk_ttc_sec"] is not None


@pytest.mark.parametrize("visible,zone,dist,ttc,motion,expected", [
    (False, "left", 0.0, 1.0, "moving", ("CLEAR", "CLEAR")),
    (True, "left", 0.0, 1.0, "moving", ("CRITICAL", "CRITICAL")),
    (True, "left", 0.0, 5.0, "moving", ("WARNING", "WARNING")),
    (True, "left", 0.0, None, "stopped", ("WARNING", "WARNING")),
    (True, "left", 0.0, 1.0, "unknown", ("CRITICAL", "CRITICAL")),
    (True, "none", 1.5, 4.0, "moving", ("MONITOR", "MONITOR")),
    (True, "none", 1.5, None, "moving", ("CLEAR", "CLEAR")),
    (True, "none", 8.0, 3.0, "moving", ("CLEAR", "CLEAR")),
    (True, "left", 0.0, None, "parked", ("MONITOR", "WARNING")),
    (True, "none", 1.5, None, "parked", ("MONITOR", "MONITOR")),
    (True, "none", 8.0, None, "parked", ("CLEAR", "CLEAR")),
    (True, "left", 0.0, 0.5, "parked", ("MONITOR", "WARNING")),
])
def test_object_warning_state(cfg, visible, zone, dist, ttc, motion, expected):
    assert object_warning_state(visible, zone, dist, ttc, motion, cfg["ground_truth"]) == expected


@pytest.mark.parametrize("attrs,speed,expected", [
    (["vehicle.parked"], 5.0, ("parked", "attribute")),
    (["vehicle.stopped"], 5.0, ("stopped", "attribute")),
    (["vehicle.moving"], 0.0, ("moving", "attribute")),
    (["cycle.with_rider"], 3.0, ("moving", "ground_speed")),
    (["cycle.without_rider"], 0.1, ("stopped", "ground_speed")),
    ([], None, ("unknown", "none")),
])
def test_derive_motion_state(attrs, speed, expected):
    assert derive_motion_state(attrs, speed, 0.5) == expected


def test_max_state():
    assert max_state([]) == "CLEAR"
    assert max_state(["CLEAR", "WARNING", "MONITOR"]) == "WARNING"


def test_visibility_grid_rectangle(cfg):
    zone = Polygon([(0, 0), (2, 0), (2, 1), (0, 1)])
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    # camera at x=-5 looking along +x, height 1 m: sees the whole small zone at height 1 m
    R = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [-5, 0.5, 1.0]
    g = compute_visibility(zone, K, T, (1600, 900), 0.25, 0.5, ref_height=1.0)
    assert g["nx"] == 8 and g["ny"] == 4
    assert g["visible_fraction"] == 1.0
    assert visible_region(g, zone).area == pytest.approx(2.0)
    # camera looking the other way sees nothing
    T2 = T.copy()
    T2[:3, :3] = np.diag([-1, 1, -1]) @ R
    g2 = compute_visibility(zone, K, T2, (1600, 900), 0.25, 0.5, 1.0)
    assert g2["visible_fraction"] == 0.0 and visible_region(g2, zone).is_empty


def test_ego_velocity_central_difference():
    t = np.arange(5) * 1e5                              # microseconds
    pos = np.column_stack([np.arange(5) * 1.0, np.zeros(5), np.zeros(5)])   # 1 m per 0.1 s
    v = ego_velocity(pos, t)
    assert np.allclose(v[:, 0], 10.0) and np.allclose(v[:, 1:], 0.0)
    assert np.all(np.isnan(ego_velocity(pos[:1], t[:1])))


def test_ego_yaw_rates_constant_turn():
    t = np.arange(6) * 1e5                                   # 0.1 s steps
    yaw = 0.2 * t * 1e-6                                     # 0.2 rad/s, left turn
    quats = [[np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)] for a in yaw]
    assert np.allclose(ego_yaw_rates(quats, t), 0.2)
    assert np.allclose(ego_yaw_rates([[np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)] for a in -yaw], t), -0.2)
    assert ego_yaw_rates(quats[:1], t[:1]).tolist() == [0.0]


def test_ego_yaw_rates_across_the_pi_wrap():
    t = np.arange(4) * 1e5
    yaw = np.pi - 0.05 + 0.2 * t * 1e-6                      # crosses +pi
    quats = [[np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)] for a in yaw]
    assert np.allclose(ego_yaw_rates(quats, t), 0.2)


def test_relative_velocity_removes_the_rotation_of_the_truck(cfg):
    """A parked car beside the rear of a turning truck is not at rest relative to the truck body."""
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    box = BoxState(center=np.array([-4.0, 3.0, 0.8]), R=np.eye(3), size_wlh=np.array([1.9, 4.5, 1.5]),
                   vel=np.zeros(3), instance_token="t", category_name="vehicle.car", class_name="car",
                   attributes=["vehicle.parked"], visibility="4", num_lidar_pts=10, annotation_token=None,
                   interpolated=False)
    args = (np.eye(3), np.zeros(3), np.array([10.0, 0.0, 0.0]), np.zeros(3), K, T, [1600, 900],
            build_zones(cfg), truck_body_polygon(cfg), cfg)
    straight = build_gt_objects([box], *args)[0]
    assert straight.rel_vel_xy == pytest.approx([-10.0, 0.0])
    omega = 0.3                                              # the body point at (-4, 3) moves (10 - 0.9, -1.2)
    turning = build_gt_objects([box], *args, ego_omega=omega)[0]
    assert turning.rel_vel_xy == pytest.approx([-10.0 + omega * 3.0, omega * 4.0])
