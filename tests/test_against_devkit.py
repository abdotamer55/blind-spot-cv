"""Cross-check against the official nuScenes devkit on the synthetic dataset."""
import numpy as np
import pytest

nuscenes = pytest.importorskip("nuscenes")
from nuscenes.nuscenes import NuScenes                               # noqa: E402
from nuscenes.utils.geometry_utils import BoxVisibility, view_points   # noqa: E402

from src.zones import truck_body_polygon  # noqa: E402
from src.adapt_dataset import SceneBoxes, build_gt_objects, camera_calibration, truck_origin_in_ego  # noqa: E402
from src.adapt_dataset import estimate_ground_offset                 # noqa: E402
from src.truck_frame import box_corners, invert_T, quat_to_rot, transform_points   # noqa: E402
from src.zones import build_zones                                    # noqa: E402


@pytest.fixture(scope="module")
def nusc(fake_root):
    return NuScenes(version="v1.0-mini", dataroot=str(fake_root), verbose=False)


def test_box_velocity_matches_devkit(tables, nusc):
    for ann in nusc.sample_annotation:
        ours = tables.box_velocity(ann["token"])
        ref = nusc.box_velocity(ann["token"])
        assert np.allclose(ours, ref, equal_nan=True, atol=1e-9)


def test_projection_matches_devkit(tables, nusc, cfg):
    ground = estimate_ground_offset(tables, cfg)
    origin = truck_origin_in_ego(cfg, ground)
    zones = build_zones(cfg)
    body = truck_body_polygon(cfg)
    checked = 0
    boxes_2d = 0
    for scene in tables.scenes():
        samples = tables.scene_samples(scene)
        sb = SceneBoxes(tables, samples, cfg)
        for k, sample in enumerate(samples):
            for channel in cfg["cameras"]:
                sd_tok = tables.keyframe_sd[(sample["token"], channel)]
                sd = tables.get("sample_data", sd_tok)
                ego = tables.get("ego_pose", sd["ego_pose_token"])
                K, T_truck_cam = camera_calibration(tables, sd["calibrated_sensor_token"], origin)
                objs = build_gt_objects(sb.keyframe_boxes(k), quat_to_rot(ego["rotation"]),
                                        np.array(ego["translation"]), np.zeros(3), origin, K, T_truck_cam,
                                        [sd["width"], sd["height"]], zones, body, cfg)
                _, boxes, K_dev = nusc.get_sample_data(sd_tok, box_vis_level=BoxVisibility.NONE)
                assert np.allclose(K_dev, K)
                by_inst = {}
                for ann_tok in nusc.get("sample", sample["token"])["anns"]:
                    a = nusc.get("sample_annotation", ann_tok)
                    by_inst[a["instance_token"]] = ann_tok
                for o in objs:
                    box_dev = next(b for b in boxes if b.token == by_inst[o.track_id])
                    # truck frame -> camera frame through our calibration
                    R = np.array([[np.cos(o.yaw), -np.sin(o.yaw), 0], [np.sin(o.yaw), np.cos(o.yaw), 0], [0, 0, 1]])
                    corners_truck = box_corners([o.pos_xy[0], o.pos_xy[1], o.center_z], o.size_wlh, R)
                    ours = transform_points(invert_T(T_truck_cam), corners_truck)
                    assert np.allclose(ours.T, box_dev.corners(), atol=1e-6)
                    if o.visible_in_camera and not o.truncated and (ours[:, 2] > 0.1).all():
                        uv = view_points(box_dev.corners(), K_dev, normalize=True)[:2]
                        ref = [uv[0].min(), uv[1].min(), uv[0].max(), uv[1].max()]
                        assert np.allclose(o.bbox_2d, ref, atol=1e-2)
                        boxes_2d += 1
                    checked += 1
    assert checked > 50
    assert boxes_2d >= 1
