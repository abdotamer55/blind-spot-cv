import json
import math

import numpy as np
import pytest

from src import adapt_vkitti2 as vk
from src.adapt_dataset import iter_frames, read_json
from src.provenance import ProvenanceError
from src.schemas import frame_from_dict
from src.truck_frame import pixel_to_ground


@pytest.fixture
def vcfg(cfg):
    c = json.loads(json.dumps(cfg))
    c["vkitti2"]["frame_rate_hz"] = 10
    c["vkitti2"]["image_size"] = [1242, 375]
    return c


def _run(tmp_path, vcfg, **kw):
    root = vk.make_synthetic_vkitti2(tmp_path / "vk", **kw)
    out = tmp_path / "synthetic_runs" / "vkitti2"
    man = vk.adapt_vkitti2(root, vcfg, out)
    return root, out, man


def test_required_config_is_validated(cfg, tmp_path):
    root = vk.make_synthetic_vkitti2(tmp_path / "vk")
    with pytest.raises(vk.Vkitti2FormatError, match="frame_rate_hz"):
        vk.adapt_vkitti2(root, cfg, tmp_path / "synthetic_runs" / "o")
    c = json.loads(json.dumps(cfg))
    c["vkitti2"]["frame_rate_hz"] = 10
    with pytest.raises(vk.Vkitti2FormatError, match="image_size"):
        vk.adapt_vkitti2(root, c, tmp_path / "synthetic_runs" / "o")


def test_synthetic_data_must_stay_in_synthetic_runs(tmp_path, vcfg):
    root = vk.make_synthetic_vkitti2(tmp_path / "vk")
    with pytest.raises(ProvenanceError):
        vk.adapt_vkitti2(root, vcfg, tmp_path / "elsewhere")


@pytest.mark.parametrize("inverted,sign,origin,shuffle", [
    (False, 1.0, "bottom_center", False),
    (True, 1.0, "bottom_center", False),
    (False, -1.0, "bottom_center", False),
    (False, 1.0, "center", False),
    (True, -1.0, "center", True),
])
def test_conventions_are_recovered_from_the_data(tmp_path, vcfg, inverted, sign, origin, shuffle):
    _, out, man = _run(tmp_path, vcfg, extrinsic_inverted=inverted, heading_sign=sign, origin=origin,
                       shuffle_columns=shuffle)
    conv = man["conventions"]["Scene01_clone"]
    assert conv["extrinsic"] == ("camera_to_world" if inverted else "world_to_camera")
    assert conv["heading_sign"] == sign and conv["origin"] == origin
    assert conv["mean_iou"] > 0.95 and min(conv["extrinsic_median_error_m"].values()) < 1e-6
    assert man["provenance"] == "synthetic" and man["camera_roles"]["Camera_0"] == "geometry_test"


def test_missing_column_gives_a_clear_error(tmp_path, vcfg):
    root = vk.make_synthetic_vkitti2(tmp_path / "vk")
    p = root / "Scene01" / "clone" / "bbox.txt"
    text = p.read_text().replace("occupancy_ratio", "occupancy")
    p.write_text(text)
    with pytest.raises(vk.Vkitti2FormatError, match="occupancy_ratio"):
        vk.adapt_vkitti2(root, vcfg, tmp_path / "synthetic_runs" / "o")


def test_truck_frame_positions_and_schema(tmp_path, vcfg):
    _, out, man = _run(tmp_path, vcfg)
    frames = list(iter_frames(out, "Scene01_clone", "Camera_0"))
    assert len(frames) == 8 and all(f["camera_role"] == "geometry_test" for f in frames)
    f = frames[3]
    rec = frame_from_dict(f)                                   # round trip through the shared schema
    assert rec.gt_objects and rec.dataset == "vkitti2"
    cam_z = 6.0 * 0.1 * 3
    by = {o["category_name"]: o for o in f["gt_objects"]}
    assert set(by) == {"Car", "Van", "Truck"}                   # 'Misc' is excluded
    car = by["Car"]
    assert car["pos_xy"][0] == pytest.approx(25.0 + 5.0 * 0.1 * 3 - cam_z, abs=1e-6)     # forward
    assert car["pos_xy"][1] == pytest.approx(-3.5, abs=1e-6)                             # world x right = truck y left (negated)
    assert car["center_z"] == pytest.approx(1.5 / 2, abs=1e-6)                           # centre height above the road
    assert abs(car["yaw"] - math.atan2(-math.sin(0.25), math.cos(0.25))) < 1e-6          # heading 0.25 rad to the right of forward
    assert car["rel_vel_xy"][0] == pytest.approx(5.0 - 6.0, abs=1e-6)
    assert car["motion_state"] == "moving" and car["world_speed_mps"] == pytest.approx(5.0, abs=1e-6)
    assert f["camera_height_m"] == pytest.approx(1.5, abs=1e-9)


def test_camera_round_trip_within_one_centimetre(tmp_path, vcfg):
    _, out, _ = _run(tmp_path, vcfg)
    f = list(iter_frames(out, "Scene01_clone", "Camera_1"))[2]
    K, T = np.array(f["K"]), np.array(f["T_truck_cam"])
    for x_truck, y_truck in [(8.0, 1.0), (15.0, -3.0), (30.0, 4.5)]:
        p_cam = np.linalg.inv(T) @ np.array([x_truck, y_truck, 0.0, 1.0])
        u, v = (K @ p_cam[:3])[:2] / p_cam[2]
        back = pixel_to_ground(K, T, u, v, 0.0)
        assert np.linalg.norm(back[:2] - [x_truck, y_truck]) < 0.01
    # the same point from the independent world description: camera at x = 0.5, z = 0.6
    assert T[:3, 3] == pytest.approx([0.0, 0.0, 1.5])
    world = np.array([2.0, 0.0, 0.6 + 12.0])                    # a road point 12 m ahead, 1.5 m to the right of the camera
    truck = np.array([world[2] - 0.6, -(world[0] - 0.5), 0.0])
    p_cam = np.linalg.inv(T) @ np.append(truck, 1.0)
    assert p_cam[0] == pytest.approx(world[0] - 0.5, abs=1e-6) and p_cam[2] == pytest.approx(12.0, abs=1e-6)


def test_oracle_comparison_runs_on_exact_ground_truth(tmp_path, vcfg):
    _, out, _ = _run(tmp_path, vcfg)
    summary = vk.oracle_comparison(out, vcfg, "synthetic")
    assert len(summary) > 0 and (out / "tables" / "oracle_geometry_summary.csv").exists()
    assert not summary["center_err_median"].isna().all()
