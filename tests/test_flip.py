import json
import shutil

import cv2
import numpy as np
import pytest
from shapely.geometry import Polygon

from src import flip_augment as fa
from src.adapt_dataset import iter_frames, load_frames, read_json
from src.splits import load_split
from src.truck_frame import box_corners, project_box
from src.zones import assess_zone_relation, build_zones, truck_body_polygon


def _dev_frame(pipeline_out, scene=None, cam="CAM_BACK_LEFT"):
    split = load_split(pipeline_out)
    scene = scene or split["dev"][0]
    return next(f for f in load_frames(pipeline_out, scene, cam) if f["gt_objects"] and f["is_keyframe"])


def _approx_equal(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_approx_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_approx_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and abs(a - b) < 1e-6
    return a == b


def test_double_flip_returns_the_original(pipeline_out):
    f = _dev_frame(pipeline_out)
    twice = fa.flip_frame(fa.flip_frame(f))
    assert _approx_equal(twice, f)
    once = fa.flip_frame(f)
    assert once["is_flipped"] and once["frame_id"].endswith("__flip") and once["image_path"].startswith("flipped/")
    assert once["camera"] == fa.CAMERA_SWAP[f["camera"]] and once["side"] != f["side"]


def test_flipped_gt_matches_gt_recomputed_from_mirrored_geometry(pipeline_out, cfg):
    f = _dev_frame(pipeline_out)
    g = fa.flip_frame(f)
    zones, body = build_zones(cfg), truck_body_polygon(cfg)
    W = f["image_size"][0]
    K, T = np.array(g["K"]), np.array(g["T_truck_cam"])
    T_cam_truck = np.linalg.inv(T)
    assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    assert K[0, 2] == pytest.approx(W - f["K"][0][2])
    assert len(g["gt_objects"]) == len(f["gt_objects"]) > 0
    for o, fo in zip(f["gt_objects"], g["gt_objects"]):
        # mirrored footprint and relative velocity fed through the zone logic again
        fp = Polygon([(x, -y) for x, y in o["footprint_xy"]])
        vel = None if o["rel_vel_xy"] is None else np.array([o["rel_vel_xy"][0], -o["rel_vel_xy"][1]])
        rel = assess_zone_relation(fp, vel, zones, body, o["motion_state"], cfg["ground_truth"])
        assert rel["zone"] == fo["zone"]
        assert rel["zone_distance_m"] == pytest.approx(fo["zone_distance_m"])
        assert rel["overlaps_truck_body"] == fo["overlaps_truck_body"]
        for key in ("lateral_gap_m", "lateral_ttc_sec", "longitudinal_ttc_sec", "risk_ttc_sec"):
            assert (rel[key] is None) == (fo[key] is None)
            if rel[key] is not None:
                assert rel[key] == pytest.approx(fo[key], abs=1e-3)
        if abs(o["closing_speed_mps"] or 0.0) < 1e-3 and fo["ttc_na_reason"] in ("diverging", "insufficient_closing_speed"):
            # a closing speed of exactly zero is rounded in the stored records: sign is not recoverable
            assert rel["ttc_na_reason"] in ("diverging", "insufficient_closing_speed")
        else:
            assert rel["ttc_na_reason"] == fo["ttc_na_reason"]
        # mirrored box projected with the mirrored camera
        centre = np.array([o["pos_xy"][0], -o["pos_xy"][1], o["center_z"]])
        yaw = -o["yaw"]
        R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        proj = project_box(K, T_cam_truck, box_corners(centre, o["size_wlh"], R), f["image_size"], 0.1)
        if o["bbox_2d"] is None:
            assert fo["bbox_2d"] is None
        else:
            assert np.allclose(proj["bbox_clipped"], fo["bbox_2d"], atol=0.05)


def test_flip_zone_fields_swap(pipeline_out):
    f = _dev_frame(pipeline_out)
    g = fa.flip_frame(f)
    assert g["zone_occupied"] == {"left": f["zone_occupied"]["right"], "right": f["zone_occupied"]["left"]}
    assert g["gt_warning_state"] == f["gt_warning_state"]


def test_test_frames_cannot_be_flipped(pipeline_out):
    split = load_split(pipeline_out)
    scene = split["test"][0]
    f = next(iter_frames(pipeline_out, scene, "CAM_BACK_LEFT"))
    with pytest.raises(fa.FlipError):
        fa.flip_frame(f)


def test_visibility_grid_mirror_is_involutive(pipeline_out):
    vis = read_json(pipeline_out / "visibility_masks.json")
    scene = next(iter(vis))
    grid = vis[scene]["CAM_BACK_LEFT"]["left"]
    twice = fa.flip_visibility_grid(fa.flip_visibility_grid(grid))
    assert twice["visible"] == grid["visible"] and twice["y_min"] == pytest.approx(grid["y_min"])
    assert fa.flip_visibility_grid(grid)["y_min"] == pytest.approx(-(grid["y_min"] + grid["ny"] * grid["cell_m"]))


def test_write_flipped_dataset_dev_only_and_lazy_images(pipeline_out, fake_root, tmp_path):
    copy = tmp_path / "synthetic_runs" / "copy"
    shutil.copytree(pipeline_out, copy)
    split = load_split(copy)
    res = fa.write_flipped_dataset(copy)
    n_dev = sum(1 for s in split["dev"] for cam in read_json(copy / "manifest.json")["camera_roles"]
                for _ in iter_frames(copy, s, cam))
    assert res["n_frames"] == n_dev > 0
    man = read_json(copy / "flipped" / "manifest.json")
    assert set(man["files"]) == set(split["dev"]) and man["splits_included"] == ["dev"]
    for scene, cams in man["files"].items():
        for rel in cams.values():
            assert all(json.loads(l)["split"] == "dev" and json.loads(l)["is_flipped"]
                       for l in open(copy / "flipped" / rel))
    assert not (copy / "flipped" / "images").exists()                      # images are lazy
    n = fa.materialize_flipped_images(copy, fake_root, limit=3)
    assert n == 3 and len(list((copy / "flipped" / "images").rglob("*.jpg"))) >= 1
    # event statistics never read the flipped folder
    from src.scenarios import collect_scenarios
    assert collect_scenarios(copy, __import__("src.config", fromlist=["x"]).load_config())["scenes"] == read_json(copy / "manifest.json")["scenes"]


def test_flip_image_mirrors_pixels(tmp_path):
    img = np.zeros((10, 20, 3), np.uint8)
    img[:, :5] = 255
    cv2.imwrite(str(tmp_path / "a.png"), img)
    out = fa.flip_image(tmp_path / "a.png", tmp_path / "sub" / "b.png")
    flipped = cv2.imread(str(out))
    assert flipped[:, -5:].min() == 255 and flipped[:, :5].max() == 0
