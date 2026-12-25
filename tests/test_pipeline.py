import numpy as np

import fake_nuscenes as fn
from src.adapt_dataset import assign_split_in_place, iter_frames, load_frames, read_json
from src.schemas import frame_from_dict
from src.splits import load_split
from src.validation import validate_outputs


def _by_id(frame, fragment):
    return next(o for o in frame["gt_objects"] if fragment in o["track_id"])


def test_ground_offset_estimate(adapted):
    g = read_json(adapted["dir"] / "ground_estimate.json")
    assert abs(g["median_m"] - (-fn.build.__defaults__[2])) < 1e-6      # ego origin is 0.1 m above the road
    assert g["n"] > 0


def test_frame_counts(adapted):
    # 5 keyframes + 4 intervals x 5 sweeps = 25 frames per camera and scene
    for scene in ("scene-0001", "scene-0002"):
        for cam in ("CAM_FRONT_LEFT", "CAM_BACK_RIGHT"):
            frames = load_frames(adapted["dir"], scene, cam)
            assert len(frames) == 25
            assert sum(f["is_keyframe"] for f in frames) == 5
            assert all(frame_from_dict(f) for f in frames[:3])


def test_ground_truth_values(adapted):
    frames = load_frames(adapted["dir"], "scene-0001", "CAM_BACK_RIGHT")
    key0 = frames[0]
    b = _by_id(key0, "B_right")
    assert np.allclose(b["rel_vel_xy"], [-1.0, 0.3], atol=1e-3)
    assert b["zone"] == "right" and b["zone_visible"] == "right" and b["visible_in_camera"]
    # lateral gap = |y| - w/2 - truck half width, closing speed 0.3 m/s
    y = b["pos_xy"][1]
    assert abs(b["lateral_gap_m"] - (abs(y) - 0.95 - 1.275)) < 2e-3
    assert abs(b["closing_speed_mps"] - 0.3) < 1e-3
    assert abs(b["ttc_sec"] - b["lateral_gap_m"] / 0.3) < 5e-3
    assert b["lateral_ttc_sec"] == b["ttc_sec"] and b["risk_ttc_sec"] == b["lateral_ttc_sec"]
    assert b["ttc_na_reason"] is None and b["motion_state"] == "moving" and b["motion_state_source"] == "attribute"
    assert abs(b["world_speed_mps"] - np.hypot(10 * np.cos(0.3) - 1.0 * np.cos(0.3) - 0.3 * np.sin(0.3),
                                               10 * np.sin(0.3) - 1.0 * np.sin(0.3) + 0.3 * np.cos(0.3))) < 2e-3
    assert b["warning_state"] == "WARNING"
    f_truck = _by_id(key0, "F_same_lane")
    assert f_truck["lateral_gap_m"] is None and f_truck["ttc_sec"] is None
    assert f_truck["ttc_na_reason"] == "outside_conflict_path" and not f_truck["overlaps_truck_body"]
    d_far = [o for o in key0["gt_objects"] if "D_far" in o["track_id"]]
    assert not d_far                                    # beyond max_range_m
    assert not [o for o in key0["gt_objects"] if "pedestrian" in o["category_name"]]


def test_interpolated_sweeps_match_analytic_motion(adapted):
    frames = load_frames(adapted["dir"], "scene-0001", "CAM_BACK_LEFT")
    sweep = next(f for f in frames if not f["is_keyframe"] and f["frame_index"] == 8)
    a = _by_id(sweep, "A_left")
    t = (sweep["timestamp_us"] - fn.T0) * 1e-6          # object boxes are defined in absolute time
    assert a["is_interpolated"]
    assert abs(a["pos_xy"][0] - (-8.0 + 2.0 * t)) < 2e-3
    assert abs(a["pos_xy"][1] - 3.5) < 2e-3
    assert np.allclose(a["rel_vel_xy"], [2.0, 0.0], atol=2e-3)


def test_parked_flag_and_events(adapted):
    summary = adapted["result"]["summary"].set_index("scene")
    assert summary.loc["scene-0001", "n_event_instances"] >= 2
    assert summary.loc["scene-0001", "n_closing_instances"] == 1
    assert bool(summary.loc["scene-0002", "night"]) and not bool(summary.loc["scene-0001", "night"])
    c = _by_id(load_frames(adapted["dir"], "scene-0001", "CAM_FRONT_LEFT")[0], "C_parked")
    assert c["is_parked"]


def test_visibility_grids(adapted):
    vis = read_json(adapted["dir"] / "visibility_masks.json")["scene-0001"]
    assert vis["CAM_FRONT_LEFT"]["left"]["visible_fraction"] > 0.05
    assert vis["CAM_FRONT_LEFT"]["right"]["visible_fraction"] == 0.0
    assert vis["CAM_BACK_RIGHT"]["right"]["visible_fraction"] > 0.05


def test_split_v2_and_in_place_assignment(pipeline_out):
    split = load_split(pipeline_out)
    assert set(split["dev"]) | set(split["test"]) == {"scene-0001", "scene-0002"}
    assert not set(split["dev"]) & set(split["test"])
    frames = list(iter_frames(pipeline_out, "scene-0002", "CAM_FRONT_LEFT"))
    assert {f["split"] for f in frames} == {"test" if "scene-0002" in split["test"] else "dev"}
    assert all(("fa_subset" in f) for f in frames)


def test_split_assignment_rewrites_records(adapted, tmp_path):
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(adapted["dir"], copy)
    n = assign_split_in_place(copy, {"scene-0001": "dev", "scene-0002": "test"}, ["scene-0002"])
    assert n == 300                                       # 2 scenes x 6 cameras x 25 frames
    assert all(f["split"] == "test" and f["fa_subset"] for f in iter_frames(copy, "scene-0002", "CAM_FRONT_LEFT"))
    assert all(f["split"] == "dev" and not f["fa_subset"] for f in iter_frames(copy, "scene-0001", "CAM_FRONT_LEFT"))


def test_validation_report(pipeline_out, fake_root, cfg):
    report = validate_outputs(pipeline_out, fake_root, cfg, n_image_checks=20)
    failed = [c for c in report["checks"] if not c["passed"]]
    assert report["all_passed"], failed


def test_image_check_explains_a_dataset_that_is_not_extracted(pipeline_out, cfg, tmp_path):
    empty = tmp_path / "not_extracted"
    empty.mkdir()
    report = validate_outputs(pipeline_out, empty, cfg, n_image_checks=5)
    image = [c for c in report["checks"] if c["name"].startswith("sampled image files")][0]
    assert not image["passed"] and "not extracted" in image["detail"]
    skipped = validate_outputs(pipeline_out, empty, cfg, check_images=False)
    assert not [c for c in skipped["checks"] if c["name"].startswith("sampled image files")]
    assert skipped["all_passed"]


def test_generated_config_files_only_apply_when_asked(tmp_path):
    """Frozen values from real runs reach the pipeline scripts but never the tests and synthetic runs."""
    import shutil
    import yaml
    from src.config import DEFAULT_CONFIG, load_config
    shutil.copy(DEFAULT_CONFIG, tmp_path / "system_config.yaml")
    (tmp_path / "baseline_thresholds.yaml").write_text(yaml.safe_dump(
        {"baseline_keypoints": {"min_outliers": 99, "min_outlier_ratio": 0.9}}))
    assert load_config(tmp_path / "system_config.yaml")["baseline_keypoints"]["min_outliers"] == 99
    base = load_config(tmp_path / "system_config.yaml", include_generated=False)
    assert base["baseline_keypoints"]["min_outliers"] != 99
