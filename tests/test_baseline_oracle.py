import json
import shutil

import cv2
import numpy as np
import pandas as pd
import pytest

from src import baseline_keypoints as bk
from src import oracle as orc
from src.adapt_dataset import iter_frames, read_json
from src.provenance import ProvenanceError
from src.splits import load_split


def _texture(seed=0, size=(450, 800)):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur(rng.integers(0, 255, size, dtype=np.uint8), (0, 0), 1.5)


PARAMS = {"ratio_test": 0.8, "ransac_reproj_px": 3.0, "min_matches": 8, "min_outliers": 12,
          "min_outlier_ratio": 0.25}


@pytest.fixture(scope="module")
def backends(cfg):
    b = cfg["baseline_keypoints"]
    return {"mahotas": bk.create_backend(b), "sift": bk.create_backend(b, disabled=("SURF(mahotas)", "SURF(opencv)")),
            "orb": bk.create_backend(b, disabled=("SURF(mahotas)", "SURF(opencv)", "SIFT"))}


# ---------------------------------------------------------------- detector backends
def test_backend_priority_and_fallback(backends, cfg):
    assert backends["mahotas"].name == "SURF(mahotas)"
    assert backends["sift"].name == "SIFT" and backends["orb"].name == "ORB"
    with pytest.raises(RuntimeError):
        bk.create_backend(cfg["baseline_keypoints"], disabled=bk.BACKEND_ORDER)


def test_mahotas_surf_returns_xy_points_inside_mask(backends):
    img = _texture()
    mask = np.zeros(img.shape, np.uint8)
    mask[100:300, 200:600] = 255
    pts, desc = backends["mahotas"].detect(img, mask)
    assert len(pts) > 10 and desc.shape == (len(pts), 64)
    assert pts[:, 0].min() >= 200 and pts[:, 0].max() < 600       # x column
    assert pts[:, 1].min() >= 100 and pts[:, 1].max() < 300       # y column


@pytest.mark.parametrize("name", ["mahotas", "sift", "orb"])
def test_pair_without_independent_motion_is_not_occupied(backends, name):
    a = _texture()
    b = cv2.warpAffine(a, np.float32([[1, 0, 4], [0, 1, 0]]), (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REFLECT)
    res = bk.match_pair(a, b, np.full(a.shape, 255, np.uint8), backends[name], PARAMS)
    assert res["n_matches"] >= 15 and not res["occupied"]


@pytest.mark.parametrize("name", ["mahotas", "sift"])
def test_pair_with_independent_motion_is_occupied(backends, name):
    a = _texture()
    b = cv2.warpAffine(a, np.float32([[1, 0, 4], [0, 1, 0]]), (a.shape[1], a.shape[0]), borderMode=cv2.BORDER_REFLECT)
    patch = _texture(seed=5, size=(160, 260))
    a2, b2 = a.copy(), b.copy()
    a2[150:310, 200:460] = patch
    b2[150:310, 230:490] = patch
    mask = np.full(a.shape, 255, np.uint8)
    res = bk.match_pair(a2, b2, mask, backends[name], dict(PARAMS, min_outlier_ratio=0.1))
    assert res["n_outliers"] >= 12 and res["occupied"]
    assert not bk.match_pair(a2, b2, mask, backends[name], dict(PARAMS, min_outlier_ratio=0.9))["occupied"]


# ---------------------------------------------------------------- metrics and references
def test_average_precision_and_metrics():
    y = np.array([1, 0, 1, 0, 0], bool)
    assert bk.average_precision(y, np.array([0.9, 0.8, 0.7, 0.2, 0.1])) == pytest.approx((1 + 2 / 3) / 2)
    assert np.isnan(bk.average_precision(np.zeros(3, bool), np.arange(3)))
    m = bk.metrics(y, np.array([1, 1, 0, 0, 0], bool))
    assert (m["TP"], m["FP"], m["FN"], m["TN"]) == (1, 1, 1, 2)
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["flag_rate"] == 0.4


def _frames_df(rows):
    base = {"frame_id": "f", "scene": "s", "camera": "CAM_BACK_LEFT", "side": "left", "split": "dev", "fa_subset": False,
            "detector": "SURF(mahotas)", "status": "ok", "n_outliers": 0, "outlier_ratio": 0.0,
            "ego_speed_mps": 5.0, "gt_occupied": False, "gt_moving": False, "gt_moving_close": False,
            "pred_geometry": False, "pair_stride": 1, "time_s": 0.0, "outlier_cue": "none"}
    return pd.DataFrame([dict(base, frame_id="f%d" % i, **r) for i, r in enumerate(rows)])


def test_reference_predictors_and_label_consistency(cfg):
    df = _frames_df([{"gt_moving": True, "gt_occupied": True, "n_outliers": 30, "outlier_ratio": 0.6},
                     {"gt_moving": False, "gt_occupied": True},
                     {"ego_speed_mps": 0.0}, {"ego_speed_mps": 0.0}])
    table = bk.evaluate_all(df, cfg)
    t = table[(table["label"] == "gt_moving")].set_index("predictor")
    assert t.loc["always_positive", "flag_rate"] == 1.0 and t.loc["always_negative", "flag_rate"] == 0.0
    assert t.loc["ego_moving_only", "flag_rate"] == 0.5
    assert t.loc["keypoint_baseline", "TP"] == 1 and t.loc["keypoint_baseline", "FP"] == 0
    assert set(table["label"]) == set(bk.LABELS) and set(table["predictor"]) >= set(bk.REFERENCE_PREDICTORS)
    verdict = bk.beats_references(table, "dev", "gt_moving")
    assert verdict["beats_all_references"] is True


def test_frame_labels(cfg):
    obj = lambda **k: dict({"visible_in_camera": True, "zone_visible": "left", "motion_state": "moving",
                            "world_speed_mps": 4.0, "range_m": 8.0}, **k)
    fr = {"gt_objects": [obj(), obj(motion_state="parked", world_speed_mps=0.0)]}
    assert bk.frame_labels(fr, "left", cfg, 10.0) == {"gt_occupied": True, "gt_moving": True, "gt_moving_close": True}
    assert bk.frame_labels(fr, "left", cfg, 5.0)["gt_moving_close"] is False
    assert bk.frame_labels(fr, "left", cfg, None)["gt_moving_close"] is False
    assert bk.frame_labels(fr, "right", cfg, 10.0)["gt_occupied"] is False
    slow = {"gt_objects": [obj(world_speed_mps=0.2)]}
    assert bk.frame_labels(slow, "left", cfg, 10.0)["gt_moving"] is False


# ---------------------------------------------------------------- tuning on dev only
def test_tuning_uses_dev_scenes_and_loso(cfg):
    rows = []
    for scene in ("d1", "d2", "d3"):
        for i in range(6):
            pos = i < 3
            rows.append({"scene": scene, "gt_moving": pos, "gt_occupied": pos,
                         "n_outliers": 20 if pos else 2, "outlier_ratio": 0.5 if pos else 0.1})
    rows.append({"scene": "t1", "split": "test", "gt_moving": True, "n_outliers": 0})
    df = _frames_df(rows)
    split = {"dev": ["d1", "d2", "d3"], "test": ["t1"]}
    tuned = bk.tune_thresholds(df, cfg, split)
    assert tuned["fit_split"] == "dev" and tuned["dev_f1"] == 1.0
    assert tuned["min_outliers"] <= 20 and len(tuned["loso_folds"]) == 3
    assert tuned["loso_threshold_agreement"] == "3 of 3 folds"
    leaky = {"dev": ["d1", "d2"], "test": ["d3"]}
    with pytest.raises(ValueError):
        bk.tune_thresholds(df, cfg, leaky)


def test_frozen_thresholds_require_real_data(tmp_path, cfg):
    tuned = {"min_outliers": 8, "min_outlier_ratio": 0.25, "dev_f1": 0.5}
    paths = bk.write_baseline_thresholds(tmp_path, tuned, "synthetic", "member1-2.0", config_dir=tmp_path)
    assert [p.name for p in paths] == ["baseline_tuning.synthetic.json"]
    assert not (tmp_path / "baseline_thresholds.yaml").exists()
    paths = bk.write_baseline_thresholds(tmp_path, tuned, "real", "member1-2.0", config_dir=tmp_path)
    assert (tmp_path / "baseline_thresholds.yaml").exists() and (tmp_path / "baseline_tuning.json").exists()


# ---------------------------------------------------------------- false positives
def test_false_positive_categories_and_horizon(cfg):
    fp = _frames_df([
        {"n_outliers": 30, "outlier_ratio": 0.6, "ego_speed_mps": 0.0},
        {"n_outliers": 29, "outlier_ratio": 0.6, "ego_speed_mps": 8.0},
        {"n_outliers": 28, "outlier_ratio": 0.6, "ego_speed_mps": 8.0, "gt_occupied": True}])
    t = bk.false_positive_table(fp, cfg)
    assert list(t["category"]) == ["stationary_ego", "ego_moving_no_vehicle", "parked_vehicle_in_zone"]
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)     # level camera looking along +x
    pts = np.array([[100.0, 100.0], [100.0, 200.0]])                            # scaled by 0.5 -> rows 200, 400
    assert bk.horizon_row(K, T, np.array([800.0]))[0] == pytest.approx(450.0)
    assert bk.horizon_cue(K, T, pts, 0.5) == "above_horizon"
    assert bk.horizon_cue(K, T, np.array([[100.0, 300.0]]), 0.5) == "below_horizon"
    assert bk.horizon_cue(K, T, np.vstack([pts, [[100.0, 300.0]]]), 0.5) == "mixed"
    assert bk.horizon_cue(K, T, np.zeros((0, 2)), 0.5) == "none"


def test_run_baseline_and_gallery_on_fake_data(pipeline_out, fake_root, cfg, tmp_path):
    df = bk.run_baseline(pipeline_out, fake_root, cfg, scenes=["scene-0001"], cameras=["CAM_BACK_RIGHT"], progress=False)
    assert len(df) > 0 and {"gt_moving", "gt_moving_close", "pred_geometry", "detector", "outlier_cue"} <= set(df.columns)
    assert df["detector"].iloc[0] == "SURF(mahotas)"
    table = bk.evaluate_all(df, cfg)
    assert table.groupby(["split", "label", "predictor"]).size().max() == 1
    aux = bk.run_baseline(pipeline_out, fake_root, cfg, cameras=["CAM_FRONT"], progress=False)
    assert aux.empty                                              # auxiliary cameras never enter the baseline


def _primary_frames(pipeline_out, cfg, scene="scene-0001"):
    """Yield (frame, side, visible grid, zones) for every primary-camera frame of one scene."""
    from src.adapt_dataset import iter_frames, read_json
    from src.zones import build_zones
    vis = read_json(pipeline_out / "visibility_masks.json")
    zones = build_zones(cfg)
    for cam in cfg["cameras"]:
        side = cfg["camera_side"][cam]
        for fr in iter_frames(pipeline_out, scene, cam):
            yield fr, side, vis[scene][cam][side], zones


def test_geometry_predictor_flags_vehicles_in_the_zone(pipeline_out, cfg):
    """Vehicles inside the blind spot are mostly bottom-clipped; the predictor must still see them.

    Applying the centre correction to a clipped box pushes it out of the zone, which used to give
    a predictor that never fired (TP = 0 on every scene).
    """
    occupied = hit = clipped_in_zone = 0
    for fr, side, grid, zones in _primary_frames(pipeline_out, cfg):
        lab = bk.frame_labels(fr, side, cfg, None)
        if not lab["gt_occupied"]:
            continue
        occupied += 1
        clipped_in_zone += any(o["bottom_clipped"] for o in fr["gt_objects"]
                               if o["visible_in_camera"] and o["zone_visible"] == side)
        hit += bk.geometry_prediction(fr, side, zones, grid, cfg["oracle"]["max_ray_range_m"])
    assert occupied > 0 and clipped_in_zone > 0        # the fake data does contain clipped vehicles in the zone
    assert hit / occupied >= 0.5


def test_geometry_predictor_ignores_empty_frames(pipeline_out, cfg):
    for fr, side, grid, zones in _primary_frames(pipeline_out, cfg):
        if not bk.frame_labels(fr, side, cfg, None)["gt_occupied"]:
            quiet = dict(fr, gt_objects=[])
            assert bk.geometry_prediction(quiet, side, zones, grid, cfg["oracle"]["max_ray_range_m"]) is False
            return
    raise AssertionError("no frame without a vehicle in the zone in the fake data")


def test_refresh_geometry_outputs(pipeline_out, fake_root, cfg, tmp_path):
    """Refreshing a finished run changes only the geometry predictor and keeps the frozen thresholds."""
    out = tmp_path / "synthetic_runs" / "baseline"
    out.mkdir(parents=True)
    df = bk.run_baseline(pipeline_out, fake_root, cfg, scenes=["scene-0001"],
                         cameras=["CAM_BACK_LEFT", "CAM_BACK_RIGHT"], progress=False)
    true_geometry = df["pred_geometry"].copy()
    stale = df.assign(pred_geometry=False)              # what the buggy predictor stored
    stale.assign(provenance="synthetic").to_csv(out / "baseline_frames.csv", index=False)
    (out / "baseline_tuning.json").write_text(json.dumps({"min_outliers": 3, "min_outlier_ratio": 0.2,
                                                          "provenance": "synthetic"}))
    res = bk.refresh_geometry_outputs(pipeline_out, out, cfg)
    assert res["thresholds"] == {"min_outliers": 3, "min_outlier_ratio": 0.2}
    assert (res["frames"]["pred_geometry"].to_numpy() == true_geometry.to_numpy()).all()
    assert (out / "before_geometry_fix" / "baseline_frames.csv").exists()
    stale_back = pd.read_csv(out / "before_geometry_fix" / "baseline_frames.csv")
    assert not stale_back["pred_geometry"].any()        # the backup still holds the old values
    t = res["by_split"]
    geo = t[(t["predictor"] == "geometry_oracle") & (t["label"] == "gt_occupied")]
    assert geo["TP"].sum() > 0
    again = bk.refresh_geometry_outputs(pipeline_out, out, cfg)      # second run keeps the first backup
    assert not pd.read_csv(out / "before_geometry_fix" / "baseline_frames.csv")["pred_geometry"].any()
    assert (again["by_split"]["TP"].to_numpy() == t["TP"].to_numpy()).all()


def test_gallery_with_textured_images(tmp_path, cfg):
    """Gallery images and CSV for a hand-made adapted folder with textured pictures."""
    import fake_nuscenes as fn
    from src.adapt_dataset import adapt_nuscenes
    from src.nuscenes_tables import NuScenesTables
    root = tmp_path / "synthetic_runs" / "nusc"
    fn.build(root)
    for p in list((root / "samples").rglob("*.jpg")) + list((root / "sweeps").rglob("*.jpg")):
        cv2.imwrite(str(p), cv2.cvtColor(_texture(seed=hash(p.name) % 1000, size=(900, 1600)), cv2.COLOR_GRAY2BGR))
    out = tmp_path / "synthetic_runs" / "adapted"
    adapt_nuscenes(NuScenesTables(root), cfg, out, progress=False, provenance="synthetic")
    loose = json.loads(json.dumps(cfg))
    loose["baseline_keypoints"]["min_outliers"], loose["baseline_keypoints"]["min_outlier_ratio"] = 1, 0.0
    df = bk.run_baseline(out, root, loose, scenes=["scene-0001"], cameras=["CAM_BACK_LEFT"], progress=False)
    fp = bk.false_positive_table(df.assign(gt_moving=False), loose)
    assert len(fp) > 0
    gallery = bk.save_false_positive_gallery(fp, out, root, loose, tmp_path / "gallery")
    assert len(gallery) > 0 and (tmp_path / "gallery" / gallery["image"].iloc[0]).exists()
    assert (tmp_path / "gallery" / "false_positive_gallery.csv").exists()


# ---------------------------------------------------------------- oracle
def test_center_from_contact():
    # camera at the origin, vehicle seen end-on (heading along the ray): shift is half the length
    g = np.array([10.0, 0.0])
    assert orc.center_from_contact(g, [0, 0], 0.0, 4.5, 1.9) == pytest.approx([12.25, 0.0])
    # vehicle seen from the side (heading perpendicular to the ray): shift is half the width
    assert orc.center_from_contact(g, [0, 0], np.pi / 2, 4.5, 1.9) == pytest.approx([10.95, 0.0])
    assert orc.center_from_contact(g, g, 0.3, 4.5, 1.9) == pytest.approx(g)


def test_ground_point_rejects_far_hits():
    K = np.array([[1000.0, 0, 800], [0, 1000.0, 450], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=float)
    T[:3, 3] = [0, 0, 1.5]
    near = orc.ground_point(K, T, 800, 600, 60.0)            # 1.5 / (150/1000) = 10 m ahead
    assert near[0] == pytest.approx(10.0, abs=1e-6)
    assert orc.ground_point(K, T, 800, 460, 60.0) is None      # 1.5 / 0.01 = 150 m, beyond 60 m
    assert orc.ground_point(K, T, 800, 300, 60.0) is None      # above the horizon


def _geo_df(cam, ranges, dist, split="dev", clipped=False):
    n = len(ranges)
    return pd.DataFrame({"camera": cam, "split": split, "hit": True, "bottom_clipped": clipped,
                         "truncated": False, "range_m": ranges, "dist_to_footprint_m": dist,
                         "err_x_m": np.linspace(-0.5, 0.5, n), "err_y_m": np.linspace(0.5, -0.5, n),
                         "err_corrected_m": 0.3, "err_to_center_m": 1.0})


def test_range_reliability_rules(cfg):
    near = np.full(40, 3.0)
    mid = np.full(40, 12.0)
    far = np.full(10, 40.0)                                   # too few samples
    df = pd.concat([_geo_df("CAM_A", near, 0.5), _geo_df("CAM_A", mid, 3.0), _geo_df("CAM_A", far, 0.5),
                    _geo_df("CAM_A", np.full(40, 18.0), 0.5, split="test"),      # test data must be ignored
                    _geo_df("CAM_A", np.full(40, 18.0), 0.1, clipped=True),      # clipped data must be ignored
                    _geo_df("CAM_B", mid, 3.0)])
    rel = orc.compute_range_reliability(df, cfg)
    assert rel["cameras"]["CAM_A"]["max_reliable_range_m"] == 5            # only the 0-5 m bin qualifies
    assert rel["cameras"]["CAM_B"]["max_reliable_range_m"] is None
    assert rel["fit_split"] == "dev"


def test_noise_model_and_multiplier(cfg):
    rng = np.random.default_rng(1)
    n = 400
    df = _geo_df("CAM_A", np.full(n, 3.0), 0.5)
    df["err_x_m"], df["err_y_m"] = rng.normal(0, 0.4, n), rng.normal(0, 0.4, n)
    model = orc.MeasurementNoiseModel(orc.compute_noise_model(df, cfg))
    sigma = model.sigma_xy("CAM_A", 3.0)
    assert sigma == pytest.approx(0.4, rel=0.15)
    assert model.sigma_xy("CAM_A", 3.0, bottom_clipped=True) == pytest.approx(3.0 * sigma)
    assert model.sigma_xy("CAM_A", 45.0) == pytest.approx(sigma)           # nearest bin with data
    with pytest.raises(KeyError):
        model.sigma_xy("CAM_Z", 3.0)


def test_frozen_calibration_files_require_real_data(tmp_path):
    rel = {"cameras": {"CAM_A": {"max_reliable_range_m": 10}}}
    paths = orc.write_range_reliability(tmp_path, rel, "synthetic", "v", config_dir=tmp_path)
    assert [p.name for p in paths] == ["range_reliability.synthetic.json"]
    assert not (tmp_path / "range_reliability.json").exists() and not (tmp_path / "range_reliability.yaml").exists()
    assert orc.write_noise_model(tmp_path, {"cameras": {}}, "synthetic", "v").name == "measurement_noise_model.synthetic.json"
    assert not (tmp_path / "measurement_noise_model.json").exists()
    orc.write_range_reliability(tmp_path, rel, "real", "v", config_dir=tmp_path)
    assert (tmp_path / "range_reliability.json").exists() and (tmp_path / "range_reliability.yaml").exists()
    assert orc.write_noise_model(tmp_path, {"cameras": {}}, "real", "v").name == "measurement_noise_model.json"


def test_apply_range_reliability_rewrites_frames(pipeline_out, tmp_path):
    copy = tmp_path / "copy"
    shutil.copytree(pipeline_out, copy)
    rel = {"cameras": {"CAM_BACK_LEFT": {"max_reliable_range_m": 12.0}, "CAM_FRONT_LEFT": {"max_reliable_range_m": None}}}
    orc.apply_range_reliability(copy, rel)
    for fr in iter_frames(copy, "scene-0001", "CAM_BACK_LEFT"):
        for o in fr["gt_objects"]:
            expected = None if not o["visible_in_camera"] else o["range_m"] <= 12.0
            assert o["range_reliable"] == expected
    for fr in iter_frames(copy, "scene-0001", "CAM_FRONT_LEFT"):
        assert all(o["range_reliable"] in (None, False) for o in fr["gt_objects"])


def test_oracle_stage_outputs_and_geometry(pipeline_out, cfg, tmp_path):
    for name in ("oracle_geometry_check.csv", "oracle_geometry_summary.csv", "oracle_depth_ablation.csv"):
        t = pd.read_csv(pipeline_out / "tables" / name)
        assert (t["provenance"] == "synthetic").all()
    assert (pipeline_out / "figures" / "oracle_geometry_error.png").exists()
    assert (pipeline_out / "range_reliability.synthetic.json").exists()
    geo = pd.read_csv(pipeline_out / "tables" / "oracle_geometry_check.csv")
    assert geo["hit"].all() and set(geo["camera"]) >= {"CAM_FRONT", "CAM_BACK_RIGHT"}
    summary = orc.summarize_geometry(geo, cfg["oracle"]["range_bins_m"])
    assert summary["bottom_clipped"].isin([True, False]).all() and len(summary) >= 1
    n = orc.export_oracle_detections(pipeline_out, tmp_path / "oracle.jsonl")
    assert n == 200                                            # primary cameras only
    assert orc.export_oracle_detections(pipeline_out, tmp_path / "oracle_all.jsonl", include_auxiliary=True) == 300
    first = next(l for l in open(tmp_path / "oracle.jsonl") if '"detections": [{' in l)
    assert "gt_track_id" in first


def test_full_oracle_with_callables(pipeline_out):
    def geometry(K, T, bbox, label):
        g = orc.ground_point(K, T, 0.5 * (bbox[0] + bbox[2]), bbox[3], 60.0)
        return (0.0, 0.0) if g is None else (g[0], g[1])
    res = orc.run_full_oracle(pipeline_out, geometry, scenes=["scene-0001"])
    assert len(res) > 0 and res["err_m"].notna().all()
    smoothed = orc.run_full_oracle(pipeline_out, geometry, tracker_fn=lambda pts: [(p[1], p[2]) for p in pts],
                                   scenes=["scene-0001"])
    assert len(smoothed) == len(res)
