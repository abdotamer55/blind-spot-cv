import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import cv_splits, provenance, scenarios, splits, tracking
from src.adapt_dataset import iter_frames, load_frames, read_json
from src.schemas import AdaptedFrame, GTObject, frame_from_dict
from src.validation import validate_outputs


# ---------------------------------------------------------------- provenance
def test_provenance_detection_and_isolation(fake_root, tmp_path):
    assert provenance.detect_provenance(fake_root) == "synthetic"
    assert provenance.detect_provenance(tmp_path) == "real"
    with pytest.raises(provenance.ProvenanceError):
        provenance.require_real("synthetic", "split_manifest.json")
    provenance.require_real("real", "split_manifest.json")
    with pytest.raises(provenance.ProvenanceError):
        provenance.assert_isolated_output("synthetic", tmp_path / "data")
    provenance.assert_isolated_output("synthetic", tmp_path / "synthetic_runs" / "x")
    provenance.assert_isolated_output("real", tmp_path / "data")


# ---------------------------------------------------------------- schema round trip
def test_schema_v2_roundtrip_from_real_records(pipeline_out):
    frame = next(f for f in load_frames(pipeline_out, "scene-0001", "CAM_BACK_LEFT") if f["gt_objects"])
    obj = frame_from_dict(frame)
    assert isinstance(obj, AdaptedFrame) and isinstance(obj.gt_objects[0], GTObject)
    assert obj.camera_role == "primary" and obj.is_flipped is False
    assert set(obj.zone_occupied_moving) == {"left", "right"}
    for field in ("motion_state", "motion_state_source", "world_speed_mps", "lateral_ttc_sec",
                  "longitudinal_ttc_sec", "risk_ttc_sec", "ttc_na_reason", "overlaps_truck_body",
                  "bottom_clipped", "range_reliable", "warning_state_uncapped"):
        assert field in GTObject.__dataclass_fields__
    aux = next(iter_frames(pipeline_out, "scene-0001", "CAM_FRONT"))
    assert aux["camera_role"] == "auxiliary" and aux["side"] == "none"


def test_auxiliary_cameras_are_exported_with_masks_but_not_counted(pipeline_out):
    manifest = read_json(pipeline_out / "manifest.json")
    assert manifest["camera_roles"]["CAM_BACK"] == "auxiliary" and "CAM_BACK" not in manifest["cameras"]
    vis = read_json(pipeline_out / "visibility_masks.json")["scene-0001"]
    assert set(vis) == set(manifest["camera_roles"])
    assert all(set(v) == {"left", "right"} for v in vis.values())
    summary = pd.read_csv(pipeline_out / "scene_summary.csv")
    manual = len({o["track_id"] for cam in manifest["cameras"] for f in iter_frames(pipeline_out, "scene-0001", cam)
                  for o in f["gt_objects"] if o["visible_in_camera"] and o["zone_visible"] != "none"})
    assert int(summary.set_index("scene").loc["scene-0001", "n_event_instances"]) == manual


# ---------------------------------------------------------------- scenario table
def _obj(track, **kw):
    base = {"track_id": track, "visible_in_camera": True, "zone_visible": "none", "motion_state": "moving",
            "rel_vel_xy": [2.0, 0.0], "longitudinal_ttc_sec": None, "lateral_ttc_sec": None, "lateral_gap_m": 5.0}
    base.update(kw)
    return base


def _write_adapted(root: Path, scenes_frames, night=()):
    (root / "frames").mkdir(parents=True)
    scenes = list(scenes_frames)
    manifest = {"scenes": scenes, "cameras": ["CAM_A"], "auxiliary_cameras": [], "camera_roles": {"CAM_A": "primary"}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    pd.DataFrame({"scene": scenes, "night": [s in night for s in scenes], "rain": False}).to_csv(
        root / "scene_summary.csv", index=False)
    for scene, frames in scenes_frames.items():
        d = root / "frames" / scene
        d.mkdir()
        with open(d / "CAM_A.jsonl", "w") as f:
            for i, objs in enumerate(frames):
                f.write(json.dumps({"frame_id": "%s_%d" % (scene, i), "is_keyframe": i % 2 == 0, "gt_objects": objs}) + "\n")


def test_scenario_categories(tmp_path, cfg):
    inside = lambda t, **k: _obj(t, zone_visible="left", **k)
    frames = {
        "s1": [[inside("m1")], [inside("m1")], [inside("m1")],                                   # lateral passing (3 frames)
               [_obj("slow", zone_visible="left", rel_vel_xy=[0.1, 0.0])],                       # too slow
               [_obj("r1", longitudinal_ttc_sec=3.0)],                                           # rear approaching
               [_obj("c1", lateral_ttc_sec=2.0, lateral_gap_m=1.0)],                             # cut-in
               [_obj("c2", lateral_ttc_sec=2.0, lateral_gap_m=4.0)]],                            # gap too large
        "s2": [[inside("p1", motion_state="parked")], [inside("st1", motion_state="stopped")],
               [inside("m2")], [inside("m2")]],                                                  # only 2 frames of m2
    }
    _write_adapted(tmp_path / "a", frames, night=["s2"])
    tabs = scenarios.build_scenario_tables(scenarios.collect_scenarios(tmp_path / "a", cfg), cfg, "synthetic")
    t = tabs["scenario_table"].set_index("category")
    assert t.loc["lateral_passing", "n_track_events"] == 1 and t.loc["lateral_passing", "n_frames"] == 3
    assert t.loc["rear_approaching", "n_track_events"] == 1
    assert t.loc["cut_in", "n_track_events"] == 1
    assert t.loc["parked_in_zone", "n_track_events"] == 1 and t.loc["stopped_in_zone", "n_track_events"] == 1
    assert t.loc["night", "n_scenes"] == 1 and t.loc["night", "n_track_events"] == 3
    assert t.loc["rain", "n_track_events"] == 0 and bool(t.loc["rain", "gap"])
    assert bool(t.loc["lateral_passing", "gap"])               # 1 < min_events (3)
    assert (tabs["scenario_table"]["provenance"] == "synthetic").all()
    m = tabs["scenario_matrix"].set_index("scene")
    assert m.loc["s1", "lateral_passing"] == 1 and m.loc["s2", "parked_in_zone"] == 1
    mv = tabs["moving_vehicles_per_scene"].set_index("scene")
    assert mv.loc["s1", "n_moving_vehicle_instances"] == 5 and mv.loc["s2", "n_moving_vehicle_instances"] == 1


def test_scenario_outputs_written(pipeline_out):
    for name in ("scenario_table", "scenario_matrix", "moving_vehicles_per_scene"):
        assert (pipeline_out / "tables" / (name + ".csv")).exists()
    assert (pipeline_out / "figures" / "scenario_heatmap.png").exists()


# ---------------------------------------------------------------- split v2
def _pool(n=8, night=(0, 1), parked_dominant=(2,)):
    names = ["s%02d" % i for i in range(n)]
    rng = np.random.default_rng(3)
    mat = pd.DataFrame(rng.integers(0, 4, (n, len(scenarios.CATEGORIES))), columns=list(scenarios.CATEGORIES))
    mat["night"] = [1 if i in night else 0 for i in range(n)]
    mat.insert(0, "scene", names)
    summ = pd.DataFrame({"scene": names, "night": [i in night for i in range(n)],
                         "n_event_instances_moving": [0 if i in parked_dominant else 3 for i in range(n)],
                         "n_event_instances_stopped": 0, "n_event_instances_unknown": 0,
                         "n_event_instances_parked": [4 if i in parked_dominant else 1 for i in range(n)],
                         "n_event_instances": 4, "n_event_frames": rng.integers(5, 30, n)})
    return summ, mat


def test_split_constraints_and_determinism(cfg):
    summ, mat = _pool()
    a, b = splits.choose_split(summ, mat, cfg), splits.choose_split(summ, mat, cfg)
    assert a == b and a["method"] == "exhaustive"
    assert not set(a["dev"]) & set(a["test"]) and len(a["dev"]) + len(a["test"]) == 8
    night = set(summ.loc[summ["night"], "scene"])
    assert night & set(a["test"]) and night & set(a["dev"])
    assert "s02" in a["test"] and a["fa_subset"] == ["s02"]
    assert all(c["satisfied"] for c in a["constraints"].values())
    assert splits.parked_dominant_scenes(summ) == ["s02"]


def test_split_reports_infeasible_constraints(cfg):
    summ, mat = _pool(n=4, night=(0,), parked_dominant=())
    s = splits.choose_split(summ, mat, cfg)
    assert s["constraints"]["night_in_both"]["feasible"] is False
    assert s["constraints"]["parked_dominant_in_test"]["feasible"] is False


def test_split_local_search_is_seeded(cfg):
    summ, mat = _pool(n=24, night=(0, 5, 9), parked_dominant=(2, 11))
    a, b = splits.choose_split(summ, mat, cfg), splits.choose_split(summ, mat, cfg)
    assert a["method"] == "seeded_local_search" and a == b and len(a["test"]) == round(0.4 * 24)
    other = json.loads(json.dumps(cfg))
    other["scenarios"]["seed"] += 1
    assert splits.choose_split(summ, mat, other)["method"] == "seeded_local_search"


def test_save_split_real_moves_old_manifest_and_synthetic_never_freezes(tmp_path, cfg):
    summ, mat = _pool()
    s = splits.choose_split(summ, mat, cfg)
    (tmp_path / "split_manifest.json").write_text(json.dumps({"dev": ["old"], "test": []}))
    path = splits.save_split(tmp_path, s, summ, mat, cfg, "real", "member1-2.0")
    assert path.name == "split_manifest.json" and (tmp_path / "split_manifest_v1.json").exists()
    assert json.loads((tmp_path / "split_manifest_v1.json").read_text())["dev"] == ["old"]
    assert splits.load_split(tmp_path)["version"] == "2"
    syn = tmp_path / "syn"
    syn.mkdir()
    path = splits.save_split(syn, s, summ, mat, cfg, "synthetic", "member1-2.0")
    assert path.name == "split_preview.json" and not (syn / "split_manifest.json").exists()
    with pytest.raises(provenance.ProvenanceError):
        splits.freeze_guard(syn / "split_manifest.json", "synthetic")


def test_leave_one_scene_out_uses_dev_only(cfg):
    split = {"dev": ["a", "b", "c"], "test": ["t"]}
    folds = list(cv_splits.leave_one_scene_out(split))
    assert [h for _, h in folds] == ["a", "b", "c"] and all("t" not in tr for tr, _ in folds)
    with pytest.raises(ValueError):
        cv_splits.assert_dev_only(["a", "t"], split)
    with pytest.raises(ValueError):
        list(cv_splits.leave_one_scene_out({"dev": ["a"], "test": ["t"]}))


# ---------------------------------------------------------------- unified tracking and coverage
def test_unified_objects_and_cross_camera_consistency(pipeline_out, cfg):
    recs = tracking.build_unified_objects(pipeline_out)
    assert recs and all("per_camera" in r and "cameras_seeing" in r for r in recs)
    multi = [r for r in recs if len(r["per_camera"]) == 6]
    assert multi
    rows = tracking.cross_camera_disagreement(recs, cfg["ground_truth"]["tracking_max_range_m"])
    assert rows and max(r["max_disagreement_m"] for r in rows) < cfg["ground_truth"]["tracking_tolerance_m"]
    bad = json.loads(json.dumps(multi[0]))
    first_cam = next(iter(bad["per_camera"]))
    bad["per_camera"][first_cam]["pos_xy"][0] += 1.0
    assert tracking.cross_camera_disagreement([bad], 1000.0)[0]["max_disagreement_m"] > 0.9


CAMERA_OFFSETS_US = {"CAM_FRONT": 0, "CAM_FRONT_LEFT": 11_000, "CAM_FRONT_RIGHT": 23_000,
                     "CAM_BACK": 37_000, "CAM_BACK_LEFT": 41_000, "CAM_BACK_RIGHT": 52_000}


@pytest.mark.parametrize("yaw_rate", [0.0, 0.3])
def test_cross_camera_consistency_with_unsynchronised_cameras(tmp_path, cfg, yaw_rate):
    """Real cameras fire at slightly different times, so one fixed keyframe box is seen from ego frames
    that moved (and, in a curve, turned) between the cameras. The check must remove that ego motion."""
    import fake_nuscenes as fn
    from src.adapt_dataset import adapt_nuscenes
    from src.nuscenes_tables import NuScenesTables
    root = tmp_path / "nuscenes"
    fn.build(root, cam_offsets_us=CAMERA_OFFSETS_US, ego_yaw_rate=yaw_rate)
    out = tmp_path / "synthetic_runs" / "adapted"
    adapt_nuscenes(NuScenesTables(root), cfg, out, progress=False, provenance="synthetic")
    recs = tracking.build_unified_objects(out)
    multi = [r for r in recs if len(r["per_camera"]) == 6]
    assert multi
    raw = []
    for r in multi:
        pts = np.array([ob["pos_xy"] for ob in r["per_camera"].values()])
        raw.append(np.max(np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)))
    assert max(raw) > 0.3                      # the raw positions really do disagree (about speed x 52 ms)
    rows = tracking.cross_camera_disagreement(recs, cfg["ground_truth"]["tracking_max_range_m"])
    assert rows and max(r["max_disagreement_m"] for r in rows) < cfg["ground_truth"]["tracking_tolerance_m"]
    bad = json.loads(json.dumps(multi[0]))
    bad["per_camera"][next(iter(bad["per_camera"]))]["pos_xy"][0] += 1.0
    assert tracking.cross_camera_disagreement([bad], 1000.0)[0]["max_disagreement_m"] > 0.9


def test_handover_table_orders_cameras():
    recs = [{"scene": "s", "track_id": "t", "t_key_s": t, "cameras_seeing": c}
            for t, c in [(0.0, ["CAM_A"]), (0.5, ["CAM_A"]), (1.0, ["CAM_A", "CAM_B"]), (1.5, ["CAM_B"])]]
    h = tracking.handover_table(recs)
    assert list(h["cameras"]) == ["CAM_A", "CAM_A+CAM_B", "CAM_B"]
    assert list(h["handover_time_s"][:2]) == [1.0, 1.5] and np.isnan(h["handover_time_s"].iloc[-1])


def test_coverage_tables(pipeline_out):
    zc = pd.read_csv(pipeline_out / "tables" / "zone_coverage.csv")
    assert {"union_primary", "union_including_auxiliary", "CAM_FRONT"} <= set(zc["camera"])
    u = zc[(zc["scene"] == "scene-0001") & (zc["side"] == "left")].set_index("camera")["visible_fraction"]
    assert u["union_including_auxiliary"] >= u["union_primary"] >= u[["CAM_FRONT_LEFT", "CAM_BACK_LEFT"]].max() - 1e-9
    oc = pd.read_csv(pipeline_out / "tables" / "object_coverage.csv")
    assert {"visible_share", "truncated_share", "bottom_clipped_share", "range_bin"} <= set(oc.columns)
    assert (pipeline_out / "figures" / "uncovered_zone_regions.png").exists()
    assert (pipeline_out / "tables" / "track_camera_handover.csv").exists()
    assert (pipeline_out / "unified_objects.jsonl").exists()


# ---------------------------------------------------------------- validation catches violations
def _corrupt(pipeline_out, tmp_path, mutate):
    copy = tmp_path / "synthetic_runs" / "c"
    shutil.copytree(pipeline_out, copy)
    path = copy / "frames" / "scene-0001" / "CAM_BACK_LEFT.jsonl"
    lines = [json.loads(l) for l in open(path)]
    mutate(lines)
    open(path, "w").write("\n".join(json.dumps(r) for r in lines) + "\n")
    return copy


@pytest.mark.parametrize("name,mutate", [
    ("parked above MONITOR", lambda L: [o.update(motion_state="parked", warning_state="CRITICAL")
                                        for r in L for o in r["gt_objects"][:1]]),
    ("TTC reason inconsistent", lambda L: [o.update(risk_ttc_sec=1.0, ttc_na_reason="diverging")
                                           for r in L for o in r["gt_objects"][:1]]),
    ("TTC on body overlap", lambda L: [o.update(overlaps_truck_body=True, risk_ttc_sec=2.0, ttc_na_reason=None)
                                       for r in L for o in r["gt_objects"][:1]]),
    ("invalid motion state", lambda L: [o.update(motion_state="flying") for r in L for o in r["gt_objects"][:1]]),
    ("position disagreement", lambda L: [o["pos_xy"].__setitem__(0, o["pos_xy"][0] + 2.0)
                                          for r in L if r["is_keyframe"] for o in r["gt_objects"]]),
])
def test_validation_detects_violations(pipeline_out, fake_root, cfg, tmp_path, name, mutate):
    copy = _corrupt(pipeline_out, tmp_path, mutate)
    report = validate_outputs(copy, fake_root, cfg, n_image_checks=5)
    assert not report["all_passed"], name


def test_validation_flags_flipped_test_records(pipeline_out, fake_root, cfg, tmp_path):
    from src import flip_augment as fa
    copy = tmp_path / "synthetic_runs" / "f"
    shutil.copytree(pipeline_out, copy)
    fa.write_flipped_dataset(copy)
    assert validate_outputs(copy, fake_root, cfg, n_image_checks=5)["all_passed"]
    man = read_json(copy / "flipped" / "manifest.json")
    scene, cams = next(iter(man["files"].items()))
    p = copy / "flipped" / next(iter(cams.values()))
    lines = [json.loads(l) for l in open(p)]
    lines[0]["split"] = "test"
    open(p, "w").write("\n".join(json.dumps(r) for r in lines) + "\n")
    assert not validate_outputs(copy, fake_root, cfg, n_image_checks=5)["all_passed"]


# ---------------------------------------------------------------- archive and experiment
def test_archive_moves_v1_outputs_and_pipeline_refuses_to_overwrite(tmp_path, tables, cfg):
    from src import archive
    from src.paths import get_paths
    import os
    os.environ["CV2_PROJECT_ROOT"] = str(tmp_path / "proj")
    try:
        paths = get_paths()
    finally:
        del os.environ["CV2_PROJECT_ROOT"]
    (paths.adapted_nuscenes / "manifest.json").write_text(json.dumps({"code_version": "member1-1.0"}))
    (paths.member1_outputs / "tables" / "old.csv").write_text("a\n1\n")
    moved = archive.archive_v1_outputs(paths)
    assert moved and all((m / "ARCHIVE_STATUS.json").exists() for m in moved)
    status = json.loads((moved[0] / "ARCHIVE_STATUS.json").read_text())
    assert status["status"] == "preliminary (superseded)"
    assert (paths.root / "archive_v1" / "outputs_member1" / "tables" / "old.csv").exists()
    assert not archive.is_v1_output(paths.adapted_nuscenes)
    assert archive.archive_v1_outputs(paths) == []                 # idempotent


def test_run_adaptation_refuses_v1_folders(tables, cfg, synth_dir):
    from src.archive import ArchiveRequiredError
    from src.pipeline import run_adaptation
    out = synth_dir / "v1folder"
    out.mkdir()
    (out / "manifest.json").write_text(json.dumps({"code_version": "member1-1.0"}))
    with pytest.raises(ArchiveRequiredError):
        run_adaptation(tables, cfg, out, force=True, progress=False)


def test_baseline_experiment_end_to_end(pipeline_out, fake_root, cfg, tmp_path):
    from src.baseline_keypoints import run_baseline_experiment
    out = tmp_path / "synthetic_runs" / "baseline"
    res = run_baseline_experiment(pipeline_out, fake_root, cfg, out, "synthetic", progress=False,
                                  config_dir=tmp_path)
    assert (out / "baseline_by_split.csv").exists() and (out / "baseline_tuning.synthetic.json").exists()
    assert not (tmp_path / "baseline_thresholds.yaml").exists()
    verdict = json.loads((out / "baseline_vs_references.json").read_text())
    assert verdict["preliminary"] is True and verdict["provenance"] == "synthetic"
    assert set(res["by_split"]["predictor"]) >= {"keypoint_baseline", "always_positive", "always_negative",
                                                 "ego_moving_only", "geometry_oracle"}
