"""Tests of Member 3 and Member 4, and of the handover to the web app (no detector needed)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src import detector_tracker as dt
from src import warning_model as wm
from src.zones import build_zones, truck_body_polygon


def target(cfg, pos, vel, state="moving", tid=1):
    return dt.make_target(tid, "car", pos, vel, [1.9, 4.5, 1.5], 0.0, False, state,
                          build_zones(cfg), truck_body_polygon(cfg), cfg["ground_truth"]).to_dict()


def test_kalman_recovers_a_constant_velocity():
    rng, kf = np.random.default_rng(0), dt.KalmanFilter2D(0.0, 3.0, 0.3, accel_std=0.1)
    for i in range(1, 40):
        kf.predict(0.5)
        kf.update(2.0 * 0.5 * i + rng.normal(0, 0.3), 3.0 + rng.normal(0, 0.3), 0.3)
    assert kf.s[2] == pytest.approx(2.0, abs=0.2) and kf.s[3] == pytest.approx(0.0, abs=0.2)


def test_tracker_confirms_after_two_hits_and_keeps_the_id():
    tracker = dt.BEVTracker()
    assert tracker.step(0.0, [(0.0, 3.0, 0.5)]) == [None]
    first = tracker.step(0.5, [(0.2, 3.0, 0.5)])[0]
    second = tracker.step(1.0, [(0.4, 3.0, 0.5)])[0]
    assert first[0] == second[0] == 1


def test_motion_state():
    still = [(0.5 * i, (5.0 + (-1) ** i * 0.6, 3.0)) for i in range(5)]      # detector noise only
    driving = [(0.5 * i, (6.0 * 0.5 * i, 3.0)) for i in range(5)]
    assert dt.motion_state(still[:1]) == "unknown"
    assert dt.motion_state(still) == "stopped"
    assert dt.motion_state(driving) == "moving"


def test_bytetrack_ids_are_given_once():
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_baselines.py"
    spec = importlib.util.spec_from_file_location("evaluate_baselines", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    boxes = SimpleNamespace(xyxy=torch.tensor([[0.0, 0.0, 10.0, 10.0]]), id=torch.tensor([7]))
    model = SimpleNamespace(track=lambda *a, **k: [SimpleNamespace(boxes=boxes)])
    dets = [SimpleNamespace(bbox_xyxy=(0, 0, 10, 9)), SimpleNamespace(bbox_xyxy=(0, 0, 10, 10))]
    assert module.byte_ids(model, "x.jpg", dets) == [None, 7]


def test_task3_target_is_readable_by_task4(cfg):
    summary = wm.frame_summary([target(cfg, [-2.0, 3.0], [0.0, -1.0])], build_zones(cfg), cfg["ground_truth"])
    assert summary["raw"] == "CRITICAL" and summary["active_zones"]


def test_ttc_is_clamped_and_none_when_diverging():
    assert wm.ttc(2.0, 1.0) == 2.0
    assert wm.ttc(0.01, 1.0) == 0.5 and wm.ttc(50.0, 1.0) == 10.0
    assert wm.ttc(2.0, -1.0) is None and wm.ttc(None, 1.0) is None


def test_frame_summary_states(cfg):
    zones, gcfg = build_zones(cfg), cfg["ground_truth"]
    assert wm.frame_summary([], zones, gcfg)["raw"] == "CLEAR"
    assert wm.frame_summary([target(cfg, [-2.0, 3.0], [0.0, 0.0], "stopped")], zones, gcfg)["raw"] == "WARNING"
    assert wm.frame_summary([target(cfg, [-2.0, 3.0], [0.0, -1.0])], zones, gcfg)["raw"] == "CRITICAL"
    assert wm.frame_summary([target(cfg, [-2.0, 3.0], [0.0, 0.0], "parked")], zones, gcfg)["raw"] == "MONITOR"


def test_dwell_ignores_one_frame_glitches():
    states = ["CLEAR", "WARNING", "CLEAR", "WARNING", "WARNING", "CLEAR", "CLEAR"]
    assert wm.apply_dwell(states, 2, 2) == ["CLEAR"] * 4 + ["WARNING", "WARNING", "CLEAR"]
    assert wm.apply_dwell(states, 1, 1) == states


def test_markov_follows_the_observations():
    gt = [["CLEAR"] * 5 + ["WARNING"] * 5]
    pairs = [("a", "CLEAR")] * 5 + [("b", "WARNING")] * 5
    model = wm.MarkovWarning().fit(gt, pairs)
    assert np.allclose(model.A.sum(axis=1), 1.0)
    states = [int(np.argmax(b)) for b in model.filter(["a", "a", "b", "b"])]
    assert states == [0, 0, 2, 2]


def test_metrics_of_a_perfect_and_a_silent_model():
    seq = [{"time_s": 0.5 * i, "gt_state": s, "state": s, "none": "CLEAR"}
           for i, s in enumerate(["CLEAR", "WARNING", "WARNING", "CLEAR"])]
    good, silent = wm.warning_metrics([seq], "state"), wm.warning_metrics([seq], "none")
    assert good["accuracy"] == 1.0 and good["latency_frames"] == 0 and good["false_alarms_per_min"] == 0
    assert silent["missed_events"] == 1


def test_converted_results_open_in_the_app(cfg, tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    from src import app_io
    root = Path(__file__).resolve().parents[1]
    source, dest = tmp_path / "old", tmp_path / "new"
    folder = source / "scene-0001" / "CAM_BACK_LEFT"
    folder.mkdir(parents=True)
    records = [{"frame_id": "f%d" % i, "time_s": 0.5 * i, "targets": [target(cfg, [-2.0, 3.0], [0.0, -1.0])]}
               for i in range(2)]
    rows = [{"frame_id": r["frame_id"], "time_s": r["time_s"], "state": "CRITICAL", "fsm_state": "CRITICAL",
             "gt_state": "WARNING", "min_ttc_sec": 1.5, "active_zones": ["left"]} for r in records]
    (folder / "tracks.json").write_text(json.dumps(records))
    (folder / "warnings.json").write_text(json.dumps(rows))
    subprocess.check_call([sys.executable, "scripts/convert_outputs.py", str(source), str(dest)], cwd=root)
    tracks = app_io.load_json(str(dest / "scene-0001" / "CAM_BACK_LEFT" / "tracks.json"))
    warnings = app_io.load_json(str(dest / "scene-0001" / "CAM_BACK_LEFT" / "warnings.json"))
    frames = app_io.frame_states(tracks, warnings)
    assert len(frames) == 2 and frames[0]["warning_state"] == "CRITICAL"
    assert app_io.scene_state(str(dest), "scene-0001", "CAM_BACK_LEFT", 1) is not None
    monkeypatch.setattr(app_io, "DEFAULT_OUTPUTS", dest)
    for page in ("4_Warning_Evaluation.py", "5_Scene_3D.py"):
        at = AppTest.from_file(str(root / "app" / "pages" / page), default_timeout=60).run()
        assert not at.exception, at.exception
        assert not at.warning, [w.value for w in at.warning]
