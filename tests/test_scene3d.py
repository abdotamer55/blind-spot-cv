"""Unit tests for the 3D scene (Member 5). No Open3D, no display and no dataset needed."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import scene_3d_open3d as scene3d  # noqa: E402


def frame_state(**overrides):
    state = {
        "frame_id": "test_frame",
        "time_s": 1.5,
        "warning_state": "WARNING",
        "ego_speed_mps": 4.0,
        "provenance": "fixture",
        "targets": [
            {"track_id": 1, "label": "car", "pos_xy": [-2.0, 3.0], "size_wlh": [1.9, 4.5, 1.6],
             "yaw": 0.1, "warning_state": "WARNING", "zone": "left", "risk_ttc_sec": 2.5,
             "motion_state": "moving"},
            {"track_id": 2, "label": "truck", "pos_xy": [6.0, -3.2], "size_wlh": [2.5, 8.0, 3.4],
             "yaw": 0.0, "warning_state": "CLEAR", "zone": "none", "risk_ttc_sec": None,
             "motion_state": "parked"},
        ],
        "trails": {"1": [[-4.0, 3.0], [-2.0, 3.0]]},
    }
    state.update(overrides)
    return state


def test_truck_envelope_matches_the_blueprint():
    cfg = scene3d.load_scene_config()
    truck = scene3d.truck_envelope(cfg)
    assert truck["size_wlh"] == pytest.approx([2.55, 10.0, 3.8])
    assert truck["center_xyz"][0] == pytest.approx(3.5)   # body from -1.5 m to +8.5 m
    assert truck["center_xyz"][2] == pytest.approx(1.9)


def test_zone_polygons_come_from_the_config():
    cfg = scene3d.load_scene_config()
    left = scene3d.zone_polygon(cfg, "left")
    right = scene3d.zone_polygon(cfg, "right")
    assert len(left) == 4 and len(right) == 4
    assert min(p[0] for p in left) == pytest.approx(-6.0)
    assert max(p[0] for p in left) == pytest.approx(4.0)
    assert min(p[1] for p in left) > 0 and max(p[1] for p in right) < 0


def test_box_corners_are_a_box():
    corners = scene3d.box_corners([0.0, 0.0, 1.0], [2.0, 4.0, 2.0], 0.0)
    assert len(corners) == 8
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    zs = [c[2] for c in corners]
    assert max(xs) - min(xs) == pytest.approx(4.0)   # length along local x
    assert max(ys) - min(ys) == pytest.approx(2.0)   # width along local y
    assert max(zs) - min(zs) == pytest.approx(2.0)   # height along z


def test_build_scene_reads_targets_and_trails():
    scene = scene3d.build_scene(frame_state(), scene3d.load_scene_config())
    assert scene.frame_id == "test_frame"
    assert scene.warning_state == "WARNING"
    assert len(scene.targets) == 2
    assert scene.targets[0].state == "WARNING"
    assert scene.targets[0].color == scene3d.STATE_COLORS["WARNING"]
    assert scene.active_zones == ["left"]
    assert scene.trails["1"] == [[-4.0, 3.0], [-2.0, 3.0]]
    assert scene.targets[1].center_xyz[2] == pytest.approx(1.7)   # sits on the road


def test_build_scene_tolerates_an_empty_frame():
    scene = scene3d.build_scene({"frame_id": "empty"}, scene3d.load_scene_config())
    assert scene.targets == [] and scene.active_zones == []
    assert scene.summary()["n_targets"] == 0


def test_plotly_figure_has_the_expected_traces():
    pytest.importorskip("plotly")
    scene = scene3d.build_scene(frame_state(), scene3d.load_scene_config())
    figure = scene3d.plotly_figure(scene)
    kinds = [trace.type for trace in figure.data]
    assert kinds.count("mesh3d") >= 4
    assert "scatter3d" in kinds
    assert figure.layout.scene.xaxis.title.text.startswith("X forward")


def test_ply_export(tmp_path):
    scene = scene3d.build_scene(frame_state(), scene3d.load_scene_config())
    path = scene3d.export_ply(scene, tmp_path / "scene.ply")
    text = Path(path).read_text()
    assert text.startswith("ply\nformat ascii 1.0")
    assert "element vertex" in text and "element face" in text


def test_matplotlib_fallback_renders_a_png(tmp_path):
    pytest.importorskip("matplotlib")
    scene = scene3d.build_scene(frame_state(), scene3d.load_scene_config())
    path = scene3d.render_png(scene, tmp_path / "scene.png", width=320, height=200,
                              backend="matplotlib")
    assert Path(path).stat().st_size > 1000


def test_plotly_html_export_carries_the_animation(tmp_path):
    pytest.importorskip("plotly")
    cfg = scene3d.load_scene_config()
    scenes = [scene3d.build_scene(frame_state(time_s=t), cfg) for t in (0.0, 0.5, 1.0)]
    path = scene3d.export_plotly_html(scenes, tmp_path / "scene3d.html")
    html = Path(path).read_text()
    assert "plotly" in html.lower()
    assert "sliders" in html


def test_html_animation_updates_only_the_boxes_and_trails(tmp_path, monkeypatch):
    """The frames must not overwrite the zones or the ground grid."""
    import plotly.graph_objects as go
    cfg = scene3d.load_scene_config()
    scene = scene3d.build_scene({"time_s": 1.0, "warning_state": "CLEAR", "targets": []}, cfg)
    seen = {}
    monkeypatch.setattr(go.Figure, "write_html", lambda self, *a, **k: seen.setdefault("fig", self))
    scene3d.export_plotly_html([scene], tmp_path / "x.html")
    fig = seen["fig"]
    names = [fig.data[i].name for i in fig.frames[0].traces]
    assert names[0].startswith("targets") and names[1] == "trajectory trails"
