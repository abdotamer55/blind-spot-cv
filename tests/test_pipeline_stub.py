"""End-to-end test of the runner and of every page (Member 5).

The runner test proves the Day-4 checkpoint: one command writes every expected file of the
``outputs/`` layout from the frozen fixture. The page tests prove the other one: all five
pages open without an exception against those outputs.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_pipeline  # noqa: E402

PAGES = ["1_Data_Explorer.py", "2_Geometry_BEV.py", "3_Detection_Tracking.py",
         "4_Warning_Evaluation.py", "5_Scene_3D.py"]


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    """Run the pipeline once, without the video, into a temporary outputs folder."""
    out_dir = tmp_path_factory.mktemp("outputs")
    assert run_pipeline.main(["--frames", "3", "--out-dir", str(out_dir), "--no-video"]) == 0
    return out_dir


def test_runner_writes_every_expected_file(outputs):
    index = json.loads((outputs / "index.json").read_text())
    assert index["provenance"] == "fixture"
    assert index["runs"], "the runner must register its run in outputs/index.json"

    scene, camera = index["runs"][0]["scene"], index["runs"][0]["camera"]
    run_dir = outputs / scene / camera
    for name in ("tracks.json", "warnings.json", "scene3d.html", "scene3d_last_frame.ply"):
        assert (run_dir / name).exists(), name
    assert len(list((run_dir / "overlay_frames").glob("*.jpg"))) == 3
    assert len(list((run_dir / "bev").glob("*.png"))) == 3

    for name in ("metrics.csv", "README.md"):
        assert (outputs / name).exists(), name
    assert len(list((outputs / "ablations").glob("*.csv"))) == 6


def test_runner_outputs_follow_the_schema(outputs):
    from src.schemas import TrackedTarget, WarningDecision

    scene, camera = json.loads((outputs / "index.json").read_text())["runs"][0]["scene"], \
        json.loads((outputs / "index.json").read_text())["runs"][0]["camera"]
    tracks = json.loads((outputs / scene / camera / "tracks.json").read_text())
    warnings = json.loads((outputs / scene / camera / "warnings.json").read_text())
    assert tracks["provenance"] == "fixture"
    assert tracks["stub_stages"], "a stub run must say which stages are stubs"

    # Every record must fit the frozen dataclasses, which is what the other members code to.
    for frame in tracks["frames"]:
        for target in frame["targets"]:
            TrackedTarget(**target)
    for decision in warnings["frames"]:
        WarningDecision(**decision)
        assert decision["state"] in ("CLEAR", "MONITOR", "WARNING", "CRITICAL")


def test_metrics_and_ablations_are_headers_only(outputs):
    """A stub run must not pretend to have measured anything."""
    metrics = (outputs / "metrics.csv").read_text().strip().splitlines()
    assert len(metrics) == 1, "metrics.csv must stay header-only until the real modules land"
    assert metrics[0].startswith("scene,camera,split")
    assert "provenance" in metrics[0]


@pytest.mark.parametrize("page", PAGES)
def test_page_opens_without_an_error(page, outputs, monkeypatch):
    """Every page must run against real outputs and report no exception."""
    streamlit = pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CV2_OUTPUTS_DIR", str(outputs))
    app = AppTest.from_file(str(ROOT / "app" / "pages" / page), default_timeout=90).run()
    assert not app.exception, app.exception
    assert app.title, "each page sets a title"


def test_shell_opens_without_an_error(outputs, monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CV2_OUTPUTS_DIR", str(outputs))
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=90).run()
    assert not app.exception, app.exception


@pytest.mark.parametrize("page", PAGES + ["../app.py"])
def test_pages_explain_themselves_without_outputs(page, tmp_path, monkeypatch):
    """With an empty outputs folder a page must explain what to run, not crash."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("CV2_OUTPUTS_DIR", str(tmp_path / "nothing_here"))
    app = AppTest.from_file(str(ROOT / "app" / "pages" / page), default_timeout=90).run()
    assert not app.exception, app.exception
