import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import fake_nuscenes as fn                              # noqa: E402
from src.adapt_dataset import adapt_nuscenes            # noqa: E402
from src.config import load_config                      # noqa: E402
from src.nuscenes_tables import NuScenesTables          # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    """Base configuration only: frozen values written by real runs must not change the tests."""
    return load_config(include_generated=False)


@pytest.fixture(scope="session")
def fake_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("fake_nusc") / "nuscenes"
    fn.build(root)
    return root


@pytest.fixture(scope="session")
def tables(fake_root):
    return NuScenesTables(fake_root)


@pytest.fixture(scope="session")
def adapted(fake_root, tables, cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("run") / "synthetic_runs" / "adapted"
    result = adapt_nuscenes(tables, cfg, out, progress=False, provenance="synthetic")
    return {"dir": out, "result": result}


@pytest.fixture
def synth_dir(tmp_path):
    """A fresh output folder below a 'synthetic_runs' directory, as required for synthetic data."""
    d = tmp_path / "synthetic_runs"
    d.mkdir()
    return d


@pytest.fixture(scope="session")
def pipeline_out(tables, cfg, tmp_path_factory):
    """Complete pipeline run (adaptation, scenarios, split, oracle, tracking tables) on the fixture."""
    from src.pipeline import run_adaptation
    out = tmp_path_factory.mktemp("run") / "synthetic_runs" / "full"
    run_adaptation(tables, cfg, out, progress=False)
    return out
