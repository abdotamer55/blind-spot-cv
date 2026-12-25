import json

import pytest

from src.adapt_dataset import load_frames, read_json
from src.pipeline import run_adaptation
from src.provenance import ProvenanceError


def test_run_adaptation_writes_preview_split_and_reuses_it(tables, cfg, synth_dir):
    out = synth_dir / "out"
    summary = run_adaptation(tables, cfg, out, progress=False)
    assert set(summary["split"]) == {"dev", "test"}
    assert (out / "split_preview.json").exists()
    assert not (out / "split_manifest.json").exists()          # frozen manifests need real data
    frames = load_frames(out, "scene-0001", "CAM_FRONT_LEFT")
    assert all(f["split"] in ("dev", "test") for f in frames)
    first = read_json(out / "split_preview.json")
    assert first["provenance"] == "synthetic" and first["version"] == "2"
    run_adaptation(tables, cfg, out, force=True, progress=False)
    assert read_json(out / "split_preview.json") == first
    again = run_adaptation(tables, cfg, out, progress=False)
    assert list(again["scene"]) == list(summary["scene"])


def test_synthetic_data_outside_synthetic_runs_is_rejected(tables, cfg, tmp_path):
    with pytest.raises(ProvenanceError):
        run_adaptation(tables, cfg, tmp_path / "elsewhere", progress=False)


def test_mismatching_existing_split_is_rejected(tables, cfg, synth_dir):
    out = synth_dir / "out2"
    out.mkdir()
    (out / "split_preview.json").write_text(json.dumps(
        {"version": "2", "provenance": "synthetic", "dev": ["scene-9999"], "test": [], "fa_subset": []}))
    with pytest.raises(ValueError):
        run_adaptation(tables, cfg, out, progress=False)


def test_sweeps_can_be_disabled(tables, cfg, synth_dir):
    out = synth_dir / "out3"
    run_adaptation(tables, cfg, out, include_sweeps=False, progress=False, with_oracle=False)
    frames = load_frames(out, "scene-0001", "CAM_FRONT_LEFT")
    assert len(frames) == 5 and all(f["is_keyframe"] for f in frames)
