import io
import shutil
import tarfile
from pathlib import Path

import pandas as pd
import pytest

from src import nuscenes_inventory as inv
from src.nuscenes_tables import NuScenesTables
from src.validation import validate_outputs


def _make_tgz(root: Path, dest: Path, extra_junk: int = 3) -> Path:
    with tarfile.open(dest, "w:gz") as tar:
        for i in range(extra_junk):                         # unrelated members that must be skipped
            data = b"x" * 1000
            info = tarfile.TarInfo("samples/LIDAR_TOP/junk%d.bin" % i)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for p in sorted(root.rglob("*.jpg")):
            tar.add(p, arcname="./" + str(p.relative_to(root)))
    return dest


def test_required_urls_are_validated(cfg):
    import json
    cfg = json.loads(json.dumps(cfg))
    cfg["trainval"]["metadata_url"], cfg["trainval"]["blob_urls"] = None, []
    with pytest.raises(inv.ConfigurationError, match="metadata_url"):
        inv.require_trainval_config(cfg, need_metadata=True)
    with pytest.raises(inv.ConfigurationError, match="blob_urls"):
        inv.require_trainval_config(cfg, need_blobs=True)
    good = {"trainval": {"metadata_url": "https://example.org/meta.tgz", "blob_urls": ["https://example.org/b.tgz"]}}
    inv.require_trainval_config(good, True, True)


def test_greedy_selection_fills_gaps_not_just_counts():
    cats = ["lateral_passing", "rear_approaching", "cut_in", "parked_in_zone", "stopped_in_zone", "night", "rain"]
    rows = [{"scene": "big", **{c: 0 for c in cats}, "lateral_passing": 40},
            {"scene": "rare", **{c: 0 for c in cats}, "cut_in": 2, "rain": 3},
            {"scene": "dup", **{c: 0 for c in cats}, "lateral_passing": 39},
            {"scene": "empty", **{c: 0 for c in cats}}]
    m = pd.DataFrame(rows)
    chosen = inv.select_scenes(m, n_scenes=3, target=30)
    assert chosen[0] == "big" and "rare" in chosen[:2] and "empty" not in chosen
    assert chosen == inv.select_scenes(m, n_scenes=3, target=30)               # deterministic
    assert inv.select_scenes(m, n_scenes=1, target=30) == ["big"]


def test_stream_extract_is_selective_resumable_and_limited(tables, fake_root, cfg, tmp_path):
    tgz = _make_tgz(fake_root, tmp_path / "blobs.tgz")
    wanted = inv.needed_files(tables, ["scene-0001"], cfg)
    assert wanted and all(w.startswith(("samples/", "sweeps/")) for w in wanted)
    target = tmp_path / "partial"
    res = inv.stream_extract(str(tgz), wanted, target)
    assert res["remaining"] == 0 and res["extracted"] == len(wanted)
    assert {p.relative_to(target).as_posix() for p in target.rglob("*.jpg")} == wanted
    assert not list(target.rglob("*.bin"))
    again = inv.stream_extract(str(tgz), wanted, target)                      # resume: nothing left to do
    assert again["extracted"] == 0 and again["stopped"] == "all_found"
    # an interrupted run: remove a few files, the next call restores exactly those
    for p in sorted(target.rglob("*.jpg"))[:4]:
        p.unlink()
    assert inv.stream_extract(str(tgz), wanted, target)["extracted"] == 4
    limited = inv.stream_extract(str(tgz), inv.needed_files(tables, ["scene-0002"], cfg), tmp_path / "limited", max_gb=1e-9)
    assert limited["stopped"] == "max_gb" and limited["remaining"] > 0


def test_inventory_marks_complete_scenes_and_validation_uses_them(pipeline_out, tables, fake_root, cfg, tmp_path):
    partial = tmp_path / "partial"
    wanted1 = inv.needed_files(tables, ["scene-0001"], cfg)
    for rel in wanted1:
        (partial / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(fake_root / rel, partial / rel)
    partial_tables = NuScenesTables(fake_root)             # metadata for both scenes, images for scene-0001 only
    result = inv.build_inventory(partial_tables, partial, ["scene-0001", "scene-0002"], cfg)
    assert result["complete_scenes"] == ["scene-0001"]
    assert result["scenes"]["scene-0002"]["complete"] is False
    path = inv.write_inventory(tmp_path / "inv" / inv.INVENTORY_NAME, result)
    assert inv.load_complete_scenes(path.parent) == ["scene-0001"]
    assert inv.load_complete_scenes(tmp_path) is None
    full = validate_outputs(pipeline_out, partial, cfg, n_image_checks=30, complete_scenes=["scene-0001"])
    assert full["all_passed"], [c for c in full["checks"] if not c["passed"]]
    strict = validate_outputs(pipeline_out, partial, cfg, n_image_checks=60)
    assert not strict["all_passed"]                         # scene-0002 images are missing on disk


def test_adaptation_runs_with_metadata_only(fake_root, cfg, synth_dir, tmp_path):
    """The adaptation reads tables only, so scenes without any local image still adapt."""
    meta = tmp_path / "meta_only"
    shutil.copytree(fake_root / "v1.0-mini", meta / "v1.0-mini")
    (meta / "SYNTHETIC_FIXTURE.json").write_text("{}")
    from src.pipeline import run_adaptation
    summary = run_adaptation(NuScenesTables(meta), cfg, synth_dir / "meta", include_sweeps=False,
                             with_oracle=False, progress=False)
    assert len(summary) == 2
