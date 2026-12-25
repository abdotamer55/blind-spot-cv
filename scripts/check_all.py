"""One command that checks everything:  python scripts/check_all.py

1. the full unit and integration test suite,
2. an end-to-end run on the synthetic fixture (all outputs below synthetic_runs/check_all,
   provenance 'synthetic'): adaptation, scenario table, split preview, oracle calibration,
   tracking tables, flips, Virtual KITTI 2 conversion and validation,
3. validation of the real outputs when they exist in the project folder.

Exit code 0 means every step passed. Nothing from the fixture run is ever frozen or mixed with real outputs.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src import adapt_vkitti2 as vk                           # noqa: E402
from src.adapt_dataset import read_json                        # noqa: E402
from src.config import load_config                             # noqa: E402
from src.flip_augment import write_flipped_dataset             # noqa: E402
from src.notebook_support import ensure_dev_requirements      # noqa: E402
from src.nuscenes_tables import NuScenesTables                 # noqa: E402
from src.paths import get_paths                                # noqa: E402
from src.pipeline import run_adaptation                        # noqa: E402
from src.validation import print_report, validate_outputs      # noqa: E402


def step_tests() -> bool:
    return subprocess.call([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=ROOT) == 0


def step_fixture_run() -> bool:
    import fake_nuscenes
    cfg = load_config(include_generated=False)
    base = Path(tempfile.mkdtemp(prefix="check_all_")) / "synthetic_runs" / "check_all"
    try:
        fake_nuscenes.build(base / "nuscenes")
        out = base / "adapted"
        run_adaptation(NuScenesTables(base / "nuscenes"), cfg, out, progress=False)
        write_flipped_dataset(out)
        report = validate_outputs(out, base / "nuscenes", cfg, n_image_checks=20)
        print_report(report)
        vcfg = dict(cfg, vkitti2=dict(cfg["vkitti2"], frame_rate_hz=10, image_size=[1242, 375]))
        vk.adapt_vkitti2(vk.make_synthetic_vkitti2(base / "vkitti2"), vcfg, base / "vkitti2_adapted")
        return bool(report["all_passed"])
    finally:
        shutil.rmtree(base.parent, ignore_errors=True)


def step_real_outputs(skip_images: bool = False, extract_dataset: bool = False) -> bool:
    paths = get_paths(make_dirs=False)
    manifest = paths.adapted_nuscenes / "manifest.json"
    if not manifest.exists() or read_json(manifest).get("provenance") != "real":
        print("No real outputs found in %s: skipped (run notebook 01 or scripts/adapt_nuscenes.py first)"
              % paths.adapted_nuscenes)
        return True
    cfg = load_config()
    if extract_dataset and not skip_images:
        from src.nuscenes_download import ensure_dataset
        ensure_dataset(cfg, paths)
    report = validate_outputs(paths.adapted_nuscenes, paths.nuscenes_root, cfg, check_images=not skip_images)
    print_report(report)
    return bool(report["all_passed"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-images", action="store_true",
                    help="leave out the check that sampled image files exist (dataset archive not extracted)")
    ap.add_argument("--extract-dataset", action="store_true",
                    help="extract the dataset archive (from Drive if stored there) before the image check")
    args = ap.parse_args()
    ensure_dev_requirements()
    results = {}
    for name, fn in (("tests", step_tests), ("synthetic end-to-end run", step_fixture_run),
                     ("real outputs", lambda: step_real_outputs(args.skip_images, args.extract_dataset))):
        print("\n=== %s ===" % name)
        results[name] = fn()
    print("\n" + "\n".join("%-28s %s" % (k, "PASS" if v else "FAIL") for k, v in results.items()))
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
