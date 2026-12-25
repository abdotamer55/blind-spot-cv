"""Recompute the geometry-oracle predictor of a finished baseline run and re-evaluate (no images, no re-tuning).

    python scripts/refresh_geometry_oracle.py [--adapted DIR] [--baseline-dir DIR]

Needs baseline_frames.csv and baseline_tuning.json from scripts/run_baseline.py. The keypoint results and the
frozen thresholds stay as they are; the previous tables are copied once into <baseline-dir>/before_geometry_fix/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baseline_keypoints import refresh_geometry_outputs   # noqa: E402
from src.config import load_config                            # noqa: E402
from src.paths import get_paths                               # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapted", type=Path, default=None)
    ap.add_argument("--baseline-dir", type=Path, default=None)
    args = ap.parse_args()
    paths = get_paths()
    res = refresh_geometry_outputs(args.adapted or paths.adapted_nuscenes,
                                   args.baseline_dir or paths.outputs / "baseline", load_config())
    print("frozen thresholds:", res["thresholds"])
    t = res["by_split"]
    cols = ["split", "label", "predictor", "positives_gt", "TP", "FP", "FN", "precision", "recall", "f1", "flag_rate"]
    print(t[(t["predictor"].isin(["geometry_oracle", "keypoint_baseline"]))][cols].round(3).to_string(index=False))
    for v in res["verdicts"]:
        print(v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
