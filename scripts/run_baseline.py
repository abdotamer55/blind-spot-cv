"""Keypoint baseline v2: tune on dev, evaluate on dev and test, write tables and the false-positive gallery.

    python scripts/run_baseline.py [--frame-step 2]

Thresholds are frozen into configs/baseline_thresholds.yaml from real data only.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.adapt_dataset import read_json                    # noqa: E402
from src.baseline_keypoints import run_baseline_experiment   # noqa: E402
from src.config import load_config                          # noqa: E402
from src.paths import get_paths                             # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frame-step", type=int, default=1)
    ap.add_argument("--adapted", type=Path, default=None)
    args = ap.parse_args()
    paths = get_paths()
    adapted = args.adapted or paths.adapted_nuscenes
    prov = read_json(adapted / "manifest.json")["provenance"]
    res = run_baseline_experiment(adapted, paths.nuscenes_root, load_config(), paths.outputs / "baseline", prov,
                                  frame_step=args.frame_step)
    print(res["by_split"][res["by_split"]["label"] == "gt_moving"].to_string(index=False))
    for v in res["verdicts"]:
        print(v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
