"""Command-line version of the first notebook.

Downloads nuScenes mini (if needed), adapts it to the virtual truck frame, freezes the
dev/test split and validates the outputs.

Usage:  python scripts/adapt_nuscenes.py [--force] [--no-sweeps]
Environment variables CV2_PROJECT_ROOT and NUSCENES_DATAROOT override the default folders.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.adapt_dataset import write_json                       # noqa: E402
from src.archive import archive_v1_outputs                      # noqa: E402
from src.config import load_config                              # noqa: E402
from src.nuscenes_download import ensure_dataset               # noqa: E402
from src.nuscenes_tables import NuScenesTables                 # noqa: E402
from src.paths import get_paths                                 # noqa: E402
from src.pipeline import describe_outputs, run_adaptation       # noqa: E402
from src.validation import print_report, validate_outputs       # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="recompute even if outputs exist")
    ap.add_argument("--no-sweeps", action="store_true", help="export keyframes only")
    args = ap.parse_args()

    paths = get_paths()
    for moved in archive_v1_outputs(paths):
        print("Archived v1 outputs to", moved)
    cfg = load_config()
    root = ensure_dataset(cfg, paths)
    tables = NuScenesTables(root, cfg["dataset"]["version"])
    summary = run_adaptation(tables, cfg, paths.adapted_nuscenes, force=args.force,
                             include_sweeps=False if args.no_sweeps else None)
    print(summary.drop(columns=["description", "provenance"], errors="ignore").to_string(index=False))
    report = validate_outputs(paths.adapted_nuscenes, root, cfg)
    print_report(report)
    write_json(paths.member1_outputs / "logs" / "validation_report.json", report)
    print(describe_outputs(paths.adapted_nuscenes, max_depth=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
