"""Run the whole project on real data: Task 1 (+ noise model) -> Task 3 -> Task 4 -> app outputs.

    python scripts/run_all.py --shared <project folder> --raw <nuScenes mini folder>

<project folder> is where the adapted data and Task 3 results are written; it must not be the
repository folder itself. An existing data/adapted/nuscenes_mini is reused. The fine-tuned weights
models/yolov8n_seg_truck.pt are reused; training only runs when that file is missing.
Earlier results in <repo>/outputs are moved to outputs/previous_<n>, not deleted.
The fixture demo in scripts/run_pipeline.py is separate and unchanged.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(*args, env=None):
    print("\n>>>", " ".join(str(a) for a in args), flush=True)
    subprocess.check_call([sys.executable, *map(str, args)], cwd=REPO, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shared", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("yolo_work"), help="training folder, replaced on training")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    shared, raw = args.shared.resolve(), args.raw.resolve()
    if shared == REPO:
        raise SystemExit("--shared must be a different folder from the repository, e.g. outputs/run")
    adapted = shared / "data/adapted/nuscenes_mini"
    weights = REPO / "models/yolov8n_seg_truck.pt"
    env = dict(os.environ, CV2_PROJECT_ROOT=str(shared), NUSCENES_DATAROOT=str(raw))

    if not (adapted / "manifest.json").exists():
        run("scripts/adapt_nuscenes.py", env=env)
    # Task 3 needs Task 1's measurement-noise model, which the oracle experiment writes.
    if not (adapted / "measurement_noise_model.json").exists():
        run("scripts/run_oracle_experiment.py", "--adapted", adapted, env=env)
    if not weights.exists():
        run("scripts/train_detector.py", "--adapted", adapted, "--raw", raw, "--out", weights,
            "--work", args.work.resolve(), "--epochs", args.epochs)

    run("scripts/task3_reports.py", "detector", "--project", shared, "--raw", raw, "--weights", weights)
    run("scripts/evaluate_baselines.py", "--project", shared, "--raw", raw, "--weights", weights)
    run("scripts/run_baseline.py", "--adapted", adapted, env=env)      # A4 needs its frame table

    work = shared / "task4_outputs"
    number = 1
    while work.exists():                      # earlier results are never overwritten
        number += 1
        work = shared / ("task4_outputs_%d" % number)
    run("scripts/run_task4.py", shared / "outputs", adapted, work)
    run("scripts/task3_reports.py", "baseline", "--project", shared, "--tracks", work)
    keep_previous(REPO / "outputs")
    run("scripts/convert_outputs.py", work, "outputs")
    print("\nDone. Open the app with:  streamlit run app/app.py")
    print("So that pages 1 and 2 find the data, set these first:")
    print("  CV2_ADAPTED_DIR=%s" % adapted)
    print("  NUSCENES_DATAROOT=%s" % raw)


def keep_previous(outputs):
    """Move an earlier converted result aside, so that old tables are not shown next to new ones."""
    if not (outputs / "index.json").exists():
        return
    number = 1
    while (outputs / ("previous_%d" % number)).exists():
        number += 1
    target = outputs / ("previous_%d" % number)
    target.mkdir()
    for path in [outputs / "ablations", outputs / "metrics.csv", outputs / "index.json",
                 *outputs.glob("scene-*")]:
        if path.exists():
            path.rename(target / path.name)


if __name__ == "__main__":
    main()
