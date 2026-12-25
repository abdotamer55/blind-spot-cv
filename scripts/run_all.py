"""Run the whole project on real data: Task 1 (+ noise model) -> Task 3 -> Task 4 -> app outputs.

    python scripts/run_all.py --shared <project folder> --raw <nuScenes mini folder>

<project folder> is where the adapted data and Task 3 results are written. An existing
data/adapted/nuscenes_mini is reused. Trained weights in weights/yolov8n_seg_dev.pt are reused.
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
    adapted = shared / "data/adapted/nuscenes_mini"
    env = dict(os.environ, CV2_PROJECT_ROOT=str(shared), NUSCENES_DATAROOT=str(raw))

    if not (adapted / "manifest.json").exists():
        run("scripts/adapt_nuscenes.py", env=env)
    # Task 3 needs Task 1's measurement-noise model, which the oracle experiment writes.
    if not (adapted / "measurement_noise_model.json").exists():
        run("scripts/run_oracle_experiment.py", "--adapted", adapted, env=env)
    if not (REPO / "weights/yolov8n_seg_dev.pt").exists():
        run("scripts/train_detector.py", "--shared", shared, "--raw", raw,
            "--work", args.work.resolve(), "--epochs", args.epochs)
    for split in ("dev", "test"):
        run("scripts/evaluate_baselines.py", "--shared", shared, "--raw", raw, "--split", split)

    tracks = shared / "member3_detection_tracking/outputs"
    work = shared / "task4_outputs"
    number = 1
    while work.exists():                      # earlier results are never overwritten
        number += 1
        work = shared / ("task4_outputs_%d" % number)
    run("scripts/run_task4.py", tracks, adapted, work)
    run("scripts/convert_outputs.py", work, "outputs")
    print("\nDone. Open the app with:  streamlit run app/app.py")
    print("So that pages 1-3 find the data, set these first:")
    print("  CV2_ADAPTED_DIR=%s" % adapted)
    print("  NUSCENES_DATAROOT=%s" % raw)
    print("  CV2_MEMBER3_OUT=%s" % tracks)


if __name__ == "__main__":
    main()
