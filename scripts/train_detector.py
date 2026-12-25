"""Fine-tune YOLOv8n-seg on the dev scenes (computer_vision's Task 3, the notebook's training cell).

    python scripts/train_detector.py --adapted <data/adapted/nuscenes_mini> --raw <nuScenes> --out <pt>

Only needed when models/yolov8n_seg_truck.pt is missing. Needs a GPU.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import detector_finetune as ft                     # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapted", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("yolo_work"), help="replaced on every run")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()
    data_yaml = ft.export_yolo_dataset(args.adapted, args.raw, args.work.resolve() / "yolo_dev", "scene-0553")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ft.train_detector(data_yaml, args.out.resolve(), epochs=args.epochs, imgsz=960, batch=8, freeze=10)


if __name__ == "__main__":
    main()
