"""Task 3 tables that the computer_vision notebook produced in its own cells.

    python scripts/task3_reports.py detector --project <folder> --raw <nuScenes> --weights <pt>
    python scripts/task3_reports.py baseline --project <folder> --tracks <folder with tracks.json>

detector: precision and recall before and after fine-tuning, and inference time per image.
baseline: full pipeline against Member 1's keypoint baseline on the same keyframes (A4).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import detector_finetune as ft                     # noqa: E402
from src import warning_model as wm                         # noqa: E402
from src.adapt_dataset import read_json                     # noqa: E402
from src.splits import load_split                           # noqa: E402

VAL_SCENE = "scene-0553"                                    # dev scene kept out of training


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["detector", "baseline"])
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--tracks", type=Path)
    args = ap.parse_args()
    adapted = args.project / "data/adapted/nuscenes_mini"
    split = load_split(adapted)

    if args.part == "detector":
        import torch
        cameras = read_json(adapted / "manifest.json")["cameras"]
        out = args.project / "outputs/ablations"
        out.mkdir(parents=True, exist_ok=True)
        for tag, weights in [("coco_uncustomised", "yolov8n-seg.pt"), ("finetuned", args.weights)]:
            for part, scenes in [("val", [VAL_SCENE]), ("dev", split["dev"]), ("test", split["test"])]:
                table = ft.evaluate_detector(weights, adapted, args.raw, scenes, cameras, out, "%s_%s" % (tag, part))
                print(table["summary"].to_string(index=False))
        sample = [args.raw / f["image_path"] for f in ft.keyframes(adapted, split["dev"][0], cameras[0])[:20]]
        timing = ft.time_inference(args.weights, sample, ["cpu"] + ([0] if torch.cuda.is_available() else []))
        timing.to_csv(out / "inference_time.csv", index=False)
        print(timing.to_string(index=False))
    else:
        records, _ = wm.load_records(args.tracks, adapted)
        frames_csv = args.project / "outputs/baseline/baseline_frames.csv"
        for part in ["dev", "test"]:
            chosen = {k: v for k, v in records.items() if k[0] in split[part]}
            table = ft.compare_with_keypoint_baseline(frames_csv, chosen,
                                                      args.tracks / "ablations" / ("a4_vs_keypoint_%s.csv" % part))
            print(part)
            print(table.to_string(index=False))


if __name__ == "__main__":
    main()
