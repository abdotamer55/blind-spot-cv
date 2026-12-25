"""Fine-tune yolov8n-seg on the dev scenes only (Member 3).

The ground truth has 2D boxes but no masks, so the training masks are pseudo-labels made
with OpenCV GrabCut inside each box (the box itself when GrabCut fails).

python scripts/train_detector.py --shared <CV2_Project> --raw <nuScenes folder>
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

NAMES = ["car", "truck", "bus", "motorcycle"]


def grabcut_polygon(img, box):
    """Polygon (N, 2) in image pixels around the object in box, and whether it is the plain box."""
    x1, y1, x2, y2 = box
    rectangle = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=float)
    mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
    cx1, cy1 = int(max(x1 - mx, 0)), int(max(y1 - my, 0))
    cx2, cy2 = int(min(x2 + mx, img.shape[1])), int(min(y2 + my, img.shape[0]))
    crop = img[cy1:cy2, cx1:cx2]
    scale = min(1.0, 200.0 / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=scale, fy=scale)
    rect = (max(int((x1 - cx1) * scale), 1), max(int((y1 - cy1) * scale), 1),
            int((x2 - x1) * scale), int((y2 - y1) * scale))
    mask = np.zeros(small.shape[:2], np.uint8)
    try:
        cv2.grabCut(small, mask, rect, np.zeros((1, 65)), np.zeros((1, 65)), 3,
                    cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return rectangle, True
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    contours = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return rectangle, True
    best = max(contours, key=cv2.contourArea)
    if len(best) < 3 or cv2.contourArea(best) < 0.25 * rect[2] * rect[3]:
        return rectangle, True
    return best[:, 0, :] / scale + [cx1, cy1], False


def usable(g):
    """Vehicles worth a training label: visible, not tiny, not almost fully hidden."""
    if not (g["visible_in_camera"] and g["bbox_2d"] and g["class_name"] in NAMES):
        return False
    x1, y1, x2, y2 = g["bbox_2d"]
    return min(x2 - x1, y2 - y1) >= 16 and str(g.get("nusc_visibility")) not in ("1", "v0-40")


def build_dataset(shared, raw, work, val_scene):
    adapted = shared / "data/adapted/nuscenes_mini"
    if work.exists():
        shutil.rmtree(work)
    counts, stats = Counter(), Counter()
    scenes = {"train": set(), "val": set()}
    for f in sorted(adapted.rglob("CAM_*.jsonl")):
        if "flip" in str(f).lower():
            continue
        for line in f.open():
            r = json.loads(line)
            # dev only: test scenes must never reach the training set
            if r["split"] != "dev" or not r["is_keyframe"]:
                continue
            objects = [g for g in r["gt_objects"] if usable(g)]
            if not objects:
                continue
            part = "val" if r["scene"] == val_scene else "train"
            img = cv2.imread(str(raw / r["image_path"]))
            if img is None:
                raise FileNotFoundError(raw / r["image_path"])
            h, w = img.shape[:2]
            lines = []
            for g in objects:
                poly, is_box = grabcut_polygon(img, g["bbox_2d"])
                poly = np.clip(poly / [w, h], 0, 1)
                lines.append("%d %s" % (NAMES.index(g["class_name"]),
                                        " ".join("%.5f" % v for v in poly.ravel())))
                counts[part, g["class_name"]] += 1
                stats["box_fallback"] += is_box
                stats["objects"] += 1
            name = Path(r["image_path"]).name
            (work / "images" / part).mkdir(parents=True, exist_ok=True)
            (work / "labels" / part).mkdir(parents=True, exist_ok=True)
            shutil.copy(raw / r["image_path"], work / "images" / part / name)
            (work / "labels" / part / Path(name).with_suffix(".txt")).write_text("\n".join(lines))
            scenes[part].add(r["scene"])
    if not (scenes["train"] and scenes["val"]):
        raise SystemExit("Need both train and val scenes, got %s" % scenes)
    (work / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\nnames: %s\n" % (work, NAMES))
    info = {"train_scenes": sorted(scenes["train"]), "val_scenes": sorted(scenes["val"]),
            "objects": {"%s %s" % k: v for k, v in sorted(counts.items())},
            "box_fallback_share": round(stats["box_fallback"] / stats["objects"], 3)}
    print(json.dumps(info, indent=1))
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--work", type=Path, default=Path("/content/yolo_dev"))
    ap.add_argument("--val-scene", default="scene-0916", help="dev scene held out from training")
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    info = build_dataset(args.shared, args.raw, args.work.resolve(), args.val_scene)

    from ultralytics import YOLO
    model = YOLO("yolov8n-seg.pt")
    settings = dict(epochs=args.epochs, imgsz=640, batch=16, freeze=10, optimizer="SGD",
                    lr0=0.002, patience=10, seed=0)
    model.train(data=str(args.work.resolve() / "data.yaml"),
                project=str(args.work.resolve() / "runs"), name="dev", exist_ok=True, **settings)

    info["settings"] = settings
    for folder in (Path("weights"), args.shared / "member3_detection_tracking/weights"):
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(model.trainer.best, folder / "yolov8n_seg_dev.pt")
        (folder / "train_info.json").write_text(json.dumps(info, indent=1))
    print("saved weights/yolov8n_seg_dev.pt")


if __name__ == "__main__":
    main()
