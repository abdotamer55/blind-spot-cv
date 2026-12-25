"""Member 3: fine-tuning of the segmentation detector on dev scenes, and its evaluation.

The project policy allows a pre-trained model only after it is fine-tuned or customised on the dev
scenes. nuScenes has no instance masks, so the training masks are built from the annotated 3D boxes
(filled convex hull of the projected box, the same construction Member 2 uses in morph_eval).
These are approximate masks, which is a limitation to state in the report.

The last layers only are trained (backbone frozen). One dev scene is held out for validation; the
test scenes are never read for training.
"""
import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd

from .adapt_dataset import iter_frames, read_json
from .detector_tracker import box_iou
from .morph_eval import box_silhouette_mask
from .splits import load_split

# Class order of the fine-tuned model.
NAMES = ["car", "motorcycle", "bus", "truck"]


def keyframes(adapted_dir: Path, scene: str, camera: str) -> List[Dict[str, Any]]:
    """Real (not flipped) keyframes of one camera, in time order."""
    frames = [f for f in iter_frames(Path(adapted_dir), scene, camera) if f["is_keyframe"]]
    return sorted(frames, key=lambda f: f["time_s"])


def _polygons(frame: Dict[str, Any]) -> List[str]:
    """YOLO segmentation label lines: class followed by the normalised polygon."""
    # One polygon per visible vehicle that has at least one lidar point.
    w, h = frame["image_size"]
    K, T = np.array(frame["K"]), np.array(frame["T_truck_cam"])
    lines = []
    for o in frame["gt_objects"]:
        if not o["visible_in_camera"] or o["bbox_2d"] is None or o["num_lidar_pts"] == 0:
            continue
        mask = box_silhouette_mask(K, T, [o["pos_xy"][0], o["pos_xy"][1], o["center_z"]],
                                   o["size_wlh"], o["yaw"], (w, h))
        if mask is None:
            continue
        found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not found:
            continue
        poly = max(found, key=cv2.contourArea).reshape(-1, 2).astype(float)
        if len(poly) < 3:
            continue
        poly /= (w, h)
        xy = " ".join("%.6f" % v for v in np.clip(poly, 0, 1).ravel())
        lines.append("%d %s" % (NAMES.index(o["class_name"]), xy))
    return lines


def export_yolo_dataset(adapted_dir: Path, dataroot: Path, out_dir: Path, val_scene: str) -> Path:
    """Write images and labels of the DEV keyframes in YOLO format and return data.yaml.

    Left-right flipping is left to the trainer's built-in augmentation.
    """
    adapted_dir, out_dir = Path(adapted_dir), Path(out_dir)
    split = load_split(adapted_dir)
    if val_scene not in split["dev"]:
        raise ValueError("The validation scene must be a dev scene, got %s" % val_scene)
    manifest = read_json(adapted_dir / "manifest.json")
    cameras = list(manifest["cameras"]) + list(manifest["auxiliary_cameras"])
    shutil.rmtree(out_dir, ignore_errors=True)
    counts = {"train": 0, "val": 0}
    # Copy images and write one label file per image.
    for scene in split["dev"]:                       # test scenes are never listed here
        part = "val" if scene == val_scene else "train"
        for sub in ("images", "labels"):
            (out_dir / sub / part).mkdir(parents=True, exist_ok=True)
        for camera in cameras:
            for frame in keyframes(adapted_dir, scene, camera):
                src = Path(dataroot) / frame["image_path"]
                name = frame["frame_id"]
                shutil.copy(src, out_dir / "images" / part / (name + ".jpg"))
                (out_dir / "labels" / part / (name + ".txt")).write_text("\n".join(_polygons(frame)))
                counts[part] += 1
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text("path: %s\ntrain: images/train\nval: images/val\nnames: %s\n"
                         % (out_dir.resolve().as_posix(), json.dumps(NAMES)))
    (out_dir / "counts.json").write_text(json.dumps(dict(counts, val_scene=val_scene)))
    print("YOLO dataset:", counts)
    return yaml_path


def train_detector(data_yaml: Path, out_weights: Path, base: str = "yolov8n-seg.pt", epochs: int = 30,
                   imgsz: int = 960, batch: int = 8, freeze: int = 10) -> Path:
    """Fine-tune the head of a pre-trained YOLOv8n-seg and copy the best weights to out_weights."""
    from ultralytics import YOLO
    model = YOLO(base)
    model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, freeze=freeze,
                seed=0, deterministic=True, patience=10, fliplr=0.5,
                project=str(Path(data_yaml).parent / "runs"), name="finetune", exist_ok=True)
    out_weights = Path(out_weights)
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(model.trainer.best, out_weights)
    return out_weights


def evaluate_detector(weights: str, adapted_dir: Path, dataroot: Path, scenes: Sequence[str],
                      cameras: Sequence[str], out_dir: Path, tag: str, conf: float = 0.25,
                      imgsz: int = 960) -> Dict[str, pd.DataFrame]:
    """Recall by range, truncation and condition, plus precision, at box IoU >= 0.5.

    Writes detector_<tag>_summary.csv and recall_by_*_<tag>.csv into out_dir.
    """
    from ultralytics import YOLO
    model = YOLO(str(weights))
    wanted = [i for i, n in model.names.items() if n in NAMES]
    # Collect one row per ground-truth vehicle: found or missed, with its attributes.
    night = _night_scenes(adapted_dir)
    objects, tp, fp = [], 0, 0
    for scene in scenes:
        for camera in cameras:
            for frame in keyframes(adapted_dir, scene, camera):
                res = model.predict(str(Path(dataroot) / frame["image_path"]), conf=conf, imgsz=imgsz,
                                    classes=wanted, verbose=False)[0]
                boxes = res.boxes.xyxy.cpu().numpy().tolist()           # already sorted by score
                gts = [o for o in frame["gt_objects"] if o["visible_in_camera"] and o["bbox_2d"]]
                used = set()
                for box in boxes:                                       # greedy one-to-one matching
                    iou = [0.0 if i in used else box_iou(box, g["bbox_2d"]) for i, g in enumerate(gts)]
                    if iou and max(iou) >= 0.5:
                        used.add(int(np.argmax(iou)))
                        tp += 1
                    else:
                        fp += 1
                for i, g in enumerate(gts):
                    objects.append({"found": i in used, "range_m": g["range_m"], "truncated": g["truncated"],
                                    "condition": "night" if scene in night else "day"})
    # Recall tables by range, truncation and day/night, then the overall summary.
    df = pd.DataFrame(objects)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df["range"] = pd.cut(df["range_m"], [0, 10, 20, 30, np.inf], labels=["0-10", "10-20", "20-30", "30+"])
    tables = {}
    for key in ("range", "truncated", "condition"):
        g = df.groupby(key, observed=True)["found"]
        tables[key] = pd.DataFrame({"recall": g.mean().round(3), "objects": g.size()}).reset_index()
        tables[key].to_csv(out_dir / ("recall_by_%s_%s.csv" % (key, tag)), index=False)
    tables["summary"] = pd.DataFrame([{
        "model": tag, "scenes": " ".join(scenes), "objects": len(df), "TP": tp, "FP": fp,
        "precision": round(tp / max(tp + fp, 1), 3), "recall": round(float(df["found"].mean()), 3)}])
    tables["summary"].to_csv(out_dir / ("detector_%s_summary.csv" % tag), index=False)
    return tables


def _night_scenes(adapted_dir: Path) -> List[str]:
    return load_split(Path(adapted_dir)).get("night_scenes", [])


def time_inference(weights: str, images: Sequence[Path], devices: Sequence[Any], imgsz: int = 960) -> pd.DataFrame:
    """Median inference time per image on each device ('cpu' or a GPU index)."""
    from ultralytics import YOLO
    rows = []
    for device in devices:
        model = YOLO(str(weights))
        model.predict(str(images[0]), device=device, imgsz=imgsz, verbose=False)     # warm-up
        times = []
        for path in images:
            t0 = time.perf_counter()
            model.predict(str(path), device=device, imgsz=imgsz, verbose=False)
            times.append(time.perf_counter() - t0)
        rows.append({"device": str(device), "median_ms": round(1000 * float(np.median(times)), 1),
                     "images": len(times)})
    return pd.DataFrame(rows)


def compare_with_keypoint_baseline(baseline_frames_csv: Path, records: Dict, out_csv: Path) -> pd.DataFrame:
    """Ablation A4: 'is the zone occupied?' on identical keyframes, pipeline against keypoint baseline.

    records maps (scene, camera) to the per-frame records written by the tracking step.
    """
    predicted = {r["frame_id"]: any(t["zone"] != "none" for t in r["targets"])
                 for recs in records.values() for r in recs}
    base = pd.read_csv(baseline_frames_csv)
    base = base[base["frame_id"].isin(predicted.keys())]
    truth = base["gt_occupied"].astype(bool).to_numpy()
    rows = []
    for name, pred in (("detector_pipeline", np.array([predicted[i] for i in base["frame_id"]], dtype=bool)),
                       ("keypoint_baseline", base["occupied"].astype(bool).to_numpy()),
                       ("always_positive", np.ones(len(base), dtype=bool))):
        tp, fp, fn = int((pred & truth).sum()), int((pred & ~truth).sum()), int((~pred & truth).sum())
        p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        rows.append({"predictor": name, "frames": len(base), "positives": int(truth.sum()),
                     "precision": round(p, 3), "recall": round(r, 3),
                     "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0})
    table = pd.DataFrame(rows)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_csv, index=False)
    return table
