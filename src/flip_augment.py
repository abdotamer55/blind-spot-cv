"""Horizontal flip augmentation of adapted frames (dev scenes only).

A flip mirrors the image left-right and the truck frame across its x-z plane:
  image            x -> W - x                        2D boxes: [x1, x2] -> [W - x2, W - x1]
  truck frame      y -> -y, yaw -> -yaw, rel. velocity vy -> -vy, footprints mirrored
  intrinsics       cx -> W - cx
  extrinsics       T' = M_truck @ T @ M_cam with M_truck = diag(1, -1, 1, 1), M_cam = diag(-1, 1, 1, 1)
  cameras, sides   FRONT_LEFT <-> FRONT_RIGHT, BACK_LEFT <-> BACK_RIGHT, left <-> right
  zones            left <-> right, visibility grids mirrored and swapped
Flipping a flipped record returns the original.

Limitation: a flipped left camera is not identical to a real right camera. The mounting positions,
the vehicle body visible in the image and the lens are not symmetric, so flips are augmentation
only and must never be used to evaluate or to count events. Only dev records may be flipped.
"""
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from .adapt_dataset import CODE_VERSION, _clean, iter_frames, read_json, write_json

FLIP_SUFFIX = "__flip"
FLIP_IMAGE_PREFIX = "flipped/"
CAMERA_SWAP = {"CAM_FRONT_LEFT": "CAM_FRONT_RIGHT", "CAM_FRONT_RIGHT": "CAM_FRONT_LEFT",
               "CAM_BACK_LEFT": "CAM_BACK_RIGHT", "CAM_BACK_RIGHT": "CAM_BACK_LEFT",
               "CAM_FRONT": "CAM_FRONT", "CAM_BACK": "CAM_BACK"}
SIDE_SWAP = {"left": "right", "right": "left", "none": "none"}
M_TRUCK = np.diag([1.0, -1.0, 1.0, 1.0])
M_CAM = np.diag([-1.0, 1.0, 1.0, 1.0])


class FlipError(ValueError):
    """Raised when a record must not be flipped (test data)."""


def _wrap(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _swap_sides(d: Dict[str, bool]) -> Dict[str, bool]:
    return {SIDE_SWAP[k]: v for k, v in d.items()}


def flip_extrinsics(T_truck_cam: np.ndarray) -> np.ndarray:
    """Camera-to-truck transform of the mirrored camera."""
    return M_TRUCK @ np.asarray(T_truck_cam, dtype=float) @ M_CAM


def flip_intrinsics(K: np.ndarray, width: int) -> np.ndarray:
    """Intrinsics of the mirrored image: the principal point moves to W - cx."""
    out = np.array(K, dtype=float)
    out[0, 2] = width - out[0, 2]
    return out


def flip_gt_object(o: Dict[str, Any], width: int) -> Dict[str, Any]:
    """Mirror one ground-truth record."""
    f = dict(o)
    f["pos_xy"] = [o["pos_xy"][0], -o["pos_xy"][1]]
    f["yaw"] = _wrap(-o["yaw"])
    f["footprint_xy"] = [[x, -y] for x, y in o["footprint_xy"]]
    f["rel_vel_xy"] = None if o["rel_vel_xy"] is None else [o["rel_vel_xy"][0], -o["rel_vel_xy"][1]]
    f["zone"] = SIDE_SWAP[o["zone"]]
    f["zone_visible"] = SIDE_SWAP[o["zone_visible"]]
    if o["bbox_2d"] is not None:
        x1, y1, x2, y2 = o["bbox_2d"]
        f["bbox_2d"] = [width - x2, y1, width - x1, y2]
    return f


def flip_frame(frame: Dict[str, Any]) -> Dict[str, Any]:
    """Mirror one frame record. Raises FlipError for test frames."""
    if frame["split"] != "dev":
        raise FlipError("Only dev frames may be flipped, got split '%s' for %s" % (frame["split"], frame["frame_id"]))
    W = frame["image_size"][0]
    f = dict(frame)
    flipped = not frame["is_flipped"]
    f["is_flipped"] = flipped
    f["frame_id"] = frame["frame_id"] + FLIP_SUFFIX if flipped else frame["frame_id"][:-len(FLIP_SUFFIX)]
    f["image_path"] = (FLIP_IMAGE_PREFIX + frame["image_path"] if flipped
                       else frame["image_path"][len(FLIP_IMAGE_PREFIX):])
    f["camera"] = CAMERA_SWAP[frame["camera"]]
    f["side"] = SIDE_SWAP[frame["side"]]
    f["K"] = flip_intrinsics(np.array(frame["K"]), W).tolist()
    T = flip_extrinsics(np.array(frame["T_truck_cam"]))
    f["T_truck_cam"] = T.tolist()
    f["camera_height_m"] = float(T[2, 3])
    f["visibility_key"] = "%s|%s" % (frame["scene"], f["camera"])
    for key in ("zone_occupied", "zone_occupied_moving", "zone_occupied_stopped", "zone_occupied_parked"):
        f[key] = _swap_sides(frame[key])
    f["gt_objects"] = [flip_gt_object(o, W) for o in frame["gt_objects"]]
    return f


def flip_visibility_grid(grid: Dict[str, Any]) -> Dict[str, Any]:
    """Mirror a visibility grid across y = 0 (rows reversed, origin moved)."""
    out = dict(grid)
    out["y_min"] = -(grid["y_min"] + grid["ny"] * grid["cell_m"])
    out["inside"] = np.asarray(grid["inside"])[::-1].tolist()
    out["visible"] = np.asarray(grid["visible"])[::-1].tolist()
    return out


def flip_image(src: Path, dst: Path) -> Path:
    """Write the mirrored image. Existing destination files are kept (lazy, idempotent)."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        return dst
    img = cv2.imread(str(src))
    if img is None:
        raise FileNotFoundError("Image not found: %s" % src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), cv2.flip(img, 1))
    return dst


def flipped_image_path(adapted_dir: Path, frame: Dict[str, Any]) -> Path:
    """Where the mirrored image of a flipped frame record lives."""
    return Path(adapted_dir) / "flipped" / "images" / frame["image_path"][len(FLIP_IMAGE_PREFIX):]


def write_flipped_dataset(adapted_dir: Path, scenes: Optional[List[str]] = None) -> Dict[str, Any]:
    """Write flipped frame records of all dev scenes below <adapted>/flipped.

    Images are not written here (see materialize_flipped_images). Flipped records are kept in a
    separate folder and never enter the event statistics or the split.
    """
    adapted_dir = Path(adapted_dir)
    manifest = read_json(adapted_dir / "manifest.json")
    calib = read_json(adapted_dir / "calibration.json")
    vis = read_json(adapted_dir / "visibility_masks.json")
    out = adapted_dir / "flipped"
    f_calib: Dict[str, Any] = {}
    f_vis: Dict[str, Any] = {}
    files: Dict[str, Dict[str, str]] = {}
    n = 0
    for scene in manifest["scenes"]:
        if scenes and scene not in scenes:
            continue
        for cam in manifest["camera_roles"]:
            frames = list(iter_frames(adapted_dir, scene, cam))
            if not frames or frames[0]["split"] != "dev":
                continue
            new_cam = CAMERA_SWAP[cam]
            c = dict(calib[scene][cam])
            c["K"] = flip_intrinsics(np.array(c["K"]), c["image_size"][0]).tolist()
            c["T_truck_cam"] = flip_extrinsics(np.array(c["T_truck_cam"])).tolist()
            c["camera_height_m"] = float(c["T_truck_cam"][2][3])
            f_calib.setdefault(scene, {})[new_cam] = c
            f_vis.setdefault(scene, {})[new_cam] = {
                SIDE_SWAP[side]: flip_visibility_grid(g) for side, g in vis[scene][cam].items()}
            path = out / "frames" / scene / ("%s.jsonl" % new_cam)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as f:
                for fr in frames:
                    f.write(json.dumps(_clean(flip_frame(fr))) + "\n")
                    n += 1
            files.setdefault(scene, {})[new_cam] = "frames/%s/%s.jsonl" % (scene, new_cam)
    write_json(out / "calibration.json", f_calib)
    write_json(out / "visibility_masks.json", f_vis, indent=None)
    write_json(out / "manifest.json", {
        "kind": "flipped_augmentation", "code_version": CODE_VERSION, "provenance": manifest["provenance"],
        "splits_included": ["dev"], "n_frames": n, "files": files,
        "limitation": "A flipped left camera is not identical to a real right camera. Augmentation only; "
                      "never evaluated and never counted in event statistics."})
    return {"n_frames": n, "dir": out}


def materialize_flipped_images(adapted_dir: Path, dataroot: Path, limit: Optional[int] = None) -> int:
    """Create the mirrored image files of the flipped records (lazily; existing files are kept)."""
    adapted_dir = Path(adapted_dir)
    manifest = read_json(adapted_dir / "flipped" / "manifest.json")
    n = 0
    for scene, cams in manifest["files"].items():
        for cam in cams:
            for line in open(adapted_dir / "flipped" / cams[cam]):
                fr = json.loads(line)
                src = Path(dataroot) / fr["image_path"][len(FLIP_IMAGE_PREFIX):]
                flip_image(src, flipped_image_path(adapted_dir, fr))
                n += 1
                if limit and n >= limit:
                    return n
    return n
