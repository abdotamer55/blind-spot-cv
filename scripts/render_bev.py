"""Draw the bird's-eye images of the Overview page from the existing real results.

    python scripts/render_bev.py [outputs_folder]

Reads outputs/index.json, tracks.json and warnings.json and writes only
outputs/<scene>/<camera>/bev/NNN.png. No model is run and no result is changed.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
W, H, PPM = 600, 900, 18            # image size and pixels per metre
CX, CY = W // 2, H // 2             # pixel of the truck origin
BGR = {"CLEAR": (89, 173, 74), "MONITOR": (56, 204, 250), "WARNING": (30, 130, 245),
       "CRITICAL": (50, 50, 220)}


def px(points):
    """Truck frame (x forward, y left) to pixels: forward is up, left is on the left."""
    return np.array([[CX - y * PPM, CY - x * PPM] for x, y in points], dtype=np.int32)


def footprint(target):
    x, y = target["box_3d"]["center_xyz"][:2]
    w, l = target["box_3d"]["size_wlh"][:2]
    c, s = math.cos(target["box_3d"]["yaw"]), math.sin(target["box_3d"]["yaw"])
    return [(x + c * dx - s * dy, y + s * dx + c * dy)
            for dx, dy in ((l / 2, w / 2), (l / 2, -w / 2), (-l / 2, -w / 2), (-l / 2, w / 2))]


def text(img, s, org, scale=0.45, color=(30, 30, 30)):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def background(cfg):
    img = np.full((H, W, 3), 245, np.uint8)
    for metres in range(-25, 26, 5):
        row = CY - metres * PPM
        cv2.line(img, (0, row), (W, row), (222, 222, 222), 1)
        text(img, "%d m" % metres, (4, row - 3), 0.35, (140, 140, 140))
    for side, color in (("left", (0, 160, 255)), ("right", (120, 200, 0))):
        poly = px(cfg["zones"][side])
        fill = img.copy()
        cv2.fillPoly(fill, [poly], color)
        img = cv2.addWeighted(fill, 0.18, img, 0.82, 0)
        cv2.polylines(img, [poly], True, color, 2, cv2.LINE_AA)
    t = cfg["truck"]
    x0, x1, hw = -t["rear_overhang_m"], t["length_m"] - t["rear_overhang_m"], t["width_m"] / 2
    body = px([(x1, hw), (x1, -hw), (x0, -hw), (x0, hw)])
    cv2.fillPoly(img, [body], (120, 120, 120))
    text(img, "TRUCK", (CX - 24, CY - int((x0 + x1) / 2 * PPM)), 0.45, (255, 255, 255))
    text(img, "LEFT", (8, H - 10))
    text(img, "RIGHT", (W - 56, H - 10))
    return img


def main(outputs):
    cfg = yaml.safe_load((REPO / "configs" / "system_config.yaml").read_text(encoding="utf-8"))
    base = background(cfg)
    runs = json.loads((outputs / "index.json").read_text())["runs"]
    total = 0
    for run in runs:
        folder = outputs / run["path"]
        frames = json.loads((folder / "tracks.json").read_text())["frames"]
        decisions = {d["frame_id"]: d
                     for d in json.loads((folder / "warnings.json").read_text())["frames"]}
        (folder / "bev").mkdir(exist_ok=True)
        trails = {}
        for index, frame in enumerate(frames):
            img = base.copy()
            for target in frame["targets"]:
                key = target["track_id"]
                trails.setdefault(key, []).append(tuple(target["pos_xy"]))
                color = BGR.get(target.get("warning_state"), BGR["CLEAR"])
                if len(trails[key]) > 1:
                    cv2.polylines(img, [px(trails[key][-8:])], False, color, 2, cv2.LINE_AA)
                box = px(footprint(target))
                cv2.fillPoly(img, [box], color)
                cv2.polylines(img, [box], True, (40, 40, 40), 1, cv2.LINE_AA)
                anchor = px([target["pos_xy"]])[0]
                text(img, "%s %s" % (key, target["label"]), (int(anchor[0]) + 8, int(anchor[1])))
            state = decisions.get(frame["frame_id"], {}).get("state", "n/a")
            cv2.rectangle(img, (0, 0), (W, 34), (255, 255, 255), -1)
            text(img, "%s | %s | t = %.2f s | %s" % (run["scene"], run["camera"], frame["time_s"], state),
                 (10, 22), 0.5)
            if not cv2.imwrite(str(folder / "bev" / ("%03d.png" % index)), img):
                raise SystemExit("Could not write into %s" % (folder / "bev"))
            total += 1
    print("bird's-eye images written:", total, "in", len(runs), "runs")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "outputs")
