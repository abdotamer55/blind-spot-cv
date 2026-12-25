"""Member 5: the 3D scene (truck, blind-spot zones, vehicle boxes, trails).

build_scene returns a renderer-independent description of one frame. It is drawn by:
  * Open3D (PNG frames, offscreen) when an OpenGL context is available,
  * matplotlib otherwise, so the video can always be produced on headless Colab,
  * Plotly for the interactive HTML with a frame slider.
Truck frame: x forward, y left, z up.
"""
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from .truck_frame import footprint_corners

# RGB colours of the warning states.
COLOURS = {"CLEAR": (0.2, 0.7, 0.3), "MONITOR": (0.95, 0.8, 0.1), "WARNING": (0.95, 0.5, 0.05),
           "CRITICAL": (0.9, 0.1, 0.1)}
TRUCK_COLOUR, ZONE_COLOUR, GRID_COLOUR = (0.25, 0.3, 0.45), (0.55, 0.25, 0.75), (0.8, 0.8, 0.8)
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
SIZE = (1280, 720)


def box_points(center_xy, size_wlh, yaw) -> np.ndarray:
    """Eight corners: four on the road, then four on the roof."""
    ground = footprint_corners(center_xy, size_wlh, yaw)
    low = np.column_stack([ground, np.zeros(4)])
    return np.vstack([low, low + [0, 0, size_wlh[2]]])


def build_scene(frame_state: Dict[str, Any], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Polylines of one frame: [{"points": (N,3), "lines": [(i,j)], "colour": rgb, "name": str}].

    frame_state: {"targets": [TrackedTarget dicts], "states": {track_id: state},
                  "trails": {track_id: [[x, y], ...]}, "active_zones": [...], "state": frame state}
    """
    scene = []

    def add(points, lines, colour, name):
        scene.append({"points": np.asarray(points, dtype=float), "lines": lines, "colour": colour, "name": name})

    for x in range(-25, 30, 5):                                   # ground grid
        add([[x, -15, 0], [x, 15, 0]], [(0, 1)], GRID_COLOUR, "grid")
    for y in range(-15, 20, 5):
        add([[-25, y, 0], [25, y, 0]], [(0, 1)], GRID_COLOUR, "grid")
    truck = cfg["truck"]
    centre_x = truck["length_m"] / 2.0 - truck["rear_overhang_m"]
    add(box_points([centre_x, 0.0], [truck["width_m"], truck["length_m"], truck["height_m"]], 0.0),
        EDGES, TRUCK_COLOUR, "truck")
    for side in ("left", "right"):
        poly = cfg["zones"][side]
        colour = COLOURS["WARNING"] if side in frame_state.get("active_zones", []) else ZONE_COLOUR
        add([[x, y, 0.05] for x, y in poly], [(i, (i + 1) % len(poly)) for i in range(len(poly))],
            colour, "zone " + side)
    for t in frame_state.get("targets", []):
        box, tid = t["box_3d"], t["track_id"]
        colour = COLOURS[frame_state.get("states", {}).get(tid, "CLEAR")]
        add(box_points(t["pos_xy"], box["size_wlh"], box["yaw"]), EDGES, colour, "ID %d %s" % (tid, t["label"]))
        trail = frame_state.get("trails", {}).get(tid, [])
        if len(trail) > 1:
            add([[x, y, 0.1] for x, y in trail], [(i, i + 1) for i in range(len(trail) - 1)], colour, "trail")
    return scene


# ------------------------------------------------------------------ renderers
def open3d_available() -> bool:
    """Try an offscreen renderer in a separate process: on headless machines it can crash."""
    probe = "import open3d as o3d; o3d.visualization.rendering.OffscreenRenderer(64, 64)"
    try:
        return subprocess.run([sys.executable, "-c", probe], capture_output=True, timeout=90).returncode == 0
    except Exception:
        return False


class Open3DRenderer:
    def __init__(self):
        import open3d as o3d
        self.o3d = o3d
        self.renderer = o3d.visualization.rendering.OffscreenRenderer(*SIZE)
        self.renderer.scene.set_background([1, 1, 1, 1])

    def render(self, scene, title: str) -> np.ndarray:
        o3d = self.o3d
        self.renderer.scene.clear_geometry()
        material = o3d.visualization.rendering.MaterialRecord()
        material.shader, material.line_width = "unlitLine", 3.0
        for i, item in enumerate(scene):
            lines = o3d.geometry.LineSet(o3d.utility.Vector3dVector(item["points"]),
                                         o3d.utility.Vector2iVector(item["lines"]))
            lines.paint_uniform_color(item["colour"])
            self.renderer.scene.add_geometry("g%d" % i, lines, material)
        self.renderer.setup_camera(55.0, [0, 0, 0], [-28, 14, 22], [0, 0, 1])
        image = cv2.cvtColor(np.asarray(self.renderer.render_to_image()), cv2.COLOR_RGB2BGR)
        cv2.putText(image, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)
        return image


class MatplotlibRenderer:
    def render(self, scene, title: str) -> np.ndarray:
        import matplotlib
        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(SIZE[0] / 100, SIZE[1] / 100), dpi=100)
        ax = fig.add_subplot(111, projection="3d")
        for item in scene:
            for i, j in item["lines"]:
                p = item["points"][[i, j]]
                ax.plot(p[:, 0], p[:, 1], p[:, 2], color=item["colour"], lw=0.6 if item["name"] == "grid" else 2)
        ax.set_xlim(-20, 20)
        ax.set_ylim(-15, 15)
        ax.set_zlim(0, 12)
        ax.set_box_aspect((40, 30, 12))
        ax.view_init(elev=35, azim=160)
        ax.set_title(title)
        ax.set_xlabel("x forward (m)")
        ax.set_ylabel("y left (m)")
        fig.canvas.draw()
        image = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
        plt.close(fig)
        return image


def make_renderer(prefer_open3d: bool = True):
    return Open3DRenderer() if prefer_open3d and open3d_available() else MatplotlibRenderer()


def write_video(images: Sequence[np.ndarray], path: Path, fps: float = 2.0) -> Path:
    """MP4 of the rendered frames. Re-encoded to H.264 when ffmpeg exists (needed by browsers)."""
    path = Path(path)
    h, w = images[0].shape[:2]
    raw = path.with_name(path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for image in images:
        writer.write(cv2.resize(image, (w, h)))
    writer.release()
    if shutil.which("ffmpeg") and subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-vcodec", "libx264",
             "-pix_fmt", "yuv420p", str(path)]).returncode == 0:
        raw.unlink()
    else:
        raw.replace(path)
    return path


def export_html(scenes: Sequence[List[Dict[str, Any]]], titles: Sequence[str], path: Path) -> Path:
    """Interactive Plotly view with a slider over the frames."""
    import plotly.graph_objects as go

    def traces(scene):
        # one trace per geometry; a fixed number of slots is needed for the animation
        out = []
        for item in scene:
            xs, ys, zs = [], [], []
            for i, j in item["lines"]:
                a, b = item["points"][i], item["points"][j]
                xs += [a[0], b[0], None]
                ys += [a[1], b[1], None]
                zs += [a[2], b[2], None]
            colour = "rgb(%d,%d,%d)" % tuple(int(255 * c) for c in item["colour"])
            out.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name=item["name"], hoverinfo="name",
                                    line={"color": colour, "width": 2 if item["name"] == "grid" else 5},
                                    showlegend=False))
        return out

    slots = max(len(s) for s in scenes)

    def padded(scene):
        t = traces(scene)
        return t + [go.Scatter3d(x=[None], y=[None], z=[None], mode="lines", showlegend=False)
                    for _ in range(slots - len(t))]

    frames = [go.Frame(data=padded(s), name=str(i), layout={"title": titles[i]}) for i, s in enumerate(scenes)]
    fig = go.Figure(data=padded(scenes[0]), frames=frames)
    steps = [{"method": "animate", "label": str(i),
              "args": [[str(i)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}]}
             for i in range(len(scenes))]
    fig.update_layout(title=titles[0], sliders=[{"steps": steps, "currentvalue": {"prefix": "frame "}}],
                      scene={"aspectmode": "data", "xaxis_title": "x forward (m)", "yaxis_title": "y left (m)"})
    fig.write_html(str(path), include_plotlyjs="cdn")
    return Path(path)
