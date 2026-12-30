"""Open3D 3D scene builder and renderer (Member 5).

Everything in this module lives in the **Virtual Truck Frame** defined by
``configs/system_config.yaml``: the origin sits on the road under the truck's rear axle,
+X points forward, +Y points left and +Z points up. All lengths are metres.

What it draws (blueprint section 3, "Visualization & Logging"):

* the virtual truck envelope (10.0 x 2.55 x 3.8 m),
* the left and right blind-spot polygons on the ground plane,
* one 3D box per tracked target, coloured by its warning state,
* a trajectory trail per track,
* a ground grid and the truck-frame axes.

Three output paths, in the order the blueprint prefers them:

1. :func:`render_png` - offscreen Open3D render (``OffscreenRenderer``), no display needed.
2. :func:`export_ply` - plain geometry export, used when Open3D cannot create a renderer.
3. :func:`plotly_figure` / :func:`export_plotly_html` - interactive view for the web page.

:func:`render_video` stitches rendered frames into an MP4 with OpenCV.

The builder (:func:`build_scene`) is pure Python: it turns one frame record into a
:class:`SceneState` and needs neither Open3D nor Plotly, so it can be unit tested on a
laptop without a GPU or a display.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

Point = Tuple[float, float, float]
Segment = Tuple[Point, Point]

# --------------------------------------------------------------------------------------
# Colours. Warning-state colours are the ones the report and the other pages use.
# --------------------------------------------------------------------------------------
STATE_COLORS: Dict[str, Tuple[float, float, float]] = {
    "CLEAR": (0.29, 0.68, 0.35),
    "MONITOR": (0.98, 0.80, 0.22),
    "WARNING": (0.94, 0.52, 0.13),
    "CRITICAL": (0.84, 0.15, 0.16),
}
STATE_LABELS = ("CLEAR", "MONITOR", "WARNING", "CRITICAL")

TRUCK_COLOR = (0.33, 0.35, 0.40)
TRUCK_CAB_COLOR = (0.46, 0.49, 0.55)
ZONE_COLORS: Dict[str, Tuple[float, float, float]] = {
    "left": (0.20, 0.45, 0.90),
    "right": (0.72, 0.30, 0.85),
}
GRID_COLOR = (0.72, 0.73, 0.75)
AXIS_COLORS = {"x": (0.85, 0.20, 0.20), "y": (0.20, 0.70, 0.25), "z": (0.20, 0.40, 0.85)}

DEFAULT_CFG: Dict[str, Any] = {
    "truck": {"length_m": 10.0, "width_m": 2.55, "height_m": 3.8, "rear_overhang_m": 1.5},
    "zones": {
        "left": [[-6.0, 1.3], [4.0, 1.3], [4.0, 4.8], [-6.0, 4.8]],
        "right": [[-6.0, -4.8], [4.0, -4.8], [4.0, -1.3], [-6.0, -1.3]],
    },
}


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
def repo_root() -> Path:
    """Repository root, i.e. the folder that holds ``configs/``."""
    return Path(__file__).resolve().parents[1]


def load_scene_config(path: Optional[Path] = None) -> Dict[str, Any]:
    """Read the truck envelope and the blind-spot polygons from the shared config.

    Only the sections this module needs are read, and a missing or unreadable file falls
    back to the blueprint values so that the 3D scene never blocks the rest of the app.
    """
    path = Path(path) if path else repo_root() / "configs" / "system_config.yaml"
    cfg: Dict[str, Any] = json.loads(json.dumps(DEFAULT_CFG))  # deep copy
    try:
        import yaml  # imported here so the module still imports without PyYAML
        with open(path, "r") as handle:
            loaded = yaml.safe_load(handle) or {}
        for section in ("truck", "zones"):
            if isinstance(loaded.get(section), dict):
                for key, value in loaded[section].items():
                    if section == "zones" and key not in ("left", "right"):
                        continue  # visibility_* keys are not geometry of the scene
                    cfg[section][key] = value
    except Exception:  # pragma: no cover - defensive, the defaults are valid
        pass
    return cfg


# --------------------------------------------------------------------------------------
# Pure geometry helpers
# --------------------------------------------------------------------------------------
def truck_envelope(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Truck body box: centre, size and yaw in the truck frame.

    ``size_wlh`` keeps the schema order (width, length, height) used by ``schemas.Box3D``.
    The body starts ``rear_overhang_m`` behind the rear-axle origin and is
    ``length_m`` long, so its centre sits at ``length_m / 2 - rear_overhang_m``.
    """
    cfg = cfg or DEFAULT_CFG
    truck = cfg["truck"]
    length = float(truck["length_m"])
    width = float(truck["width_m"])
    height = float(truck["height_m"])
    overhang = float(truck.get("rear_overhang_m", 0.0))
    cx = length / 2.0 - overhang
    return {
        "center_xyz": [cx, 0.0, height / 2.0],
        "size_wlh": [width, length, height],
        "yaw": 0.0,
        "label": "truck",
    }


def truck_parts(truck: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The truck as three boxes: the full envelope, the trailer body and the cab.

    ``truck`` is the envelope dict from :func:`truck_envelope` (centre, size, yaw). The body
    and the cab are inset inside the envelope so the 3D view reads as a truck and not as one
    anonymous block, while the envelope stays the geometry the rest of the project reasons
    about.
    """
    length = float(truck["size_wlh"][1])
    width = float(truck["size_wlh"][0])
    height = float(truck["size_wlh"][2])
    x_min = float(truck["center_xyz"][0]) - length / 2.0
    x_max = float(truck["center_xyz"][0]) + length / 2.0
    cab_length = min(2.6, length * 0.26)
    body_length = length - cab_length
    return [
        {"name": "envelope", "center_xyz": list(truck["center_xyz"]),
         "size_wlh": [width, length, height], "yaw": float(truck.get("yaw", 0.0)),
         "color": TRUCK_COLOR, "alpha": 0.14},
        {"name": "body", "center_xyz": [x_min + body_length / 2.0, 0.0, height * 0.78 / 2.0],
         "size_wlh": [width, body_length, height * 0.78], "yaw": float(truck.get("yaw", 0.0)),
         "color": TRUCK_COLOR, "alpha": 1.0},
        {"name": "cab", "center_xyz": [x_max - cab_length / 2.0, 0.0, height / 2.0],
         "size_wlh": [width * 0.96, cab_length, height], "yaw": float(truck.get("yaw", 0.0)),
         "color": TRUCK_CAB_COLOR, "alpha": 1.0},
    ]


def zone_polygon(cfg: Optional[Dict[str, Any]], side: str, z: float = 0.02) -> List[Point]:
    """Blind-spot polygon of one side, lifted ``z`` metres above the road so it is visible."""
    cfg = cfg or DEFAULT_CFG
    pts = cfg["zones"][side]
    return [(float(x), float(y), z) for x, y in pts]


def box_corners(center_xyz: Sequence[float], size_wlh: Sequence[float], yaw: float) -> List[Point]:
    """Eight corners of an oriented box, bottom face first.

    Order: (-x,-y), (+x,-y), (+x,+y), (-x,+y) on the bottom, then the same on the top.
    ``size_wlh`` is (width along local +y, length along local +x, height along +z).
    """
    cx, cy, cz = (float(v) for v in center_xyz)
    width, length, height = (float(v) for v in size_wlh)
    hx, hy, hz = length / 2.0, width / 2.0, height / 2.0
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    corners: List[Point] = []
    for dz in (-hz, hz):
        for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            corners.append((cx + dx * cos_y - dy * sin_y,
                            cy + dx * sin_y + dy * cos_y,
                            cz + dz))
    return corners


# 12 triangles over the 8 corners returned by box_corners().
BOX_TRIANGLES: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2), (0, 2, 3),          # bottom
    (4, 6, 5), (4, 7, 6),          # top
    (0, 4, 5), (0, 5, 1),          # -y side
    (1, 5, 6), (1, 6, 2),          # +x side
    (2, 6, 7), (2, 7, 3),          # +y side
    (3, 7, 4), (3, 4, 0),          # -x side
)

BOX_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def ground_grid(half_x: float = 14.0, half_y: float = 10.0, step: float = 2.0) -> List[Segment]:
    """Grid of lines on the road plane, centred on the truck-frame origin."""
    lines: List[Segment] = []
    n_x = int(half_x // step)
    n_y = int(half_y // step)
    for i in range(-n_x, n_x + 1):
        x = i * step
        lines.append(((x, -half_y, 0.0), (x, half_y, 0.0)))
    for j in range(-n_y, n_y + 1):
        y = j * step
        lines.append(((-half_x, y, 0.0), (half_x, y, 0.0)))
    return lines


def axis_segments(length: float = 5.0) -> Dict[str, Segment]:
    """Truck-frame axes drawn from the origin."""
    return {
        "x": ((0.0, 0.0, 0.0), (length, 0.0, 0.0)),
        "y": ((0.0, 0.0, 0.0), (0.0, length, 0.0)),
        "z": ((0.0, 0.0, 0.0), (0.0, 0.0, length)),
    }


# --------------------------------------------------------------------------------------
# Scene state
# --------------------------------------------------------------------------------------
@dataclass
class SceneTarget:
    """One tracked vehicle as the 3D scene needs it."""

    track_id: Any
    label: str
    center_xyz: List[float]
    size_wlh: List[float]
    yaw: float
    state: str = "CLEAR"
    zone: str = "none"
    risk_ttc_sec: Optional[float] = None
    truncated: bool = False
    motion_state: str = "unknown"

    @property
    def color(self) -> Tuple[float, float, float]:
        return STATE_COLORS.get(self.state, STATE_COLORS["CLEAR"])

    def hover(self) -> str:
        ttc = "n/a" if self.risk_ttc_sec is None else "%.1f s" % self.risk_ttc_sec
        return ("track %s<br>%s<br>state %s<br>zone %s<br>risk TTC %s<br>motion %s%s"
                % (self.track_id, self.label, self.state, self.zone, ttc, self.motion_state,
                   "<br>truncated" if self.truncated else ""))


@dataclass
class SceneState:
    """One frame of the 3D scene, independent of the renderer."""

    frame_id: str
    time_s: float = 0.0
    warning_state: str = "CLEAR"
    ego_speed_mps: Optional[float] = None
    scene: str = ""
    camera: str = ""
    provenance: str = "unknown"
    targets: List[SceneTarget] = field(default_factory=list)
    trails: Dict[str, List[List[float]]] = field(default_factory=dict)
    truck: Dict[str, Any] = field(default_factory=lambda: truck_envelope())
    zones: Dict[str, List[Point]] = field(default_factory=dict)

    @property
    def active_zones(self) -> List[str]:
        return sorted({t.zone for t in self.targets if t.zone in ("left", "right")})

    def summary(self) -> Dict[str, Any]:
        """Small dict for captions, metrics and logs."""
        return {
            "frame_id": self.frame_id,
            "time_s": self.time_s,
            "warning_state": self.warning_state,
            "ego_speed_mps": self.ego_speed_mps,
            "n_targets": len(self.targets),
            "active_zones": self.active_zones,
            "provenance": self.provenance,
        }


def _as_target(record: Dict[str, Any]) -> SceneTarget:
    """Build a SceneTarget from a tracks.json record (schema TrackedTarget)."""
    pos = record.get("pos_xy") or [0.0, 0.0]
    box = record.get("box_3d") or {}
    size = box.get("size_wlh") or record.get("size_wlh") or [1.9, 4.5, 1.6]
    center = box.get("center_xyz")
    if not center:
        center = [float(pos[0]), float(pos[1]), float(size[2]) / 2.0]
    state = (record.get("warning_state") or record.get("state") or "CLEAR").upper()
    if state not in STATE_COLORS:
        state = "CLEAR"
    return SceneTarget(
        track_id=record.get("track_id"),
        label=str(record.get("label", "vehicle")),
        center_xyz=[float(v) for v in center],
        size_wlh=[float(v) for v in size],
        yaw=float(box.get("yaw", record.get("yaw", 0.0)) or 0.0),
        state=state,
        zone=str(record.get("zone", "none")),
        risk_ttc_sec=record.get("risk_ttc_sec", record.get("ttc_sec")),
        truncated=bool(record.get("truncated", False)),
        motion_state=str(record.get("motion_state", "unknown")),
    )


def build_scene(frame_state: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> SceneState:
    """Turn one frame record into a :class:`SceneState`.

    ``frame_state`` is the merged per-frame record the pipeline writes: the frame id, the
    timestamp, the frame-level warning state and the list of tracked targets with their
    state, zone and risk TTC. Missing keys fall back to neutral values, so a partially
    filled record still renders instead of raising.
    """
    cfg = cfg or DEFAULT_CFG
    targets = [_as_target(t) for t in frame_state.get("targets", [])]
    trails: Dict[str, List[List[float]]] = {}
    for key, points in (frame_state.get("trails") or {}).items():
        trails[str(key)] = [[float(p[0]), float(p[1])] for p in points]
    return SceneState(
        frame_id=str(frame_state.get("frame_id", "frame")),
        time_s=float(frame_state.get("time_s", 0.0) or 0.0),
        warning_state=str(frame_state.get("warning_state", "CLEAR")).upper(),
        ego_speed_mps=frame_state.get("ego_speed_mps"),
        scene=str(frame_state.get("scene", "")),
        camera=str(frame_state.get("camera", "")),
        provenance=str(frame_state.get("provenance", "unknown")),
        targets=targets,
        trails=trails,
        truck=truck_envelope(cfg),
        zones={side: zone_polygon(cfg, side) for side in ("left", "right")},
    )


# --------------------------------------------------------------------------------------
# Open3D rendering
# --------------------------------------------------------------------------------------
def _o3d_available() -> bool:
    try:
        import open3d  # noqa: F401
        return True
    except Exception:
        return False


def _to_o3d(points: Sequence[Point]) -> List[List[float]]:
    """Truck frame -> Open3D world. Open3D's screen 'up' is +Z here, 'right' is -Y."""
    return [[float(x), -float(y), float(z)] for x, y, z in points]


def _mesh_from_corners(o3d, corners: Sequence[Point], color: Sequence[float], alpha: float = 1.0):
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(_to_o3d(corners))
    mesh.triangles = o3d.utility.Vector3iVector(BOX_TRIANGLES)
    mesh.paint_uniform_color(list(color[:3]))
    mesh.compute_vertex_normals()
    return mesh


def _lineset(o3d, segments: Sequence[Segment], color: Sequence[float], width: float = 2.0):
    if not segments:
        return None
    points: List[Point] = []
    indices: List[List[int]] = []
    for start, end in segments:
        indices.append([len(points), len(points) + 1])
        points.extend([start, end])
    line = o3d.geometry.LineSet()
    line.points = o3d.utility.Vector3dVector(_to_o3d(points))
    line.lines = o3d.utility.Vector2iVector(indices)
    line.colors = o3d.utility.Vector3dVector([list(color[:3]) for _ in indices])
    return line


def _flat_polygon_mesh(o3d, points: Sequence[Point], color: Sequence[float]):
    """Triangulate a convex polygon (fan) as a flat mesh."""
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(_to_o3d(points))
    triangles = [[0, i, i + 1] for i in range(1, len(points) - 1)]
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    mesh.paint_uniform_color(list(color[:3]))
    mesh.compute_vertex_normals()
    return mesh


def _default_view(scene: SceneState, width: int = 1280, height: int = 720,
                  fov_deg: float = 55.0) -> Dict[str, Any]:
    """Camera that frames the truck, both zones and the targets inside a 15 m window.

    The distance comes from the scene's bounding box and the image aspect, so the same view
    works for a 16:9 video frame and a square preview. Targets farther than 15 m are left out
    of the framing: one at 40 m would shrink the truck and the zones into a corner.
    """
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    for corner in box_corners(scene.truck["center_xyz"], scene.truck["size_wlh"], scene.truck["yaw"]):
        xs.append(corner[0])
        ys.append(corner[1])
        zs.append(corner[2])
    for polygon in scene.zones.values():
        for point in polygon:
            xs.append(point[0])
            ys.append(point[1])
            zs.append(point[2])

    # The truck and the zones set the frame. A nearby target only widens it slightly, so a
    # distant vehicle cannot shrink the truck into a corner of the image.
    look = (float(scene.truck["center_xyz"][0]), 0.0, max(float(scene.truck["center_xyz"][2]) + 0.4, 1.6))
    radius = 0.5 * math.sqrt((max(xs) - min(xs)) ** 2 + (max(ys) - min(ys)) ** 2
                             + (max(zs) - min(zs)) ** 2)
    for target in scene.targets:
        if abs(target.center_xyz[0]) > 10.0 or abs(target.center_xyz[1]) > 8.0:
            continue
        radius = max(radius, math.hypot(target.center_xyz[0] - look[0], target.center_xyz[1]))
    half_v = math.tan(math.radians(fov_deg) / 2.0)
    half_h = half_v * (float(width) / max(float(height), 1.0))
    distance = radius / min(half_v, half_h) * 1.05 + 1.0
    direction = (-0.50, -0.80, 0.52)
    norm = math.sqrt(sum(component * component for component in direction))
    eye = tuple(look[i] + direction[i] / norm * distance for i in range(3))
    return {"eye": _to_o3d([eye])[0], "look_at": _to_o3d([look])[0], "up": [0.0, 0.0, 1.0]}


def render_png(scene: SceneState, out_path: str | Path, width: int = 1280, height: int = 720,
               backend: str = "auto", view: Optional[Dict[str, Any]] = None) -> str:
    """Render one frame offscreen to a PNG and return the path.

    ``backend`` is ``"open3d"``, ``"matplotlib"`` or ``"auto"`` (Open3D first, matplotlib
    when Open3D or its renderer is unavailable - headless machines without a GPU driver
    are the normal case for Colab).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if backend in ("auto", "open3d"):
        try:
            return _render_png_open3d(scene, out_path, width, height, view)
        except Exception:
            if backend == "open3d":
                raise
    return _render_png_matplotlib(scene, out_path, width, height, view)


def _render_png_open3d(scene: SceneState, out_path: Path, width: int, height: int,
                       view: Optional[Dict[str, Any]]) -> str:
    import numpy as np
    import open3d as o3d

    vis = o3d.visualization.rendering.OffscreenRenderer(width, height)
    vis.scene.set_background([0.98, 0.98, 0.99, 1.0])

    def material(color: Sequence[float], alpha: float = 1.0, lines: bool = False) -> Any:
        rec = o3d.visualization.rendering.MaterialRecord()
        if lines:
            # Line sets carry no normals, so they need an unlit shader.
            rec.shader = "unlitLine"
            rec.line_width = 3.0
        else:
            rec.shader = "defaultLitTransparency" if alpha < 1.0 else "defaultLit"
        rec.base_color = [color[0], color[1], color[2], alpha]
        return rec

    # ground grid + axes
    grid = _lineset(o3d, ground_grid(), GRID_COLOR)
    if grid is not None:
        vis.scene.add_geometry("grid", grid, material(GRID_COLOR, lines=True))
    for name, segment in axis_segments(length=4.5).items():
        if name != "z":
            continue  # X and Y lie under the truck body; the page's axis titles carry them
        axis = _lineset(o3d, [segment], AXIS_COLORS[name], width=3.0)
        vis.scene.add_geometry("axis_" + name, axis, material(AXIS_COLORS[name], lines=True))
    origin = o3d.geometry.TriangleMesh.create_sphere(radius=0.16, resolution=12)
    origin.translate(_to_o3d([(0.0, 0.0, 0.16)])[0])
    origin.paint_uniform_color([0.1, 0.1, 0.1])
    origin.compute_vertex_normals()
    vis.scene.add_geometry("origin", origin, material([0.1, 0.1, 0.1]))

    # blind-spot zones
    for side, polygon in scene.zones.items():
        zone = _flat_polygon_mesh(o3d, polygon, ZONE_COLORS[side])
        vis.scene.add_geometry("zone_" + side, zone, material(ZONE_COLORS[side], 0.30))
        outline = _lineset(o3d, [(polygon[i], polygon[(i + 1) % len(polygon)])
                                 for i in range(len(polygon))], ZONE_COLORS[side], width=3.0)
        vis.scene.add_geometry("zone_edge_" + side, outline, material(ZONE_COLORS[side], lines=True))

    # truck: envelope, trailer body and cab
    for part in truck_parts(scene.truck):
        corners = box_corners(part["center_xyz"], part["size_wlh"], part["yaw"])
        if part["name"] == "envelope":
            wire = _lineset(o3d, [(corners[a], corners[b]) for a, b in BOX_EDGES],
                            [0.25, 0.27, 0.32], width=1.0)
            vis.scene.add_geometry("truck_envelope_wire", wire, material([0.25, 0.27, 0.32], lines=True))
            continue
        mesh = _mesh_from_corners(o3d, corners, part["color"])
        vis.scene.add_geometry("truck_" + part["name"], mesh, material(part["color"], part["alpha"]))

    # targets, coloured by warning state
    for i, target in enumerate(scene.targets):
        corners = box_corners(target.center_xyz, target.size_wlh, target.yaw)
        box = _mesh_from_corners(o3d, corners, target.color)
        vis.scene.add_geometry("target_%02d" % i, box, material(target.color, 0.88))
        edges = _lineset(o3d, [(corners[a], corners[b]) for a, b in BOX_EDGES],
                         [0.12, 0.12, 0.12], width=2.0)
        vis.scene.add_geometry("target_edge_%02d" % i, edges, material([0.12, 0.12, 0.12], lines=True))

    # trails
    for track, points in scene.trails.items():
        if len(points) < 2:
            continue
        segments = [((points[i][0], points[i][1], 0.15), (points[i + 1][0], points[i + 1][1], 0.15))
                    for i in range(len(points) - 1)]
        trail = _lineset(o3d, segments, [0.15, 0.15, 0.15], width=2.0)
        vis.scene.add_geometry("trail_" + str(track), trail, material([0.15, 0.15, 0.15], lines=True))

    cam = view or _default_view(scene, width, height)
    vis.setup_camera(55.0, cam["look_at"], cam["eye"], cam["up"])
    image = vis.render_to_image()
    o3d.io.write_image(str(out_path), image)
    del vis
    return str(out_path)


def _render_png_matplotlib(scene: SceneState, out_path: Path, width: int, height: int,
                           view: Optional[Dict[str, Any]]) -> str:
    """Fallback renderer: matplotlib 3D, used when Open3D cannot start a renderer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor("#fafafa")
    fig.patch.set_facecolor("#ffffff")

    for segment in ground_grid():
        ax.plot([segment[0][0], segment[1][0]], [segment[0][1], segment[1][1]],
                [0.0, 0.0], color=GRID_COLOR, lw=0.6, zorder=0)
    for name, segment in axis_segments().items():
        ax.plot([segment[0][0], segment[1][0]], [segment[0][1], segment[1][1]],
                [segment[0][2], segment[1][2]], color=AXIS_COLORS[name], lw=2.0)

    for side, polygon in scene.zones.items():
        ax.add_collection3d(Poly3DCollection([[(p[0], p[1], p[2]) for p in polygon]],
                                             facecolor=ZONE_COLORS[side], alpha=0.22,
                                             edgecolor=ZONE_COLORS[side]))

    def add_box(center, size, yaw, color, alpha):
        corners = box_corners(center, size, yaw)
        faces = [[corners[a], corners[b], corners[c]] for a, b, c in BOX_TRIANGLES]
        ax.add_collection3d(Poly3DCollection(faces, facecolor=color, alpha=alpha,
                                             edgecolor="0.15", linewidths=0.5))

    for part in truck_parts(scene.truck):
        add_box(part["center_xyz"], part["size_wlh"], part["yaw"], part["color"], part["alpha"])
    for target in scene.targets:
        add_box(target.center_xyz, target.size_wlh, target.yaw, target.color, 0.75)
    for track, points in scene.trails.items():
        if len(points) < 2:
            continue
        ax.plot([p[0] for p in points], [p[1] for p in points], [0.15] * len(points),
                color="0.2", lw=1.0)

    ax.set_xlabel("X forward (m)")
    ax.set_ylabel("Y left (m)")
    ax.set_zlabel("Z up (m)")
    ax.set_xlim(-8, 14)
    ax.set_ylim(-9, 9)
    ax.set_zlim(0, 8)
    ax.view_init(elev=26, azim=-118)
    ax.set_title("%s  t=%.1f s  state=%s  targets=%d"
                 % (scene.frame_id, scene.time_s, scene.warning_state, len(scene.targets)), fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return str(out_path)


def export_ply(scene: SceneState, out_path: str | Path) -> str:
    """Write the whole scene as an ASCII PLY with vertex colours (no display, no Open3D)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vertices: List[Point] = []
    colors: List[Tuple[float, float, float]] = []
    faces: List[Tuple[int, int, int]] = []

    def add_box(center, size, yaw, color):
        start = len(vertices)
        corners = box_corners(center, size, yaw)
        vertices.extend(corners)
        colors.extend([tuple(color)] * 8)
        faces.extend((start + a, start + b, start + c) for a, b, c in BOX_TRIANGLES)

    add_box(scene.truck["center_xyz"], scene.truck["size_wlh"], scene.truck["yaw"], TRUCK_COLOR)
    for target in scene.targets:
        add_box(target.center_xyz, target.size_wlh, target.yaw, target.color)
    for side, polygon in scene.zones.items():
        start = len(vertices)
        vertices.extend(polygon)
        colors.extend([ZONE_COLORS[side]] * len(polygon))
        faces.extend((start, start + i, start + i + 1) for i in range(1, len(polygon) - 1))

    with open(out_path, "w") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write("comment blind-spot-cv scene %s (truck frame, +X forward, +Y left, +Z up)\n"
                     % scene.frame_id)
        handle.write("element vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                     % len(vertices))
        handle.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        handle.write("element face %d\nproperty list uchar int vertex_indices\nend_header\n" % len(faces))
        for (x, y, z), (r, g, b) in zip(vertices, colors):
            handle.write("%.4f %.4f %.4f %d %d %d\n" % (x, y, z, int(r * 255), int(g * 255), int(b * 255)))
        for a, b, c in faces:
            handle.write("3 %d %d %d\n" % (a, b, c))
    return str(out_path)


# --------------------------------------------------------------------------------------
# Plotly: one frame for the page, a whole sequence for the HTML export
# --------------------------------------------------------------------------------------
def _box_mesh_arrays(targets: Sequence[SceneTarget], min_slots: int = 0) -> Dict[str, Any]:
    """All target boxes as one Mesh3d trace, padded so the vertex count is constant.

    A constant vertex count keeps Plotly animation frames compatible: every frame replaces
    the same trace with the same number of vertices. Padding vertices are drawn fully
    transparent, so they are invisible.
    """
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    ii: List[int] = []
    jj: List[int] = []
    kk: List[int] = []
    vertex_colors: List[str] = []
    hover: List[str] = []
    slots = max(len(targets), min_slots)
    for index in range(slots):
        base = len(xs)
        if index < len(targets):
            target = targets[index]
            corners = box_corners(target.center_xyz, target.size_wlh, target.yaw)
            color = target.color
            css = "rgba(%d,%d,%d,0.72)" % tuple(int(c * 255) for c in color)
            label = target.hover()
        else:
            corners = [(0.0, 0.0, -50.0)] * 8
            css = "rgba(0,0,0,0)"
            label = ""
        for x, y, z in corners:
            xs.append(x)
            ys.append(y)
            zs.append(z)
            vertex_colors.append(css)
            hover.append(label)
        for a, b, c in BOX_TRIANGLES:
            ii.append(base + a)
            jj.append(base + b)
            kk.append(base + c)
    return {"x": xs, "y": ys, "z": zs, "i": ii, "j": jj, "k": kk,
            "vertexcolor": vertex_colors, "hovertext": hover, "slots": slots}


def _trail_arrays(trails: Dict[str, List[List[float]]]) -> Dict[str, List[Any]]:
    """All trails as one line trace, separated by None so Plotly breaks the line."""
    xs: List[Optional[float]] = []
    ys: List[Optional[float]] = []
    zs: List[Optional[float]] = []
    text: List[Optional[str]] = []
    for track, points in trails.items():
        for x, y in points:
            xs.append(float(x))
            ys.append(float(y))
            zs.append(0.15)
            text.append(str(track))
        xs.append(None)
        ys.append(None)
        zs.append(None)
        text.append(None)
    return {"x": xs, "y": ys, "z": zs, "text": text}


def plotly_figure(scene: SceneState, height: int = 620, show_grid: bool = True,
                  camera_eye: Optional[Dict[str, float]] = None):
    """Interactive Plotly 3D figure of one frame (used by Page 5 and the HTML export)."""
    import plotly.graph_objects as go

    fig = go.Figure()
    parts = truck_parts(scene.truck)
    for part in parts:
        corners = box_corners(part["center_xyz"], part["size_wlh"], part["yaw"])
        fig.add_trace(go.Mesh3d(
            x=[p[0] for p in corners], y=[p[1] for p in corners], z=[p[2] for p in corners],
            i=[t[0] for t in BOX_TRIANGLES], j=[t[1] for t in BOX_TRIANGLES], k=[t[2] for t in BOX_TRIANGLES],
            color="rgb(%d,%d,%d)" % tuple(int(c * 255) for c in part["color"]),
            opacity=max(part["alpha"], 0.18),
            name=("truck envelope 10.0 x 2.55 x 3.8 m" if part["name"] == "envelope" else "truck " + part["name"]),
            hoverinfo="name", showlegend=True))

    for side, polygon in scene.zones.items():
        fig.add_trace(go.Mesh3d(
            x=[p[0] for p in polygon], y=[p[1] for p in polygon], z=[p[2] for p in polygon],
            i=[0, 0], j=[1, 2], k=[2, 3],
            color="rgb(%d,%d,%d)" % tuple(int(c * 255) for c in ZONE_COLORS[side]),
            opacity=0.35, name="%s blind-spot zone" % side, hoverinfo="name"))

    if show_grid:
        grid = ground_grid()
        gx: List[Optional[float]] = []
        gy: List[Optional[float]] = []
        gz: List[Optional[float]] = []
        for start, end in grid:
            gx.extend([start[0], end[0], None])
            gy.extend([start[1], end[1], None])
            gz.extend([0.0, 0.0, None])
        fig.add_trace(go.Scatter3d(x=gx, y=gy, z=gz, mode="lines", name="ground grid (2 m)",
                                   line=dict(color="rgba(150,152,158,0.55)", width=2), hoverinfo="skip"))

    boxes = _box_mesh_arrays(scene.targets, min_slots=1)  # an empty Mesh3d breaks the whole view
    fig.add_trace(go.Mesh3d(
        x=boxes["x"], y=boxes["y"], z=boxes["z"], i=boxes["i"], j=boxes["j"], k=boxes["k"],
        vertexcolor=boxes["vertexcolor"], text=boxes["hovertext"], hoverinfo="text",
        name="targets (%d)" % len(scene.targets), showlegend=True, opacity=1.0))

    trails = _trail_arrays(scene.trails)
    fig.add_trace(go.Scatter3d(x=trails["x"], y=trails["y"], z=trails["z"], mode="lines",
                               name="trajectory trails", text=trails["text"], hoverinfo="skip",
                               line=dict(color="rgba(60,60,60,0.85)", width=4)))

    if camera_eye is None:
        # Same framing rule as the offscreen render: the truck and the zones set the scale,
        # and the camera sits behind-right and above at a distance that fills the view.
        # Plotly's camera eye is in normalised scene units (the cube spans about -1..1), not
        # in metres: 1.9 is a comfortable three-quarter view, 1.25 is Plotly's default.
        direction = (-0.55, -0.80, 0.58)
        norm = math.sqrt(sum(component * component for component in direction))
        eye = {axis: direction[i] / norm * 2.35 for i, axis in enumerate("xyz")}
    else:
        eye = camera_eye
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=28, b=0),
        title="t = %.1f s · state %s" % (scene.time_s, scene.warning_state),
        scene=dict(
            xaxis=dict(title="X forward (m)", range=[-10.0, 16.0],
                       backgroundcolor="rgb(248,248,250)"),
            yaxis=dict(title="Y left (m)", range=[-11.0, 11.0],
                       backgroundcolor="rgb(248,248,250)"),
            zaxis=dict(title="Z up (m)", range=[0.0, 9.0], backgroundcolor="rgb(248,248,250)"),
            aspectmode="cube",
            camera=dict(eye=eye, up=dict(x=0, y=0, z=1),
                        center=dict(x=0, y=0, z=0)),
        ),
        legend=dict(orientation="h", y=-0.05, x=0),
    )
    return fig


def export_plotly_html(scenes: Sequence[SceneState], out_path: str | Path, height: int = 620,
                       include_plotlyjs: Any = "cdn") -> str:
    """Write the whole sequence as one interactive HTML with a frame slider and a play button."""
    import plotly.graph_objects as go

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not scenes:
        raise ValueError("export_plotly_html needs at least one frame")
    slots = max(1, max(len(scene.targets) for scene in scenes))  # 0 slots breaks Plotly
    fig = plotly_figure(scenes[0], height=height)
    # Replace the target-box and trail traces of the first frame with the padded version so
    # every animation frame has exactly the same trace shape.
    boxes = _box_mesh_arrays(scenes[0].targets, min_slots=slots)
    # plotly_figure() adds the target boxes and the trails last; the number of truck parts varies.
    box_trace, trail_trace = len(fig.data) - 2, len(fig.data) - 1
    fig.data[box_trace].x = boxes["x"]
    fig.data[box_trace].y = boxes["y"]
    fig.data[box_trace].z = boxes["z"]
    fig.data[box_trace].i = boxes["i"]
    fig.data[box_trace].j = boxes["j"]
    fig.data[box_trace].k = boxes["k"]
    fig.data[box_trace].vertexcolor = boxes["vertexcolor"]
    fig.data[box_trace].text = boxes["hovertext"]
    fig.data[box_trace].name = "targets"   # the count changes from frame to frame
    fig.update_layout(legend=dict(orientation="v", x=0, y=0.9))   # clear of the slider

    frames = []
    for index, scene in enumerate(scenes):
        frame_boxes = _box_mesh_arrays(scene.targets, min_slots=slots)
        frame_trails = _trail_arrays(scene.trails)
        frames.append(go.Frame(
            name=str(index),
            traces=[box_trace, trail_trace],
            layout=go.Layout(title_text="t = %.1f s · state %s" % (scene.time_s, scene.warning_state)),
            data=[
                go.Mesh3d(x=frame_boxes["x"], y=frame_boxes["y"], z=frame_boxes["z"],
                          i=frame_boxes["i"], j=frame_boxes["j"], k=frame_boxes["k"],
                          vertexcolor=frame_boxes["vertexcolor"], text=frame_boxes["hovertext"],
                          hoverinfo="text", opacity=1.0),
                go.Scatter3d(x=frame_trails["x"], y=frame_trails["y"], z=frame_trails["z"],
                             mode="lines", line=dict(color="rgba(60,60,60,0.85)", width=4),
                             hoverinfo="skip"),
            ],
        ))
    fig.frames = frames
    steps = [dict(method="animate", label="%.1f s" % scene.time_s,
                  args=[[str(index)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                           transition=dict(duration=0))])
             for index, scene in enumerate(scenes)]
    fig.update_layout(
        updatemenus=[dict(type="buttons", showactive=False, x=0.05, y=1.12, xanchor="left",
                          buttons=[dict(label="play", method="animate",
                                        args=[None, dict(frame=dict(duration=400, redraw=True),
                                                         fromcurrent=True)])])],
        sliders=[dict(active=0, steps=steps, x=0.18, len=0.78, currentvalue=dict(prefix="frame "))],
    )
    fig.write_html(str(out_path), include_plotlyjs=include_plotlyjs, auto_play=False)
    return str(out_path)


# --------------------------------------------------------------------------------------
# Video
# --------------------------------------------------------------------------------------
def render_video(scenes: Sequence[SceneState], out_path: str | Path, fps: int = 8,
                 width: int = 960, height: int = 540, backend: str = "auto") -> str:
    """Render every frame to a temporary PNG and stitch them into an MP4 with OpenCV."""
    import tempfile

    import cv2

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not scenes:
        raise ValueError("render_video needs at least one frame")
    writer = None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for index, scene in enumerate(scenes):
                png = Path(tmp) / ("frame_%04d.png" % index)
                render_png(scene, png, width=width, height=height, backend=backend)
                image = cv2.imread(str(png))
                if image is None:
                    raise RuntimeError("could not read the rendered frame %s" % png)
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps),
                                             (image.shape[1], image.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError("OpenCV could not open a video writer for %s" % out_path)
                writer.write(image)
    finally:
        if writer is not None:
            writer.release()
    return str(out_path)


def scenes_from_frames(frame_states: Iterable[Dict[str, Any]],
                       cfg: Optional[Dict[str, Any]] = None) -> List[SceneState]:
    """Convenience wrapper: a list of frame records -> a list of SceneStates."""
    cfg = cfg or load_scene_config()
    return [build_scene(state, cfg) for state in frame_states]
