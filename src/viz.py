"""Plotting helpers for sanity checks and the web explorer."""
from typing import Any, Dict, List, Optional

import cv2
import matplotlib
import numpy as np

from .truck_frame import (box_corners, footprint_corners, invert_T, project_box,
                          project_polyline_ground)
from .zones import build_zones, truck_body_polygon, visible_region

# BGR colors for OpenCV drawing, RGB (0..1) for matplotlib.
STATE_BGR = {"CLEAR": (170, 170, 170), "MONITOR": (0, 210, 255), "WARNING": (0, 140, 255),
             "CRITICAL": (0, 0, 255)}
STATE_RGB = {k: (v[2] / 255.0, v[1] / 255.0, v[0] / 255.0) for k, v in STATE_BGR.items()}
ZONE_BGR = {"left": (255, 160, 0), "right": (0, 200, 120)}
LIMIT = 20000


# Clip far-away projected points so OpenCV does not overflow.
def _pt(p) -> tuple:
    return int(np.clip(p[0], -LIMIT, LIMIT)), int(np.clip(p[1], -LIMIT, LIMIT))


def _rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def draw_frame_overlay(image_bgr: np.ndarray, frame: Dict[str, Any], cfg: Dict[str, Any],
                       draw_zones: bool = True, only_visible: bool = True) -> np.ndarray:
    """Draw blind-spot zones and ground-truth 3D boxes on a camera image."""
    # Work on a copy; camera matrices come from the frame record.
    img = image_bgr.copy()
    K = np.array(frame["K"])
    T_cam_truck = invert_T(np.array(frame["T_truck_cam"]))
    near = cfg["ground_truth"]["near_plane_m"]
    # Blind-spot zones projected on the road.
    if draw_zones:
        for side, verts in cfg["zones"].items():
            if side not in ZONE_BGR:
                continue
            for seg in project_polyline_ground(K, T_cam_truck, np.array(verts), 0.0, near):
                cv2.line(img, _pt(seg[0]), _pt(seg[1]), ZONE_BGR[side], 2, cv2.LINE_AA)
    # One 3D box and text label per vehicle, coloured by its warning state.
    for o in frame["gt_objects"]:
        if only_visible and not o["visible_in_camera"]:
            continue
        R = _rot_z(o["yaw"])
        corners = box_corners([o["pos_xy"][0], o["pos_xy"][1], o["center_z"]], o["size_wlh"], R)
        proj = project_box(K, T_cam_truck, corners, frame["image_size"], near)
        color = STATE_BGR[o["warning_state"]]
        for seg in proj["segments"]:
            cv2.line(img, _pt(seg[0]), _pt(seg[1]), color, 2, cv2.LINE_AA)
        if o["bbox_2d"] is not None:
            x1, y1, x2, y2 = o["bbox_2d"]
            label = "%s %s" % (o["class_name"], o["track_id"][-4:])
            if o["zone_visible"] != "none":
                label += " " + o["zone_visible"]
            if o["risk_ttc_sec"] is not None:
                label += " ttc %.1f" % o["risk_ttc_sec"]
            label += " [%s]" % o["motion_state"][0]
            cv2.putText(img, label, _pt((x1, max(y1 - 6, 14))), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(img, label, _pt((x1, max(y1 - 6, 14))), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        color, 1, cv2.LINE_AA)
    cv2.putText(img, "%s | %s | state %s" % (frame["scene"], frame["camera"], frame["gt_warning_state"]),
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, "%s | %s | state %s" % (frame["scene"], frame["camera"], frame["gt_warning_state"]),
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def plot_bev(frame: Dict[str, Any], cfg: Dict[str, Any], visibility: Optional[Dict[str, Any]] = None,
             ax=None, xlim=(-25.0, 25.0), ylim=(-12.0, 12.0)):
    """Bird's-eye view of the truck frame: forward is up, left is on the left."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))
    # Plot (y, x) so that forward points up. Truck body first, then the zones.
    zones = build_zones(cfg)
    body = truck_body_polygon(cfg)
    ax.add_patch(MplPolygon([(y, x) for x, y in body.exterior.coords], closed=True,
                            facecolor="#d9d9d9", edgecolor="#555555", label="truck body"))
    colors = {"left": "#ffa000", "right": "#00c878"}
    for side, poly in zones.items():
        ax.add_patch(MplPolygon([(y, x) for x, y in poly.exterior.coords], closed=True, fill=False,
                                edgecolor=colors[side], linewidth=1.5, linestyle="--",
                                label="%s zone" % side))
        if visibility is not None and side in visibility:
            region = visible_region(visibility[side], poly)
            geoms = [] if region.is_empty else (list(region.geoms) if hasattr(region, "geoms") else [region])
            for g in geoms:
                if g.geom_type == "Polygon":
                    ax.add_patch(MplPolygon([(y, x) for x, y in g.exterior.coords], closed=True,
                                            facecolor=colors[side], alpha=0.25, edgecolor="none"))
    # Camera position and viewing direction.
    T = np.array(frame["T_truck_cam"])
    cam_xy = T[:2, 3]
    axis = T[:2, :3] @ np.array([0.0, 0.0, 1.0])
    ax.plot(cam_xy[1], cam_xy[0], "k^", markersize=7)
    ax.arrow(cam_xy[1], cam_xy[0], 2.5 * axis[1], 2.5 * axis[0], head_width=0.4, color="k", length_includes_head=True)
    for o in frame["gt_objects"]:
        pts = np.array(o["footprint_xy"])
        color = STATE_RGB[o["warning_state"]]
        ax.add_patch(MplPolygon([(y, x) for x, y in pts], closed=True, facecolor=color,
                                alpha=0.75 if o["visible_in_camera"] else 0.25, edgecolor="k",
                                linestyle="--" if o["is_parked"] else "-"))
        if o["rel_vel_xy"] is not None:
            vx, vy = o["rel_vel_xy"]
            ax.arrow(o["pos_xy"][1], o["pos_xy"][0], vy, vx, head_width=0.35, color="k",
                     length_includes_head=True, alpha=0.6)
    ax.set_xlim(ylim[1], ylim[0])          # left positive y drawn on the left
    ax.set_ylim(xlim[0], xlim[1])
    ax.set_aspect("equal")
    ax.set_xlabel("y, left positive (m)")
    ax.set_ylabel("x, forward (m)")
    ax.set_title("%s | %s | t = %.2f s | state %s" % (frame["scene"], frame["camera"], frame["time_s"],
                                                        frame["gt_warning_state"]))
    ax.grid(alpha=0.3)
    return ax


def plot_visibility_coverage(cfg: Dict[str, Any], scene_visibility: Dict[str, Any], title: str = ""):
    """Union view of what each camera can see in the blind-spot zones for one scene."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    zones = build_zones(cfg)
    body = truck_body_polygon(cfg)
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.add_patch(MplPolygon([(y, x) for x, y in body.exterior.coords], closed=True,
                            facecolor="#d9d9d9", edgecolor="#555555"))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
    for ci, (cam, sides) in enumerate(sorted(scene_visibility.items())):
        for side, grid in sides.items():
            region = visible_region(grid, zones[side])
            geoms = [] if region.is_empty else (list(region.geoms) if hasattr(region, "geoms") else [region])
            for g in geoms:
                if g.geom_type == "Polygon":
                    ax.add_patch(MplPolygon([(y, x) for x, y in g.exterior.coords], closed=True,
                                            facecolor=palette[ci % len(palette)], alpha=0.35, edgecolor="none"))
        ax.plot([], [], color=palette[ci % len(palette)], linewidth=6, alpha=0.5, label=cam)
    for side, poly in zones.items():
        ax.add_patch(MplPolygon([(y, x) for x, y in poly.exterior.coords], closed=True, fill=False,
                                edgecolor="k", linestyle="--"))
    ax.set_xlim(6, -6)
    ax.set_ylim(-9, 7)
    ax.set_aspect("equal")
    ax.set_xlabel("y, left positive (m)")
    ax.set_ylabel("x, forward (m)")
    ax.set_title(title or "Camera coverage of the blind-spot zones")
    ax.legend(loc="lower center", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    return fig
