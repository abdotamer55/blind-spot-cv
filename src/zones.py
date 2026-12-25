"""Blind-spot zones, camera visibility masks and per-object zone assessment."""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from shapely.geometry import Point, Polygon, box as shapely_box
from shapely.ops import unary_union

from .truck_frame import invert_T, transform_points

STATE_ORDER = {"CLEAR": 0, "MONITOR": 1, "WARNING": 2, "CRITICAL": 3}


def build_zones(cfg: Dict[str, Any]) -> Dict[str, Polygon]:
    return {side: Polygon(cfg["zones"][side]) for side in ("left", "right")}


def truck_body_polygon(cfg: Dict[str, Any]) -> Polygon:
    t = cfg["truck"]
    x_min = -t["rear_overhang_m"]
    x_max = t["length_m"] - t["rear_overhang_m"]
    hw = t["width_m"] / 2.0
    return Polygon([(x_min, -hw), (x_max, -hw), (x_max, hw), (x_min, hw)])


# ------------------------------------------------------------------ visibility masks
def compute_visibility(zone: Polygon, K: np.ndarray, T_truck_cam: np.ndarray,
                       image_size, cell: float, min_depth: float,
                       ref_height: float = 1.0) -> Dict[str, Any]:
    """Which cells of a zone polygon does a camera see (field of view only).

    A cell is visible when the point above its centre at height ref_height lies in front of
    the camera at least min_depth away and projects inside the image. A reference height
    inside the vehicle body is used instead of the road surface because cameras mounted at
    about 1.5 m cannot see the road next to the vehicle even though vehicles there are
    visible. Occlusion by the own vehicle body or by other objects is not modelled.
    """
    W, H = image_size
    minx, miny, maxx, maxy = zone.bounds
    nx = int(math.ceil((maxx - minx) / cell))
    ny = int(math.ceil((maxy - miny) / cell))
    xs = minx + (np.arange(nx) + 0.5) * cell
    ys = miny + (np.arange(ny) + 0.5) * cell
    XX, YY = np.meshgrid(xs, ys)                     # shape (ny, nx)
    inside = np.zeros((ny, nx), dtype=bool)
    for iy in range(ny):
        for ix in range(nx):
            inside[iy, ix] = zone.contains(Point(XX[iy, ix], YY[iy, ix]))
    pts = np.column_stack([XX.ravel(), YY.ravel(), np.full(XX.size, float(ref_height))])
    cam = transform_points(invert_T(T_truck_cam), pts)
    depth = cam[:, 2]
    safe = np.where(depth < 1e-9, 1e-9, depth)
    u = K[0, 0] * cam[:, 0] / safe + K[0, 2]
    v = K[1, 1] * cam[:, 1] / safe + K[1, 2]
    vis = (depth >= min_depth) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    visible = vis.reshape(ny, nx) & inside
    n_inside = int(inside.sum())
    return {
        "x_min": float(minx), "y_min": float(miny), "cell_m": float(cell), "nx": nx, "ny": ny,
        "ref_height_m": float(ref_height),
        "inside": inside.astype(int).tolist(), "visible": visible.astype(int).tolist(),
        "visible_fraction": float(visible.sum() / n_inside) if n_inside else 0.0,
    }


def visible_region(grid: Dict[str, Any], zone: Polygon):
    """Rebuild the visible part of a zone (a shapely geometry) from a stored visibility grid."""
    vis = np.asarray(grid["visible"], dtype=bool)
    c = grid["cell_m"]
    squares = []
    for iy, ix in zip(*np.nonzero(vis)):
        x0 = grid["x_min"] + ix * c
        y0 = grid["y_min"] + iy * c
        squares.append(shapely_box(x0, y0, x0 + c, y0 + c))
    if not squares:
        return Polygon()
    return unary_union(squares).intersection(zone)


# ------------------------------------------------------------------ per-object assessment
def _pick_zone(areas: Dict[str, float], min_overlap: float) -> str:
    side = max(areas, key=lambda s: areas[s])
    return side if areas[side] >= min_overlap else "none"


def _finite_velocity(rel_vel_xy: Optional[np.ndarray]) -> bool:
    return rel_vel_xy is not None and bool(np.all(np.isfinite(rel_vel_xy)))


def _lateral_part(footprint: Polygon, half_width: float, rel_vel_xy: Optional[np.ndarray]
                  ) -> Dict[str, Optional[float]]:
    """Gap to the truck side plane and the speed at which it shrinks (positive when closing)."""
    ymin, ymax = footprint.bounds[1], footprint.bounds[3]
    if ymin >= half_width:
        side, gap = 1.0, ymin - half_width
    elif ymax <= -half_width:
        side, gap = -1.0, -ymax - half_width
    else:
        return {"gap": None, "closing": None}
    closing = float(-side * rel_vel_xy[1]) if _finite_velocity(rel_vel_xy) else None
    return {"gap": float(gap), "closing": closing}


def _longitudinal_part(footprint: Polygon, zones: Dict[str, Polygon], margin: float,
                       rel_vel_xy: Optional[np.ndarray]) -> Dict[str, Optional[float]]:
    """Distance to the nearest zone x-boundary for a target inside a zone's conflict corridor.

    A target behind the zone approaches it when it is faster than the truck (rel_vx > 0). A
    target ahead of the zone approaches it when the truck is faster (rel_vx < 0).
    """
    fx0, fy0, fx1, fy1 = footprint.bounds
    for z in zones.values():
        zx0, zy0, zx1, zy1 = z.bounds
        if fy0 < zy0 - margin or fy1 > zy1 + margin:
            continue
        if fx1 < zx0:
            dist, sign = zx0 - fx1, 1.0
        elif fx0 > zx1:
            dist, sign = fx0 - zx1, -1.0
        else:
            continue
        closing = float(sign * rel_vel_xy[0]) if _finite_velocity(rel_vel_xy) else None
        return {"dist": float(dist), "closing": closing}
    return {"dist": None, "closing": None}


def assess_zone_relation(footprint: Polygon, rel_vel_xy: Optional[np.ndarray],
                         zones: Dict[str, Polygon], body: Polygon, motion_state: str,
                         gcfg: Dict[str, Any]) -> Dict[str, Any]:
    """Zone membership, lateral and longitudinal time to contact and the unified risk TTC.

    * zone / zone_distance_m: footprint overlap with the zone polygons and distance to the nearest.
    * overlaps_truck_body: the footprint overlaps the physical truck body. Such objects stay in
      the data but never get a TTC (same-lane traffic directly behind or ahead).
    * lateral_gap_m: distance in y to the truck side plane, None when the footprint overlaps the
      lateral extent of the truck (never 0.0).
    * lateral_ttc_sec: lateral gap / lateral closing speed, defined when the closing speed is at
      least min_closing_speed_mps and the zone is within monitor_distance_m.
    * longitudinal_ttc_sec: for targets outside the zone and inside its conflict corridor, the
      distance to the nearest zone x-boundary / closing speed along x.
    * risk_ttc_sec: minimum of the defined components within ttc_horizon_s, only for moving,
      stopped and unknown vehicles. It is not clamped.
    * ttc_na_reason: why risk_ttc_sec is None, with the precedence unknown_velocity,
      same_lane_overlap, parked_object, outside_conflict_path, diverging,
      insufficient_closing_speed, beyond_horizon.
    """
    areas = {s: footprint.intersection(z).area for s, z in zones.items()}
    zone = _pick_zone(areas, gcfg["zone_min_overlap_m2"])
    zone_distance = float(min(footprint.distance(z) for z in zones.values()))
    overlaps = footprint.intersection(body).area >= gcfg["body_overlap_min_m2"]
    half_width = body.bounds[3]
    min_closing = gcfg["min_closing_speed_mps"]
    velocity_known = _finite_velocity(rel_vel_xy)

    lat = _lateral_part(footprint, half_width, rel_vel_xy)
    lat_candidate = (not overlaps) and lat["gap"] is not None and zone_distance <= gcfg["monitor_distance_m"]
    lateral_ttc = None
    if lat_candidate and lat["closing"] is not None and lat["closing"] >= min_closing:
        lateral_ttc = float(lat["gap"] / lat["closing"])

    lon = {"dist": None, "closing": None}
    if zone == "none" and not overlaps:
        lon = _longitudinal_part(footprint, zones, gcfg["corridor_margin_m"], rel_vel_xy)
    lon_candidate = lon["dist"] is not None
    longitudinal_ttc = None
    if lon_candidate and lon["closing"] is not None and lon["closing"] >= min_closing and lon["dist"] > 0:
        longitudinal_ttc = float(lon["dist"] / lon["closing"])

    defined = [t for t in (lateral_ttc, longitudinal_ttc) if t is not None]
    risk, reason = None, None
    if not velocity_known:
        reason = "unknown_velocity"
    elif overlaps:
        reason = "same_lane_overlap"
    elif motion_state == "parked":
        reason = "parked_object"
    elif not (lat_candidate or lon_candidate):
        reason = "outside_conflict_path"
    elif defined:
        best = min(defined)
        if best <= gcfg["ttc_horizon_s"]:
            risk = best
        else:
            reason = "beyond_horizon"
    else:
        closings = [c for c, cand in ((lat["closing"], lat_candidate), (lon["closing"], lon_candidate))
                    if cand and c is not None]
        reason = "diverging" if closings and all(c < 0 for c in closings) else "insufficient_closing_speed"
    return {"zone": zone, "zone_distance_m": zone_distance, "overlaps_truck_body": bool(overlaps),
            "lateral_gap_m": lat["gap"], "closing_speed_mps": lat["closing"],
            "lateral_ttc_sec": lateral_ttc, "longitudinal_ttc_sec": longitudinal_ttc,
            "risk_ttc_sec": risk, "ttc_na_reason": reason}


def object_warning_state(visible_in_camera: bool, zone_visible: str, zone_distance: float,
                         risk_ttc: Optional[float], motion_state: str, gcfg: Dict[str, Any]
                         ) -> Tuple[str, str]:
    """Rule-based ground-truth level of one object: (capped state, uncapped state).

    Moving, stopped and unknown vehicles (unknown is treated like moving, conservatively):
      CRITICAL  visible and inside the zone with risk_ttc below critical_ttc_s
      WARNING   visible and inside the zone
      MONITOR   outside the zone, within monitor_distance_m and risk_ttc defined
      CLEAR     otherwise, and for vehicles the camera cannot see
    Parked vehicles never exceed MONITOR in the capped state. The uncapped state treats them as
    stationary vehicles without TTC: WARNING inside the visible zone, MONITOR when near, never
    CRITICAL.
    """
    if not visible_in_camera:
        return "CLEAR", "CLEAR"
    inside = zone_visible != "none"
    near = zone_distance <= gcfg["monitor_distance_m"]
    if motion_state == "parked":
        capped = "MONITOR" if (inside or near) else "CLEAR"
        uncapped = "WARNING" if inside else ("MONITOR" if near else "CLEAR")
        return capped, uncapped
    if inside:
        state = "CRITICAL" if (risk_ttc is not None and risk_ttc < gcfg["critical_ttc_s"]) else "WARNING"
    elif near and risk_ttc is not None:
        state = "MONITOR"
    else:
        state = "CLEAR"
    return state, state


def max_state(states: List[str]) -> str:
    if not states:
        return "CLEAR"
    return max(states, key=lambda s: STATE_ORDER[s])
