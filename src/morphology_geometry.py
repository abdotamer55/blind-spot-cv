"""Member 2: morphology on vehicle masks and camera geometry.

One frame goes through these steps for every detected vehicle:

    mask --refine_mask--> clean mask --contact_pixel--> (u, v) --pixel_to_ground--> road point
         --center_from_contact + class prior--> Box3D --Shapely overlap--> zone

Design decisions. Every one is revisable and is measured in src/morph_eval.py:

  D1 mask source  Real masks come from the detector (Detection.mask_path). Until a detector exists,
                  a filled bbox rectangle is used, which makes the anchor identical to the oracle
                  contact point. Simulated masks (with defects) live in morph_eval.py.
  D2 anchor       median column of the lowest band of the cleaned mask, at its bottom edge row.
  D3 footprint    class prior size (CLASS_PRIORS_WLH) and heading parallel to the truck x axis
                  (yaw = 0), because one mask does not give the heading.
  D4 clipped      a mask that touches the image bottom has no observed contact point, so the road
                  ray of its bottom row hits the ground too far away. The vehicle is flagged in
                  truncated_flags and its estimate is moved clipped_shift_m toward the camera. The
                  value (2 m) was chosen on dev scenes only, with leave-one-scene-out validation
                  (morph_eval.run_clipped_shift_cv). Alternatives 'contact' (no correction) and
                  'width' (depth from mask width) are kept for comparison.
  D5 ground       flat road, z = 0 in the truck frame (project convention).
"""
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import Polygon

from .oracle import center_from_contact
from .schemas import Box3D, Detection, MorphGeometryOutput
from .truck_frame import footprint_corners, pixel_to_ground
from .zones import build_zones

# (width, length, height) in metres. Assumed typical sizes, not measured on this data.
CLASS_PRIORS_WLH: Dict[str, Tuple[float, float, float]] = {
    "car": (1.9, 4.5, 1.5),
    "truck": (2.5, 8.0, 3.2),
    "bus": (2.55, 12.0, 3.3),
    "motorcycle": (0.8, 2.1, 1.5),
}


@dataclass
class MorphParams:
    open_px: int = 3                # opening kernel (removes speckle), pixels
    close_px: int = 9               # closing kernel (fills holes and gaps), pixels
    keep_largest: bool = True       # keep only the largest connected component
    band_frac: float = 0.05         # lowest band of the mask used for the anchor, share of mask height
    band_min_px: int = 3            # minimum band height in pixels
    clip_tol_px: float = 1.0        # contact row this close to the image bottom counts as clipped
    max_ray_range_m: float = 60.0   # ground points farther than this from the camera are rejected
    yaw_rad: float = 0.0            # assumed heading of every vehicle in the truck frame (D3)
    centre_model: str = "view_ray"  # 'view_ray' (oracle.py formula) | 'corner' (needs a known heading)
    clipped_policy: str = "shift"   # 'shift' move a clipped estimate toward the camera by clipped_shift_m
                                    # | 'contact' keep the clipped contact point | 'width' depth from mask width
    clipped_shift_m: float = 2.0    # metres toward the camera for the 'shift' policy (dev only, see morph_eval)
    corner_eps: float = 0.15        # softness of the corner sign when a face is almost square to the camera


@dataclass
class VehicleEstimate:
    label: str
    contact_uv: Tuple[float, float]
    ground_xy: List[float]          # road point under the contact pixel
    center_xy: List[float]          # estimated vehicle centre
    box: Box3D
    zone: str                       # left | right | none
    bottom_clipped: bool
    method: str = "contact"         # how the centre was found: contact | width


# ------------------------------------------------------------------ morphology
def refine_mask(mask: np.ndarray, open_px: int = 3, close_px: int = 9, keep_largest: bool = True) -> np.ndarray:
    """Clean a binary vehicle mask: opening, largest component, closing. Returns a bool array.

    Opening removes speckle and thin spurs. Keeping the largest component drops detached blobs.
    Closing fills holes and small gaps. OpenCV does not erode at the image border, so a mask that
    touches the image edge keeps its edge rows.
    """
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if m.sum() == 0:
        return m.astype(bool)
    if open_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if keep_largest and m.sum() > 0:
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n > 2:
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m = (labels == best).astype(np.uint8)
    if close_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m.astype(bool)


def mask_from_bbox(bbox_xyxy: Sequence[float], image_hw: Tuple[int, int]) -> np.ndarray:
    """Filled rectangle used as a stand-in mask when no real mask exists (D1)."""
    h, w = image_hw
    x1, y1, x2, y2 = bbox_xyxy
    xa, xb = int(max(0, np.floor(x1))), int(min(w, np.ceil(x2)))
    ya, yb = int(max(0, np.floor(y1))), int(min(h, np.ceil(y2)))
    m = np.zeros((h, w), dtype=bool)
    if xb > xa and yb > ya:
        m[ya:yb, xa:xb] = True
    return m


# ------------------------------------------------------------------ anchor
def contact_pixel(mask: np.ndarray, band_frac: float = 0.05, band_min_px: int = 3,
                  clip_tol_px: float = 1.0, image_h: Optional[int] = None,
                  x_offset: int = 0, y_offset: int = 0) -> Optional[Tuple[float, float, bool]]:
    """Anchor pixel of a mask: (u, v, bottom_clipped), or None for an empty mask.

    v is the bottom edge of the lowest mask row and u the median column of the lowest band, so the
    pixel follows the same convention as a 2D box bottom edge (y2). When the mask is a crop of the
    image, pass the full image height and the crop offsets so the result is in image coordinates.
    """
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    h = image_h if image_h is not None else mask.shape[0]
    v_max, v_min = int(ys.max()), int(ys.min())
    band = max(band_min_px, int(round(band_frac * (v_max - v_min + 1))))
    sel = ys > v_max - band
    u = float(np.median(xs[sel])) + 0.5 + x_offset
    v = float(v_max + 1 + y_offset)
    return u, v, bool(v >= h - clip_tol_px)


# ------------------------------------------------------------------ geometry
def center_from_extreme_corner(contact_xy: Sequence[float], cam_forward_xy: Sequence[float], yaw: float,
                               length: float, width: float, eps: float = 0.15) -> np.ndarray:
    """Vehicle centre from the lowest visible road point, for a box with known heading and size.

    With a horizontal optical axis the lowest image point of the box is the bottom corner with the
    smallest depth, so it is the extreme point of the footprint in the direction d of the optical
    axis (projected on the road). The centre is then half a length along the heading and half a
    width across it, each with the sign of its component of d. When a face is almost square to the
    camera (|component| below eps) the contact is the middle of that face and the shift fades to 0.
    """
    d = np.asarray(cam_forward_xy, dtype=float)
    d = d / max(float(np.hypot(d[0], d[1])), 1e-9)
    h = np.array([math.cos(yaw), math.sin(yaw)])
    hp = np.array([-math.sin(yaw), math.cos(yaw)])
    s1 = float(np.clip(d @ h / eps, -1.0, 1.0))
    s2 = float(np.clip(d @ hp / eps, -1.0, 1.0))
    return np.asarray(contact_xy, dtype=float) + s1 * 0.5 * length * h + s2 * 0.5 * width * hp


def center_from_width(u_min: float, u_max: float, K: np.ndarray, T_truck_cam: np.ndarray, yaw: float,
                      length: float, width: float) -> np.ndarray:
    """Vehicle centre from the horizontal extent of its mask, for masks whose contact point is not visible.

    A box seen along a ray with ground direction n has an apparent width L|h . n_perp| + W|h_perp . n_perp|.
    That width spans (u_max - u_min) pixels at optical-axis depth z = fx * w_app * sec(theta) / w_px, where
    theta is the angle of the mask centre column. The centre lies at c + z (f + x_n r) on the road plane,
    with f and r the horizontal forward and right unit vectors of the camera and x_n = (u_c - cx) / fx.
    """
    R = T_truck_cam[:3, :3]
    f = R[:2, 2] / max(float(np.hypot(*R[:2, 2])), 1e-9)
    r = R[:2, 0] / max(float(np.hypot(*R[:2, 0])), 1e-9)
    x_n = (0.5 * (u_min + u_max) - K[0, 2]) / K[0, 0]
    n = f + x_n * r
    n = n / float(np.hypot(*n))
    perp = np.array([-n[1], n[0]])
    h = np.array([math.cos(yaw), math.sin(yaw)])
    hp = np.array([-math.sin(yaw), math.cos(yaw)])
    w_app = length * abs(float(h @ perp)) + width * abs(float(hp @ perp))
    z = K[0, 0] * w_app * math.sqrt(1.0 + x_n * x_n) / max(u_max - u_min, 1.0)
    return T_truck_cam[:2, 3] + z * (f + x_n * r)


def _centre(g_xy: np.ndarray, T_truck_cam: np.ndarray, heading: float, length: float, width: float,
            p: "MorphParams") -> np.ndarray:
    cam_xy = T_truck_cam[:2, 3]
    fwd = T_truck_cam[:2, :3] @ np.array([0.0, 0.0, 1.0])
    if p.centre_model == "view_ray" or float(np.hypot(*fwd)) < 1e-6:
        return center_from_contact(g_xy, cam_xy, heading, length, width)
    return center_from_extreme_corner(g_xy, fwd, heading, length, width, p.corner_eps)


def pick_zone(footprint: Polygon, zones: Dict[str, Polygon], min_overlap_m2: float) -> str:
    """Zone with the largest overlap, 'none' when the overlap is below the threshold."""
    areas = {side: footprint.intersection(zones[side]).area for side in ("left", "right")}
    side = max(areas, key=lambda s: areas[s])
    return side if areas[side] >= min_overlap_m2 else "none"


def estimate_vehicle(K: np.ndarray, T_truck_cam: np.ndarray, mask: np.ndarray, label: str,
                     cfg: Dict[str, Any], params: Optional[MorphParams] = None,
                     zones: Optional[Dict[str, Polygon]] = None, refine: bool = True,
                     yaw: Optional[float] = None) -> Optional[VehicleEstimate]:
    """Mask to vehicle estimate. None when the mask is empty or its ray misses the road."""
    p = params or MorphParams()
    full = np.asarray(mask) > 0
    if not full.any():
        return None
    # Work on a padded crop of the mask: same result as the full image, much faster.
    rows, cols = np.flatnonzero(full.any(axis=1)), np.flatnonzero(full.any(axis=0))
    pad = max(p.open_px, p.close_px) + 2
    y0, y1 = max(0, int(rows[0]) - pad), min(full.shape[0], int(rows[-1]) + 1 + pad)
    x0, x1 = max(0, int(cols[0]) - pad), min(full.shape[1], int(cols[-1]) + 1 + pad)
    crop = full[y0:y1, x0:x1]
    m = refine_mask(crop, p.open_px, p.close_px, p.keep_largest) if refine else crop
    anchor = contact_pixel(m, p.band_frac, p.band_min_px, p.clip_tol_px, full.shape[0], x0, y0)
    if anchor is None:
        return None
    u, v, clipped = anchor
    g = pixel_to_ground(K, T_truck_cam, u, v, 0.0)
    if g is None:
        return None
    cam_xy = T_truck_cam[:2, 3]
    if float(np.hypot(g[0] - cam_xy[0], g[1] - cam_xy[1])) > p.max_ray_range_m:
        return None
    w, l, h = CLASS_PRIORS_WLH.get(label, CLASS_PRIORS_WLH["car"])
    heading = p.yaw_rad if yaw is None else float(yaw)
    method = "contact"
    c = _centre(g[:2], T_truck_cam, heading, l, w, p)
    if clipped and p.clipped_policy == "width":
        cols = np.flatnonzero(m.any(axis=0))
        u_min, u_max = float(x0 + cols[0]), float(x0 + cols[-1] + 1)
        if u_min > 0.5 and u_max < full.shape[1] - 0.5:            # not cut by the left or right edge
            c = center_from_width(u_min, u_max, K, T_truck_cam, heading, l, w)
            method = "width"
    if clipped and p.clipped_policy == "shift" and p.clipped_shift_m:
        toward = np.asarray(cam_xy, dtype=float) - np.asarray(c, dtype=float)
        c = np.asarray(c, dtype=float) + p.clipped_shift_m * toward / max(float(np.hypot(*toward)), 1e-9)
        method = "shift"
    box = Box3D([float(c[0]), float(c[1]), h / 2.0], [w, l, h], float(heading), label)
    fp = Polygon(footprint_corners(c, (w, l, h), heading))
    zone = pick_zone(fp, zones or build_zones(cfg), cfg["ground_truth"]["zone_min_overlap_m2"])
    return VehicleEstimate(label, (u, v), [float(g[0]), float(g[1])], [float(c[0]), float(c[1])],
                           box, zone, clipped, method)


# ------------------------------------------------------------------ one frame
def _get(obj: Any, key: str) -> Any:
    return obj[key] if isinstance(obj, dict) else getattr(obj, key)


def _load_mask(det: Detection, mask: Optional[np.ndarray], image_hw: Tuple[int, int],
               mask_root: Optional[Path]) -> np.ndarray:
    if mask is not None:
        return np.asarray(mask) > 0
    if det.mask_path:
        path = Path(det.mask_path)
        if not path.is_absolute() and mask_root is not None:
            path = Path(mask_root) / path
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            return img > 0
    return mask_from_bbox(det.bbox_xyxy, image_hw)


def process_frame_with_meta(frame: Any, detections: Sequence[Detection], cfg: Dict[str, Any],
                            params: Optional[MorphParams] = None,
                            masks: Optional[Sequence[Optional[np.ndarray]]] = None,
                            refine: bool = True, mask_root: Optional[Path] = None
                            ) -> Tuple[MorphGeometryOutput, List[int], List[int]]:
    """Run the module on one frame. Returns (output, kept detection indices, dropped indices).

    The four output lists are parallel: entry i of each belongs to the same vehicle, which is
    detection kept[i]. A detection is dropped when its mask is empty or its ray misses the road
    (for example a box above the horizon).
    """
    K = np.array(_get(frame, "K"), dtype=float)
    T = np.array(_get(frame, "T_truck_cam"), dtype=float)
    w, h = _get(frame, "image_size")
    zones = build_zones(cfg)
    points: List[List[float]] = []
    flags: List[bool] = []
    boxes: List[Box3D] = []
    hits: List[str] = []
    kept: List[int] = []
    dropped: List[int] = []
    for i, det in enumerate(detections):
        mask = _load_mask(det, masks[i] if masks is not None else None, (int(h), int(w)), mask_root)
        est = estimate_vehicle(K, T, mask, det.label, cfg, params, zones, refine)
        if est is None:
            dropped.append(i)
            continue
        kept.append(i)
        points.append(est.ground_xy)
        flags.append(bool(det.truncated or est.bottom_clipped))
        boxes.append(est.box)
        hits.append(est.zone)
    out = MorphGeometryOutput(_get(frame, "frame_id"), points, flags, boxes, hits)
    return out, kept, dropped


def process_frame(frame: Any, detections: Sequence[Detection], cfg: Dict[str, Any],
                  params: Optional[MorphParams] = None,
                  masks: Optional[Sequence[Optional[np.ndarray]]] = None,
                  refine: bool = True, mask_root: Optional[Path] = None) -> MorphGeometryOutput:
    """The module's public entry point: one frame in, a MorphGeometryOutput out."""
    return process_frame_with_meta(frame, detections, cfg, params, masks, refine, mask_root)[0]


# ------------------------------------------------------------------ adapter for run_full_oracle
def make_geometry_fn(cfg: Dict[str, Any], params: Optional[MorphParams] = None):
    """geometry_fn(K, T_truck_cam, bbox_xyxy, label) -> (x, y) of the vehicle centre.

    Matches the signature that oracle.run_full_oracle expects. It uses the box bottom centre as the
    anchor (a rectangle mask has no morphology to apply), then the same footprint model as above.
    """
    p = params or MorphParams()

    def geometry_fn(K: np.ndarray, T_truck_cam: np.ndarray, bbox_xyxy: Sequence[float], label: str):
        x1, _, x2, y2 = bbox_xyxy
        g = pixel_to_ground(np.asarray(K), np.asarray(T_truck_cam), 0.5 * (x1 + x2), y2, 0.0)
        if g is None:
            return (float("nan"), float("nan"))
        w, l, _ = CLASS_PRIORS_WLH.get(label, CLASS_PRIORS_WLH["car"])
        c = _centre(g[:2], np.asarray(T_truck_cam, dtype=float), p.yaw_rad, l, w, p)
        return (float(c[0]), float(c[1]))

    return geometry_fn
