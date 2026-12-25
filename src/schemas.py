"""Data contracts shared by all modules.

The first two dataclasses (GTObject, AdaptedFrame) are produced by the data adaptation
module. The remaining ones describe the outputs of the downstream modules. Every
dataclass converts to plain JSON types with to_dict().
"""
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

WARNING_STATES = ("CLEAR", "MONITOR", "WARNING", "CRITICAL")
ZONE_NAMES = ("left", "right", "none")
MOTION_STATES = ("moving", "stopped", "parked", "unknown")
MOTION_SOURCES = ("attribute", "ground_speed", "none")
CAMERA_ROLES = ("primary", "auxiliary", "geometry_test")
TTC_NA_REASONS = ("insufficient_closing_speed", "outside_conflict_path", "diverging",
                  "same_lane_overlap", "unknown_velocity", "beyond_horizon", "parked_object")
SCHEMA_VERSION = "2.0"


@dataclass
class Box3D:
    """Oriented 3D box in the truck frame. yaw is rotation about +Z in radians."""
    center_xyz: List[float]
    size_wlh: List[float]
    yaw: float
    label: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GTObject:
    """Ground-truth description of one annotated vehicle, as seen from one camera frame."""
    track_id: str                      # dataset instance token, constant over a scene
    class_name: str                    # car | truck | bus | motorcycle
    category_name: str                 # original dataset category
    attributes: List[str]
    is_parked: bool                    # equals motion_state == "parked"
    nusc_visibility: str               # dataset visibility bin, e.g. 'v80-100'
    num_lidar_pts: int
    pos_xy: List[float]                # box centre in the truck frame
    center_z: float
    size_wlh: List[float]
    yaw: float
    footprint_xy: List[List[float]]    # 4 ground corners in the truck frame
    range_m: float
    rel_vel_xy: Optional[List[float]]  # velocity relative to the truck frame, None if unavailable
    zone: str                          # left | right | none (geometric overlap with the full zone)
    zone_visible: str                  # same, restricted to the part of the zone this camera sees
    zone_distance_m: float             # distance from the footprint to the nearest zone polygon
    lateral_gap_m: Optional[float]     # gap to the truck side plane, None if the target overlaps the truck width
    closing_speed_mps: Optional[float] # lateral speed towards the truck side, None if unavailable
    ttc_sec: Optional[float]           # DEPRECATED alias of lateral_ttc_sec, kept for v1 readers
    visible_in_camera: bool
    bbox_2d: Optional[List[float]]     # clipped [x1, y1, x2, y2] in pixels
    truncation: float                  # fraction of the projected 3D box outside the image
    truncated: bool
    warning_state: str                 # rule-based ground-truth state, parked vehicles capped at MONITOR
    is_interpolated: bool              # True for camera sweeps (ground truth interpolated in time)
    annotation_token: Optional[str]
    # ---- schema v2
    motion_state: str                  # moving | stopped | parked | unknown
    motion_state_source: str           # attribute | ground_speed | none
    world_speed_mps: Optional[float]   # speed in the world frame from the global box velocity
    lateral_ttc_sec: Optional[float]   # gap to the truck side plane / lateral closing speed
    longitudinal_ttc_sec: Optional[float]  # distance to the zone x-boundary / closing speed along x
    risk_ttc_sec: Optional[float]      # min of the defined components within the horizon, not clamped
    ttc_na_reason: Optional[str]       # None when risk_ttc_sec is defined
    overlaps_truck_body: bool          # footprint overlaps the physical truck body
    bottom_clipped: bool               # the 2D box bottom touches the image bottom edge
    range_reliable: Optional[bool]     # set by the reliability pass, None until then
    warning_state_uncapped: str        # parked vehicles treated as stationary vehicles without TTC

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AdaptedFrame:
    """One camera image with calibration and ground truth in the virtual truck frame."""
    frame_id: str
    dataset: str
    scene: str
    camera: str
    side: str                          # left | right | none (auxiliary cameras)
    frame_index: int
    timestamp_us: int
    time_s: float                      # seconds since the first keyframe of the scene
    is_keyframe: bool
    image_path: str                    # relative to the dataset root
    image_size: List[int]              # [width, height]
    K: List[List[float]]
    T_truck_cam: List[List[float]]     # camera -> truck, 4x4
    camera_height_m: float
    split: str                         # dev | test | unassigned
    ego_speed_mps: Optional[float]
    gt_objects: List[GTObject]
    gt_warning_state: str
    zone_occupied: Dict[str, bool]     # a visible target is inside the visible part of each zone
    visibility_key: str                # key into visibility_masks.json: '<scene>|<camera>'
    # ---- schema v2
    camera_role: str                   # primary | auxiliary | geometry_test
    is_flipped: bool                   # True for horizontally mirrored augmentation records (dev only)
    zone_occupied_moving: Dict[str, bool]   # visible vehicles with motion_state == moving
    zone_occupied_stopped: Dict[str, bool]  # visible vehicles with motion_state == stopped
    zone_occupied_parked: Dict[str, bool]   # visible vehicles with motion_state == parked
    gt_warning_state_uncapped: str     # frame maximum of warning_state_uncapped
    fa_subset: bool = False            # scene belongs to the false-alarm subset of the test split

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def gt_object_from_dict(d: Dict[str, Any]) -> GTObject:
    """Build a GTObject from a JSON record. Unknown or missing keys raise TypeError."""
    return GTObject(**d)


def frame_from_dict(d: Dict[str, Any]) -> AdaptedFrame:
    d = dict(d)
    d["gt_objects"] = [gt_object_from_dict(o) for o in d["gt_objects"]]
    return AdaptedFrame(**d)


# ----------------------------------------------------------------------------------
# Contracts of downstream modules (owned by the other members).
# ----------------------------------------------------------------------------------
@dataclass
class Detection:
    """Output of the detector for one object in one image."""
    label: str
    score: float
    bbox_xyxy: List[float]
    mask_path: Optional[str] = None
    truncated: bool = False
    gt_track_id: Optional[str] = None  # only set for oracle detections

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MorphGeometryOutput:
    frame_id: str
    ground_points_xy: List[List[float]]
    truncated_flags: List[bool]
    vehicle_3d_boxes: List[Box3D]
    zone_hits: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrackedTarget:
    track_id: int
    label: str
    pos_xy: List[float]
    vel_xy: List[float]
    box_3d: Box3D
    zone: str
    lateral_gap_m: Optional[float]
    truncated: bool
    ttc_sec: Optional[float]                       # deprecated alias of lateral_ttc_sec
    motion_state: str = "unknown"                  # moving | stopped | parked | unknown (schema v2)
    lateral_ttc_sec: Optional[float] = None        # schema v2
    longitudinal_ttc_sec: Optional[float] = None   # schema v2
    risk_ttc_sec: Optional[float] = None           # schema v2, min of the defined components

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WarningDecision:
    frame_id: str
    state: str
    state_probs: Dict[str, float]
    active_zones: List[str]
    min_ttc_sec: Optional[float]
    target_ids: List[int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ----------------------------------------------------------------------------------
# Mock builders used to create fixtures so that every member can start in parallel.
# The values are illustrative only and carry no meaning.
# ----------------------------------------------------------------------------------
def mock_morph_geometry_output() -> MorphGeometryOutput:
    box = Box3D([-3.2, 2.9, 0.75], [1.9, 4.5, 1.5], 0.02, "car")
    return MorphGeometryOutput("mock_frame_0001", [[-3.4, 3.1]], [False], [box], ["left"])


def mock_tracked_target() -> TrackedTarget:
    box = Box3D([-3.2, 2.9, 0.75], [1.9, 4.5, 1.5], 0.02, "car")
    return TrackedTarget(1, "car", [-3.2, 2.9], [0.5, -0.8], box, "left", 1.6, False, 2.0,
                         "moving", 2.0, None, 2.0)


def mock_warning_decision() -> WarningDecision:
    probs = {"CLEAR": 0.05, "MONITOR": 0.15, "WARNING": 0.6, "CRITICAL": 0.2}
    return WarningDecision("mock_frame_0001", "WARNING", probs, ["left"], 2.0, [1])
