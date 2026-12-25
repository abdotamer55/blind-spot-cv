"""Configuration loading."""
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "system_config.yaml"


GENERATED_CONFIGS = ("range_reliability.yaml", "baseline_thresholds.yaml")


def generated_config_path(name: str, config_dir: Optional[Path] = None) -> Path:
    """Location of a generated, frozen configuration file (written from real data only)."""
    return (Path(config_dir) if config_dir else DEFAULT_CONFIG.parent) / name


def deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge extra into base (extra wins) and return base."""
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Optional[Path] = None, include_generated: bool = True) -> Dict[str, Any]:
    """Load the main configuration and merge generated frozen files that exist next to it.

    The frozen files (range_reliability.yaml, baseline_thresholds.yaml) come from real data. Tests and
    synthetic runs pass include_generated=False so that they never depend on, or are changed by, them.
    """
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    for name in (GENERATED_CONFIGS if include_generated else ()):
        gen = path.parent / name
        if gen.exists():
            with open(gen, "r") as f:
                deep_merge(cfg, yaml.safe_load(f) or {})
    validate_config(cfg)
    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    """Fail early with a readable message if the configuration is inconsistent."""
    for key in ("dataset", "cameras", "auxiliary_cameras", "camera_side", "truck", "zones", "classes",
                "ground_truth", "split", "baseline_keypoints", "oracle", "scenarios"):
        if key not in cfg:
            raise KeyError("Missing configuration section: %s" % key)
    for cam in cfg["cameras"] + cfg["auxiliary_cameras"]:
        if cam not in cfg["camera_side"]:
            raise ValueError("Camera %s has no entry in camera_side" % cam)
    for cam in cfg["cameras"]:
        if cfg["camera_side"][cam] not in ("left", "right"):
            raise ValueError("camera_side must be 'left' or 'right' for primary camera %s" % cam)
    for cam in cfg["auxiliary_cameras"]:
        if cfg["camera_side"][cam] != "none":
            raise ValueError("camera_side must be 'none' for auxiliary camera %s" % cam)
    if set(cfg["cameras"]) & set(cfg["auxiliary_cameras"]):
        raise ValueError("A camera cannot be primary and auxiliary at the same time")
    for side in ("left", "right"):
        poly = cfg["zones"].get(side)
        if poly is None or len(poly) < 3:
            raise ValueError("Zone '%s' needs at least 3 vertices" % side)
    if cfg["truck"]["ground_offset_mode"] not in ("auto", "manual"):
        raise ValueError("truck.ground_offset_mode must be 'auto' or 'manual'")
