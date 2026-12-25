"""Minimal reader for the nuScenes JSON tables.

The official devkit is deliberately not required: it pins numpy < 2, which breaks the
default Colab environment. Only the tables needed for this project are loaded.
"""
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


class NuScenesTables:
    REQUIRED = ["scene", "sample", "sample_data", "ego_pose", "calibrated_sensor", "sensor",
                "sample_annotation", "instance", "category"]
    OPTIONAL = ["attribute", "visibility"]

    def __init__(self, dataroot, version: str = "v1.0-mini"):
        self.dataroot = Path(dataroot)
        self.version = version
        self.table_root = self.dataroot / version
        if not self.table_root.exists():
            raise FileNotFoundError("Dataset tables not found: %s" % self.table_root)
        self.tables: Dict[str, List[Dict[str, Any]]] = {}
        for name in self.REQUIRED:
            self.tables[name] = self._load(name, required=True)
        for name in self.OPTIONAL:
            self.tables[name] = self._load(name, required=False)
        self._index = {name: {r["token"]: r for r in recs} for name, recs in self.tables.items()}

        # Channel of every sample_data record, resolved through its calibrated sensor.
        self.channel_of_sd: Dict[str, str] = {}
        for sd in self.tables["sample_data"]:
            cs = self.get("calibrated_sensor", sd["calibrated_sensor_token"])
            self.channel_of_sd[sd["token"]] = self.get("sensor", cs["sensor_token"])["channel"]

        # Keyframe sample_data per (sample, channel) and annotations per sample.
        self.keyframe_sd: Dict[tuple, str] = {}
        for sd in self.tables["sample_data"]:
            if sd["is_key_frame"]:
                self.keyframe_sd[(sd["sample_token"], self.channel_of_sd[sd["token"]])] = sd["token"]
        self.anns_by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for ann in self.tables["sample_annotation"]:
            self.anns_by_sample[ann["sample_token"]].append(ann)

    # ------------------------------------------------------------------ basic access
    def _load(self, name: str, required: bool) -> List[Dict[str, Any]]:
        path = self.table_root / ("%s.json" % name)
        if not path.exists():
            if required:
                raise FileNotFoundError("Missing table file: %s" % path)
            return []
        with open(path, "r") as f:
            return json.load(f)

    def get(self, table: str, token: str) -> Dict[str, Any]:
        return self._index[table][token]

    def scenes(self) -> List[Dict[str, Any]]:
        return sorted(self.tables["scene"], key=lambda s: s["name"])

    def scene_samples(self, scene: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Keyframe samples of a scene in time order."""
        out = []
        token = scene["first_sample_token"]
        while token:
            s = self.get("sample", token)
            out.append(s)
            token = s["next"]
        return out

    def camera_chain(self, samples: List[Dict[str, Any]], channel: str) -> List[Dict[str, Any]]:
        """All camera sample_data of a scene (keyframes and sweeps) from the first to the last keyframe."""
        first = self.keyframe_sd[(samples[0]["token"], channel)]
        last = self.keyframe_sd[(samples[-1]["token"], channel)]
        chain = []
        token = first
        while True:
            sd = self.get("sample_data", token)
            chain.append(sd)
            if token == last:
                break
            token = sd["next"]
            if not token:
                raise RuntimeError("Camera chain for %s ends before the last keyframe" % channel)
        return chain

    # ------------------------------------------------------------------ annotation helpers
    def category_name(self, ann: Dict[str, Any]) -> str:
        inst = self.get("instance", ann["instance_token"])
        return self.get("category", inst["category_token"])["name"]

    def attribute_names(self, ann: Dict[str, Any]) -> List[str]:
        if not self.tables["attribute"]:
            return []
        return [self.get("attribute", t)["name"] for t in ann.get("attribute_tokens", [])]

    def visibility_level(self, ann: Dict[str, Any]) -> str:
        tok = ann.get("visibility_token", "")
        if tok and self.tables["visibility"]:
            return self.get("visibility", tok)["level"]
        return "unknown"

    def box_velocity(self, ann_token: str, max_time_diff: float = 1.5) -> np.ndarray:
        """Global-frame velocity of an annotation (same logic as the devkit box_velocity)."""
        cur = self.get("sample_annotation", ann_token)
        has_prev = cur["prev"] != ""
        has_next = cur["next"] != ""
        if not has_prev and not has_next:
            return np.array([np.nan, np.nan, np.nan])
        first = self.get("sample_annotation", cur["prev"]) if has_prev else cur
        last = self.get("sample_annotation", cur["next"]) if has_next else cur
        pos_diff = np.array(last["translation"]) - np.array(first["translation"])
        t_last = 1e-6 * self.get("sample", last["sample_token"])["timestamp"]
        t_first = 1e-6 * self.get("sample", first["sample_token"])["timestamp"]
        dt = t_last - t_first
        if has_next and has_prev:
            max_time_diff *= 2
        if dt > max_time_diff or dt <= 0:
            return np.array([np.nan, np.nan, np.nan])
        return pos_diff / dt
