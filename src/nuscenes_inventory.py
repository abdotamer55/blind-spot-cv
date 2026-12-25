"""Partial nuScenes trainval support.

Step A  metadata only: run the adaptation on all scenes without images, build the scenario table
        and greedily select scenes that fill the category gaps.
Step B  stream the blob archives and extract only the camera files of the selected scenes
        (primary and auxiliary camera chains, sweeps included). The archives are sequential gzip
        tar files, so this step reads every part end to end up to a byte limit. It is meant for the
        user's machine, not for a default Colab session.
Step C  inventory: map every camera sample_data to its local file and list the scenes whose camera
        chains are complete. Adaptation and validation only touch images of complete scenes.
"""
import json
import tarfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

import numpy as np
import pandas as pd

from .adapt_dataset import all_cameras, write_json
from .nuscenes_tables import NuScenesTables
from .scenarios import CATEGORIES

INVENTORY_NAME = "image_inventory.json"


class ConfigurationError(ValueError):
    """A required configuration value is missing."""


def require_trainval_config(cfg: Dict[str, Any], need_metadata: bool = False, need_blobs: bool = False) -> None:
    """Fail with a clear message when required trainval URLs are not configured."""
    tv = cfg["trainval"]
    if need_metadata and not tv.get("metadata_url"):
        raise ConfigurationError("trainval.metadata_url is not set. Copy the URL of v1.0-trainval_meta.tgz from "
                                 "https://www.nuscenes.org/nuscenes#download into configs/system_config.yaml.")
    if need_blobs and not tv.get("blob_urls"):
        raise ConfigurationError("trainval.blob_urls is empty. Copy the URLs of the v1.0-trainval0X_blobs.tgz parts "
                                 "from https://www.nuscenes.org/nuscenes#download into configs/system_config.yaml.")


# ------------------------------------------------------------------ Step A: greedy scene selection
def select_scenes(matrix: pd.DataFrame, n_scenes: int, target: int) -> List[str]:
    """Greedy, deterministic selection that fills category gaps.

    The gain of a scene is the sum over categories of the useful events it adds, each weighted by
    1 / (1 + coverage so far), so rare scenarios count more than frequent ones. Ties are broken by
    the scene name. Scenes without gain are not added.
    """
    m = matrix.set_index("scene")[list(CATEGORIES)].astype(float)
    have = pd.Series(0.0, index=m.columns)
    chosen: List[str] = []
    for _ in range(min(n_scenes, len(m))):
        best, best_gain = None, 0.0
        for scene in sorted(m.index):
            if scene in chosen:
                continue
            useful = np.minimum(m.loc[scene], np.maximum(target - have, 0.0))
            gain = float((useful / (1.0 + have)).sum())
            if gain > best_gain + 1e-12:
                best, best_gain = scene, gain
        if best is None:
            break
        chosen.append(best)
        have += m.loc[best]
    return chosen


# ------------------------------------------------------------------ Step B: streaming extraction
def needed_files(tables: NuScenesTables, scenes: Iterable[str], cfg: Dict[str, Any]) -> Set[str]:
    """Relative file names of all camera images (keyframes and sweeps) of the given scenes."""
    wanted: Set[str] = set()
    by_name = {s["name"]: s for s in tables.scenes()}
    for name in scenes:
        samples = tables.scene_samples(by_name[name])
        for channel in all_cameras(cfg):
            wanted.update(sd["filename"] for sd in tables.camera_chain(samples, channel))
    return wanted


class _CountingReader:
    """File-like wrapper that counts the compressed bytes read from a source."""

    def __init__(self, raw):
        self.raw, self.count = raw, 0

    def read(self, n: int = -1) -> bytes:
        data = self.raw.read(n)
        self.count += len(data)
        return data


def stream_extract(source: str, wanted: Set[str], dataroot: Path, max_gb: Optional[float] = None) -> Dict[str, Any]:
    """Extract only wanted members from one sequential gzip tar (local path or URL).

    Existing files are skipped, so the call can be repeated after an interruption. Reading stops
    when every wanted file is on disk or when max_gb compressed gigabytes were read.
    """
    dataroot = Path(dataroot)
    remaining = {w for w in wanted if not (dataroot / w).exists()}
    raw = urllib.request.urlopen(source) if source.startswith(("http://", "https://")) else open(source, "rb")
    reader = _CountingReader(raw)
    extracted, stopped = 0, "end_of_archive"
    limit = None if max_gb is None else max_gb * 1e9
    try:
        with tarfile.open(fileobj=reader, mode="r|gz") as tar:
            for member in tar:
                name = member.name.lstrip("./")
                if member.isfile() and name in remaining:
                    member.name = name
                    tar.extract(member, dataroot)
                    remaining.discard(name)
                    extracted += 1
                if not remaining:
                    stopped = "all_found"
                    break
                if limit is not None and reader.count >= limit:
                    stopped = "max_gb"
                    break
    finally:
        raw.close()
    return {"extracted": extracted, "remaining": len(remaining), "stopped": stopped,
            "gb_read": reader.count / 1e9}


# ------------------------------------------------------------------ Step C: inventory
def build_inventory(tables: NuScenesTables, dataroot: Path, scenes: Iterable[str], cfg: Dict[str, Any]
                    ) -> Dict[str, Any]:
    """Local file status of every camera chain; complete scenes have all images of all cameras."""
    dataroot = Path(dataroot)
    by_name = {s["name"]: s for s in tables.scenes()}
    inv: Dict[str, Any] = {"scenes": {}, "complete_scenes": []}
    for name in sorted(scenes):
        samples = tables.scene_samples(by_name[name])
        cams, complete = {}, True
        for channel in all_cameras(cfg):
            chain = tables.camera_chain(samples, channel)
            files = {sd["token"]: sd["filename"] for sd in chain}
            missing = [f for f in files.values() if not (dataroot / f).exists()]
            cams[channel] = {"n_sample_data": len(files), "n_present": len(files) - len(missing),
                             "files": files}
            complete &= not missing and bool(files)
        inv["scenes"][name] = {"complete": complete, "cameras": cams}
        if complete:
            inv["complete_scenes"].append(name)
    return inv


def write_inventory(path: Path, inv: Dict[str, Any]) -> Path:
    write_json(Path(path), inv, indent=None)
    return Path(path)


def load_complete_scenes(adapted_dir: Path) -> Optional[List[str]]:
    """Complete scenes from the inventory next to the adapted outputs, None when there is none."""
    p = Path(adapted_dir) / INVENTORY_NAME
    return json.loads(p.read_text())["complete_scenes"] if p.exists() else None
