"""Step 0: the scenario table.

Counts, for every scenario category, how many scenes, frames and distinct vehicle tracks
(track events) the dataset really contains. Only primary cameras are used; auxiliary cameras
never count as blind-spot events. The effective sample size is the number of vehicle
instances, never the number of records.

Categories (thresholds in the configuration under 'scenarios'):
  lateral_passing   a moving track stays inside a zone for at least lateral_passing_min_frames
                    primary-camera frames with |relative x velocity| of at least
                    lateral_passing_min_rel_vx_mps
  rear_approaching  a moving track has a defined longitudinal TTC in some frame
  cut_in            a moving track has a defined lateral TTC while its lateral gap is at most
                    cut_in_max_gap_m
  parked_in_zone    a parked track is inside a zone
  stopped_in_zone   a stopped track is inside a zone
  night, rain       scene flags; track events are the distinct vehicles seen inside a zone in
                    such scenes, frames are all primary-camera frames of such scenes
"""
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

from .adapt_dataset import iter_frames, read_json
from .provenance import stamp_table

CATEGORIES = ("lateral_passing", "rear_approaching", "cut_in", "parked_in_zone",
              "stopped_in_zone", "night", "rain")


def _empty_category() -> Dict[str, Set]:
    return {"tracks": set(), "frames": set(), "keyframes": set(), "scenes": set()}


def collect_scenarios(adapted_dir: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Single pass over the primary-camera frames. Returns per-category sets and per-scene counts."""
    adapted_dir = Path(adapted_dir)
    manifest = read_json(adapted_dir / "manifest.json")
    summary = pd.read_csv(adapted_dir / "scene_summary.csv").set_index("scene")
    sc = cfg["scenarios"]
    cats = {c: _empty_category() for c in CATEGORIES}
    moving_vehicles: Dict[str, Set[str]] = defaultdict(set)
    event_frames: Dict[str, Set[str]] = defaultdict(set)
    zone_track_scenes: Dict[str, Set[str]] = defaultdict(set)
    primary_frames: Dict[str, List[Tuple[str, bool]]] = defaultdict(list)

    # Visit every primary-camera frame once and collect which tracks match which category.
    for scene in manifest["scenes"]:
        passing_frames: Dict[str, List[Tuple[str, bool]]] = defaultdict(list)
        for cam in manifest["cameras"]:
            for fr in iter_frames(adapted_dir, scene, cam):
                fid, key = fr["frame_id"], bool(fr["is_keyframe"])
                primary_frames[scene].append((fid, key))
                for o in fr["gt_objects"]:
                    if not o["visible_in_camera"]:
                        continue
                    track = o["track_id"]
                    in_zone = o["zone_visible"] != "none"
                    moving = o["motion_state"] == "moving"
                    if moving:
                        moving_vehicles[scene].add(track)
                    if in_zone:
                        event_frames[scene].add(fid)
                        zone_track_scenes[scene].add(track)
                    rel_vx = abs(o["rel_vel_xy"][0]) if o["rel_vel_xy"] else 0.0
                    if moving and in_zone and rel_vx >= sc["lateral_passing_min_rel_vx_mps"]:
                        passing_frames[track].append((fid, key))
                    # Categories decided from this single observation.
                    hits = []
                    if moving and o["longitudinal_ttc_sec"] is not None:
                        hits.append("rear_approaching")
                    if (moving and o["lateral_ttc_sec"] is not None and o["lateral_gap_m"] is not None
                            and o["lateral_gap_m"] <= sc["cut_in_max_gap_m"]):
                        hits.append("cut_in")
                    if in_zone and o["motion_state"] == "parked":
                        hits.append("parked_in_zone")
                    if in_zone and o["motion_state"] == "stopped":
                        hits.append("stopped_in_zone")
                    for h in hits:
                        c = cats[h]
                        c["tracks"].add((scene, track))
                        c["frames"].add(fid)
                        c["scenes"].add(scene)
                        if key:
                            c["keyframes"].add(fid)
        # Lateral passing needs a minimum number of frames, so it is decided after the scene is read.
        for track, frames in passing_frames.items():
            if len(frames) >= sc["lateral_passing_min_frames"]:
                c = cats["lateral_passing"]
                c["tracks"].add((scene, track))
                c["scenes"].add(scene)
                for fid, key in frames:
                    c["frames"].add(fid)
                    if key:
                        c["keyframes"].add(fid)
        # Night and rain are scene-level flags taken from the scene summary.
        for flag in ("night", "rain"):
            if bool(summary.loc[scene, flag]):
                c = cats[flag]
                c["scenes"].add(scene)
                c["tracks"].update((scene, t) for t in zone_track_scenes[scene])
                for fid, key in primary_frames[scene]:
                    c["frames"].add(fid)
                    if key:
                        c["keyframes"].add(fid)
    return {"categories": cats, "moving_vehicles": moving_vehicles, "event_frames": event_frames,
            "scenes": list(manifest["scenes"])}


def build_scenario_tables(collected: Dict[str, Any], cfg: Dict[str, Any], provenance: str
                          ) -> Dict[str, pd.DataFrame]:
    """scenario_table, scenario_matrix and moving_vehicles_per_scene as data frames."""
    min_events = cfg["scenarios"]["min_events"]
    cats, scenes = collected["categories"], collected["scenes"]
    rows = []
    for name in CATEGORIES:
        c = cats[name]
        rows.append({"category": name, "n_scenes": len(c["scenes"]), "n_frames": len(c["frames"]),
                     "n_keyframes": len(c["keyframes"]), "n_track_events": len(c["tracks"]),
                     "gap": len(c["tracks"]) < min_events})
    table = pd.DataFrame(rows)
    matrix = pd.DataFrame(0, index=scenes, columns=list(CATEGORIES))
    for name in CATEGORIES:
        for scene, _ in cats[name]["tracks"]:
            matrix.loc[scene, name] += 1
    matrix.index.name = "scene"
    moving = pd.DataFrame({"scene": scenes,
                           "n_moving_vehicle_instances": [len(collected["moving_vehicles"][s]) for s in scenes],
                           "n_event_frames": [len(collected["event_frames"][s]) for s in scenes]})
    return {"scenario_table": stamp_table(table, provenance),
            "scenario_matrix": stamp_table(matrix.reset_index(), provenance),
            "moving_vehicles_per_scene": stamp_table(moving, provenance)}


def scenario_heatmap(matrix: pd.DataFrame, provenance: str, path: Path) -> None:
    """Heat map of track events per scene and category."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = matrix.drop(columns=["provenance"]).set_index("scene")
    fig, ax = plt.subplots(figsize=(1.0 * len(data.columns) + 2, 0.45 * len(data) + 2))
    im = ax.imshow(data.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(data.columns)))
    ax.set_xticklabels(data.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(data.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, int(data.values[i, j]), ha="center", va="center", fontsize=8)
    ax.set_title("Track events per scene and scenario category [%s data]" % provenance)
    fig.colorbar(im, ax=ax, label="vehicle instances")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_scenario_outputs(adapted_dir: Path, out_dir: Path, cfg: Dict[str, Any], provenance: str
                           ) -> Dict[str, pd.DataFrame]:
    """Compute the scenario tables from the adapted frames and save them with the heat map."""
    collected = collect_scenarios(adapted_dir, cfg)
    tables = build_scenario_tables(collected, cfg, provenance)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / ("%s.csv" % name), index=False)
    scenario_heatmap(tables["scenario_matrix"], provenance, out_dir.parent / "figures" / "scenario_heatmap.png")
    return tables
