"""Split v2: deterministic dev/test split by scene.

Objective: maximise the minimum category coverage (track events per scenario category) over
both sides. Constraints, checked lexicographically before the objective:
  * night scenes in both dev and test (when at least two night scenes exist),
  * no test scene holds more than max_test_scene_event_share of the test event frames,
  * test contains at least one parked-dominant scene, flagged fa_subset (false-alarm subset,
    used only to report the false-alarm rate separately).
The search is exhaustive up to scenarios.exhaustive_max_scenes scenes and a seeded local search
beyond that, so the result is reproducible. Ties are resolved by the sorted scene names.
"""
import itertools
import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .provenance import REAL, require_real
from .scenarios import CATEGORIES

SPLIT_VERSION = "2"
MANIFEST_NAME = "split_manifest.json"
PREVIEW_NAME = "split_preview.json"
LEGACY_NAME = "split_manifest_v1.json"


def parked_dominant_scenes(summary: pd.DataFrame) -> List[str]:
    """Scenes whose parked event vehicles outnumber all other event vehicles together."""
    other = (summary["n_event_instances_moving"] + summary["n_event_instances_stopped"]
             + summary["n_event_instances_unknown"])
    return sorted(summary.loc[(summary["n_event_instances_parked"] > other)
                              & (summary["n_event_instances_parked"] > 0), "scene"])


def _score(test: Sequence[str], scenes: List[str], matrix: np.ndarray, night: np.ndarray,
           event_frames: np.ndarray, parked_dom: np.ndarray, max_share: float,
           feasible: Dict[str, bool]) -> Tuple[Tuple[int, int, int], Dict[str, bool]]:
    """Lexicographic score (constraints met, minimum coverage, balance) and the constraint report."""
    idx = {s: i for i, s in enumerate(scenes)}
    t = np.array([idx[s] for s in test])
    d = np.array([i for i in range(len(scenes)) if i not in set(t)])
    cov_test, cov_dev = matrix[t].sum(axis=0), matrix[d].sum(axis=0)
    active = matrix.sum(axis=0) > 0
    min_cov = int(min(cov_test[active].min(), cov_dev[active].min())) if active.any() else 0
    balance = int(np.minimum(cov_test, cov_dev)[active].sum()) if active.any() else 0
    ev_test = event_frames[t]
    report = {
        "night_in_both": bool(night[t].any() and night[d].any()),
        "max_test_scene_share": bool(ev_test.sum() > 0 and ev_test.max() / ev_test.sum() <= max_share),
        "parked_dominant_in_test": bool(parked_dom[t].any()),
    }
    met = sum(1 for k, v in report.items() if v and feasible[k])
    return (met, min_cov, balance), report


def choose_split(summary: pd.DataFrame, matrix: pd.DataFrame, cfg: Dict[str, Any]
                 ) -> Dict[str, Any]:
    """Pick the test scenes. summary needs scene, night, event-instance and n_event_frames columns,
    matrix is the scenario_matrix (scene x category)."""
    sc = cfg["scenarios"]
    scenes = sorted(summary["scene"])
    if len(scenes) < 2:
        raise ValueError("A dev/test split needs at least two scenes")
    mat = matrix.set_index("scene").loc[scenes][list(CATEGORIES)].to_numpy(dtype=int)
    info = summary.set_index("scene").loc[scenes]
    night = info["night"].to_numpy(dtype=bool)
    event_frames = info["n_event_frames"].to_numpy(dtype=float)
    pd_set = set(parked_dominant_scenes(summary))
    parked_dom = np.array([s in pd_set for s in scenes])
    n = len(scenes)
    n_test = min(cfg["split"]["n_test_scenes"], n - 1) if n <= sc["exhaustive_max_scenes"] \
        else int(round(cfg["split"]["test_fraction"] * n))
    n_test = max(1, min(n_test, n - 1))
    feasible = {"night_in_both": int(night.sum()) >= 2,
                "max_test_scene_share": n_test >= 2,
                "parked_dominant_in_test": bool(parked_dom.any())}

    def score(test):
        return _score(test, scenes, mat, night, event_frames, parked_dom,
                      sc["max_test_scene_event_share"], feasible)

    best: Optional[Tuple[Tuple[int, int, int], Tuple[str, ...]]] = None
    best_report: Dict[str, bool] = {}
    if n <= sc["exhaustive_max_scenes"]:
        method = "exhaustive"
        for test in itertools.combinations(scenes, n_test):
            key, rep = score(test)
            if best is None or key > best[0]:
                best, best_report = (key, test), rep
    else:
        method = "seeded_local_search"
        rng = random.Random(sc["seed"])
        current = tuple(sorted(rng.sample(scenes, n_test)))
        cur_key, cur_rep = score(current)
        best, best_report = (cur_key, current), cur_rep
        for _ in range(sc["local_search_iterations"]):
            out_s = rng.choice(current)
            in_s = rng.choice([s for s in scenes if s not in current])
            cand = tuple(sorted([s for s in current if s != out_s] + [in_s]))
            key, rep = score(cand)
            if key >= cur_key:
                current, cur_key, cur_rep = cand, key, rep
                if key > best[0]:
                    best, best_report = (key, cand), rep
    test = sorted(best[1])
    dev = [s for s in scenes if s not in test]
    fa = sorted(s for s in test if s in pd_set)
    return {"dev": dev, "test": test, "fa_subset": fa, "method": method, "n_scenes": n,
            "score": {"constraints_met": best[0][0], "min_category_coverage": best[0][1],
                      "balance": best[0][2]},
            "constraints": {k: {"satisfied": best_report[k], "feasible": feasible[k]} for k in best_report}}


def coverage_table(split: Dict[str, Any], matrix: pd.DataFrame) -> pd.DataFrame:
    """Track events per category in dev and test."""
    m = matrix.set_index("scene")[list(CATEGORIES)]
    return pd.DataFrame({"dev": m.loc[split["dev"]].sum(), "test": m.loc[split["test"]].sum()})


def save_split(out_dir: Path, split: Dict[str, Any], summary: pd.DataFrame, matrix: pd.DataFrame,
               cfg: Dict[str, Any], provenance: str, code_version: str) -> Path:
    """Write the split. Real data: the frozen split_manifest.json (an older manifest is moved to
    split_manifest_v1.json first). Synthetic data: split_preview.json, never the frozen name."""
    out_dir = Path(out_dir)
    payload = {
        "version": SPLIT_VERSION, "provenance": provenance, "code_version": code_version,
        "note": "Frozen dev/test split by scene. Tune on dev only; report results on test.",
        "dev": split["dev"], "test": split["test"], "fa_subset": split["fa_subset"],
        "method": split["method"], "score": split["score"], "constraints": split["constraints"],
        "seed": cfg["scenarios"]["seed"],
        "coverage": coverage_table(split, matrix).to_dict(),
        "night_scenes": sorted(summary.loc[summary["night"], "scene"]),
        "events_per_scene": {r["scene"]: int(r["n_event_instances"]) for _, r in summary.iterrows()},
    }
    if provenance == REAL:
        path = out_dir / MANIFEST_NAME
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("version") != SPLIT_VERSION:
                shutil.move(str(path), str(out_dir / LEGACY_NAME))
    else:
        path = out_dir / PREVIEW_NAME
    path.write_text(json.dumps(payload, indent=2))
    return path


def freeze_guard(path: Path, provenance: str) -> None:
    """Frozen split manifests may only be created from real data."""
    require_real(provenance, str(path))


def load_split(out_dir: Path) -> Optional[Dict[str, Any]]:
    """Read split_manifest.json (preferred) or split_preview.json. None when neither exists."""
    for name in (MANIFEST_NAME, PREVIEW_NAME):
        p = Path(out_dir) / name
        if p.exists():
            d = json.loads(p.read_text())
            if d.get("version") == SPLIT_VERSION:
                return d
    return None


def split_map(split: Dict[str, Any]) -> Dict[str, str]:
    """scene -> dev | test."""
    m = {s: "dev" for s in split["dev"]}
    m.update({s: "test" for s in split["test"]})
    return m
