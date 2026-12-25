"""Member 4: time to collision, warning models and evaluation.

Two models turn tracked targets into CLEAR / MONITOR / WARNING / CRITICAL:

* rule FSM (the baseline): the rules of the ground truth applied to the tracked targets, with
  dwell/hysteresis (K frames to escalate, M frames to de-escalate);
* Markov model (HMM): a 4x4 transition matrix from the dev ground-truth sequences, emission
  probabilities of (zone, TTC bucket, gap bucket) from the system outputs on dev, Laplace
  smoothing, forward filtering.

K and M are tuned on dev only and frozen; the test scenes are then run once.
Blueprint: sections 1 (rules), 5 (Member 4) and 7 (metrics).
"""
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .schemas import WARNING_STATES, WarningDecision
from .truck_frame import footprint_corners
from .zones import build_zones, object_warning_state
from shapely.geometry import Polygon

TTC_MIN, TTC_MAX = 0.5, 10.0
LEVEL = {s: i for i, s in enumerate(WARNING_STATES)}

Records = Dict[Tuple[str, str], List[Dict[str, Any]]]      # (scene, camera) -> per-frame records


# ------------------------------------------------------------------ time to collision
def ttc(lateral_gap: Optional[float], closing_rate: Optional[float], min_closing: float = 0.1) -> Optional[float]:
    """Gap / closing speed, clamped to [0.5, 10] s. None for diverging or (nearly) static targets."""
    if lateral_gap is None or closing_rate is None or closing_rate < min_closing:
        return None
    return float(np.clip(lateral_gap / closing_rate, TTC_MIN, TTC_MAX))


def clamp_ttc(value: Optional[float]) -> Optional[float]:
    return None if value is None else float(np.clip(value, TTC_MIN, TTC_MAX))


# ------------------------------------------------------------------ from targets to one frame
def target_state(target: Dict[str, Any], zones, gcfg) -> Tuple[str, float]:
    """(rule-based state, distance to the nearest zone) of one tracked target."""
    box = target["box_3d"]
    footprint = Polygon(footprint_corners(target["pos_xy"], box["size_wlh"], box["yaw"]))
    distance = float(min(footprint.distance(z) for z in zones.values()))
    state, _ = object_warning_state(True, target["zone"], distance, target["risk_ttc_sec"],
                                    target["motion_state"], gcfg)
    return state, distance


def frame_summary(targets: Sequence[Dict[str, Any]], zones, gcfg) -> Dict[str, Any]:
    """Raw state, observation symbol, active zones and minimum TTC of one frame.

    The observation describes the most severe target: zone x TTC bucket x gap bucket.
    """
    raw, symbol, best = "CLEAR", "none|na|far", (-1, -1e9)
    active, ttcs, ids = set(), [], []
    for t in targets:
        state, distance = target_state(t, zones, gcfg)
        value = clamp_ttc(t["risk_ttc_sec"])
        if t["zone"] != "none":
            active.add(t["zone"])
        if value is not None and t["motion_state"] != "parked":
            ttcs.append(value)
        if state != "CLEAR":
            ids.append(t["track_id"])
        key = (LEVEL[state], -(value if value is not None else 99.0))
        if key > best:
            best, raw = key, state
            bucket = "na" if value is None else ("lt3" if value < 3 else ("3to6" if value <= 6 else "gt6"))
            gap = "inside" if t["zone"] != "none" else ("near" if distance <= gcfg["monitor_distance_m"] else "far")
            parked = "|parked" if t["motion_state"] == "parked" else ""
            symbol = "%s|%s|%s%s" % (t["zone"], bucket, gap, parked)
    return {"raw": raw, "symbol": symbol, "active_zones": sorted(active),
            "min_ttc": min(ttcs) if ttcs else None, "target_ids": ids}


# ------------------------------------------------------------------ the two warning models
def apply_dwell(states: Sequence[str], k_up: int, m_down: int) -> List[str]:
    """Hysteresis: change level only after k_up (up) or m_down (down) consecutive requests."""
    current, up, down, out = "CLEAR", [], [], []
    for s in states:
        if LEVEL[s] > LEVEL[current]:
            up, down = up + [s], []
            if len(up) >= k_up:
                current, up = min(up[-k_up:], key=LEVEL.get), []
        elif LEVEL[s] < LEVEL[current]:
            down, up = down + [s], []
            if len(down) >= m_down:
                current, down = max(down[-m_down:], key=LEVEL.get), []
        else:
            up, down = [], []
        out.append(current)
    return out


class MarkovWarning:
    """Hidden Markov model over the four warning states."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.A = np.full((4, 4), 0.25)
        self.prior = np.full(4, 0.25)
        self.emissions: Dict[str, np.ndarray] = {}
        self.unseen = np.full(4, 0.25)

    def fit(self, gt_sequences: Sequence[Sequence[str]], pairs: Sequence[Tuple[str, str]]) -> "MarkovWarning":
        """gt_sequences: ground-truth states over time (dev). pairs: (observation, gt state) on dev."""
        trans = np.full((4, 4), self.alpha)
        prior = np.full(4, self.alpha)
        for seq in gt_sequences:
            if seq:
                prior[LEVEL[seq[0]]] += 1
            for a, b in zip(seq, seq[1:]):
                trans[LEVEL[a], LEVEL[b]] += 1
        self.A = trans / trans.sum(axis=1, keepdims=True)
        self.prior = prior / prior.sum()
        symbols = sorted({s for s, _ in pairs})
        counts = np.full((4, len(symbols) + 1), self.alpha)          # last column: unseen symbol
        for symbol, state in pairs:
            counts[LEVEL[state], symbols.index(symbol)] += 1
        probs = counts / counts.sum(axis=1, keepdims=True)
        self.emissions = {s: probs[:, i] for i, s in enumerate(symbols)}
        self.unseen = probs[:, -1]
        return self

    def filter(self, symbols: Sequence[str]) -> List[np.ndarray]:
        """Forward algorithm: belief over the states after every observation."""
        beliefs, belief = [], None
        for symbol in symbols:
            predicted = self.prior if belief is None else self.A.T @ belief
            belief = predicted * self.emissions.get(symbol, self.unseen)
            belief = belief / belief.sum()
            beliefs.append(belief)
        return beliefs


# ------------------------------------------------------------------ running both models
def gt_sequences(frames: Dict[Tuple[str, str], List[Dict[str, Any]]]) -> List[List[str]]:
    return [[f["gt_warning_state"] for f in seq] for seq in frames.values()]


def fit_markov(records: Records, frames: Records, cfg: Dict[str, Any], keys: Sequence[Tuple[str, str]]) -> MarkovWarning:
    """Fit on the given (dev) sequences only."""
    zones, gcfg = build_zones(cfg), cfg["ground_truth"]
    pairs = []
    for key in keys:
        for rec, frame in zip(records[key], frames[key]):
            pairs.append((frame_summary(rec["targets"], zones, gcfg)["symbol"], frame["gt_warning_state"]))
    return MarkovWarning().fit(gt_sequences({k: frames[k] for k in keys}), pairs)


def decide(records: Records, frames: Records, model: MarkovWarning, cfg: Dict[str, Any],
           k_up: int, m_down: int) -> Dict[Tuple[str, str], List[Dict[str, Any]]]:
    """WarningDecision (Markov) plus the FSM and ground-truth states for every frame."""
    zones, gcfg = build_zones(cfg), cfg["ground_truth"]
    out = {}
    for key, recs in records.items():
        info = [frame_summary(r["targets"], zones, gcfg) for r in recs]
        beliefs = model.filter([i["symbol"] for i in info])
        markov = apply_dwell([WARNING_STATES[int(np.argmax(b))] for b in beliefs], k_up, m_down)
        fsm = apply_dwell([i["raw"] for i in info], k_up, m_down)
        rows = []
        for rec, frame, i, b, ms, fs in zip(recs, frames[key], info, beliefs, markov, fsm):
            d = WarningDecision(rec["frame_id"], ms, {s: round(float(p), 4) for s, p in zip(WARNING_STATES, b)},
                                i["active_zones"], i["min_ttc"], i["target_ids"]).to_dict()
            d.update(time_s=rec["time_s"], fsm_state=fs, raw_state=i["raw"], gt_state=frame["gt_warning_state"])
            rows.append(d)
        out[key] = rows
    return out


# ------------------------------------------------------------------ warning metrics
def warning_metrics(decisions: Sequence[List[Dict[str, Any]]], field: str) -> Dict[str, float]:
    """Accuracy, macro F1, flicker, latency and false alarms of one model over several sequences.

    flicker: state changes per minute. latency: frames until the model reaches a level the ground
    truth has just risen to (misses are counted separately). false alarm: a WARNING or CRITICAL
    episode that starts while the ground truth is below WARNING.
    """
    truth, pred, changes, minutes, latency, missed, alarms = [], [], 0, 0.0, [], 0, 0
    for seq in decisions:
        if not seq:
            continue
        g = [LEVEL[d["gt_state"]] for d in seq]
        p = [LEVEL[d[field]] for d in seq]
        truth += g
        pred += p
        minutes += (seq[-1]["time_s"] - seq[0]["time_s"] + 0.5) / 60.0
        changes += sum(a != b for a, b in zip(p, p[1:]))
        for i in range(len(seq)):
            if g[i] >= 2 and (i == 0 or g[i - 1] < g[i]):
                end = i
                while end < len(seq) and g[end] >= g[i]:
                    end += 1
                hit = next((j - i for j in range(i, end) if p[j] >= g[i]), None)
                if hit is None:
                    missed += 1
                else:
                    latency.append(hit)
            if p[i] >= 2 and (i == 0 or p[i - 1] < 2) and g[i] < 2:
                alarms += 1
    truth, pred = np.array(truth), np.array(pred)
    f1 = []
    for level in range(4):
        tp = int(((truth == level) & (pred == level)).sum())
        fp = int(((truth != level) & (pred == level)).sum())
        fn = int(((truth == level) & (pred != level)).sum())
        if tp + fn:                                                   # only states present in the truth
            f1.append(2 * tp / (2 * tp + fp + fn))
    return {"frames": len(truth), "accuracy": float((truth == pred).mean()) if len(truth) else np.nan,
            "macro_f1": float(np.mean(f1)) if f1 else np.nan,
            "flicker_per_min": changes / minutes if minutes else np.nan,
            "latency_frames": float(np.mean(latency)) if latency else np.nan, "missed_events": missed,
            "false_alarms_per_min": alarms / minutes if minutes else np.nan}


def confusion(decisions: Sequence[List[Dict[str, Any]]], field: str) -> pd.DataFrame:
    counts = Counter((d["gt_state"], d[field]) for seq in decisions for d in seq)
    return pd.DataFrame([[counts[(g, p)] for p in WARNING_STATES] for g in WARNING_STATES],
                        index=pd.Index(WARNING_STATES, name="gt \\ predicted"), columns=WARNING_STATES)


def tune_dwell(records: Records, frames: Records, model: MarkovWarning, cfg, keys,
               grid: Sequence[int] = (1, 2, 3)) -> Tuple[int, int, pd.DataFrame]:
    """Choose K and M on dev: best Markov macro F1, then least flicker."""
    rows = []
    for k in grid:
        for m in grid:
            dec = decide({x: records[x] for x in keys}, frames, model, cfg, k, m)
            row = warning_metrics(list(dec.values()), "state")
            rows.append({"k_up": k, "m_down": m, **row})
    table = pd.DataFrame(rows)
    best = table.sort_values(["macro_f1", "flicker_per_min"], ascending=[False, True]).iloc[0]
    return int(best["k_up"]), int(best["m_down"]), table


# ------------------------------------------------------------------ system metrics (position, zone, speed, TTC, ids)
def target_matches(records: Records, frames: Records, cfg: Dict[str, Any], gate_m: float = 2.0) -> pd.DataFrame:
    """One row per matched pair, false positive or miss, per frame (Hungarian on footprint centres)."""
    max_r = cfg["ground_truth"]["tracking_max_range_m"]
    rows = []
    for (scene, camera), recs in records.items():
        for rec, frame in zip(recs, frames[(scene, camera)]):
            preds = rec["targets"]
            gts = [g for g in frame["gt_objects"] if g["visible_in_camera"] and g["range_m"] <= max_r]
            cost = np.array([[np.hypot(p["pos_xy"][0] - g["pos_xy"][0], p["pos_xy"][1] - g["pos_xy"][1])
                              for g in gts] for p in preds]).reshape(len(preds), len(gts))
            pairs = {}
            if cost.size:
                for r, c in zip(*linear_sum_assignment(np.minimum(cost, gate_m + 1e-6))):
                    if cost[r, c] <= gate_m:
                        pairs[r] = c
            base = {"scene": scene, "camera": camera, "frame_id": rec["frame_id"], "time_s": rec["time_s"]}
            for i, p in enumerate(preds):
                if i not in pairs:
                    rows.append(dict(base, kind="fp", zone_pred=p["zone"], range_m=float(np.hypot(*p["pos_xy"]))))
                    continue
                g = gts[pairs[i]]
                speed = None
                if g["rel_vel_xy"] is not None:
                    speed = float(np.linalg.norm(np.subtract(p["vel_xy"], g["rel_vel_xy"])))
                rows.append(dict(base, kind="match", range_m=g["range_m"], pred_id=p["track_id"],
                                 gt_id=g["track_id"], pos_err=float(cost[i, pairs[i]]), speed_err=speed,
                                 zone_pred=p["zone"], zone_gt=g["zone_visible"], truncated=g["truncated"],
                                 ttc_pred=clamp_ttc(p["risk_ttc_sec"]), ttc_gt=clamp_ttc(g["risk_ttc_sec"])))
            for j, g in enumerate(gts):
                if j not in pairs.values():
                    rows.append(dict(base, kind="miss", gt_id=g["track_id"], range_m=g["range_m"],
                                     zone_gt=g["zone_visible"], truncated=g["truncated"]))
    return pd.DataFrame(rows)


def summarize_matches(df: pd.DataFrame) -> Dict[str, Any]:
    """Position, zone, speed, TTC and tracking metrics of a set of rows from target_matches."""
    if df.empty:
        return {}
    for col in ("zone_pred", "zone_gt", "pos_err", "speed_err", "ttc_pred", "ttc_gt", "pred_id", "gt_id"):
        if col not in df:
            df = df.assign(**{col: np.nan})
    m = df[df["kind"] == "match"]
    pred_in = df["zone_pred"].isin(["left", "right"])
    gt_in = df["zone_gt"].isin(["left", "right"])
    tp = int(((df["kind"] == "match") & (df["zone_pred"] == df["zone_gt"]) & gt_in).sum())
    precision = tp / pred_in.sum() if pred_in.sum() else np.nan
    recall = tp / gt_in.sum() if gt_in.sum() else np.nan
    both = m.dropna(subset=["ttc_pred", "ttc_gt"])
    soon_pred, soon_gt = df["ttc_pred"] < 3, df["ttc_gt"] < 3
    long_tracks = m.groupby(["scene", "camera", "pred_id"]).filter(lambda g: len(g) >= 3) if len(m) else m
    switches = fragments = 0
    seen = df[df["kind"].isin(["match", "miss"])].sort_values("time_s")
    for _, g in seen.groupby(["scene", "camera", "gt_id"]):
        ids = g.loc[g["kind"] == "match", "pred_id"].tolist()
        switches += sum(a != b for a, b in zip(ids, ids[1:]))
        state = (g["kind"] == "match").tolist()
        starts = sum(s and (i == 0 or not state[i - 1]) for i, s in enumerate(state))
        fragments += max(starts - 1, 0)
    return {"matched": len(m), "false_positives": int((df["kind"] == "fp").sum()),
            "misses": int((df["kind"] == "miss").sum()), "vehicle_instances": df["gt_id"].nunique(),
            "position_mae_m": m["pos_err"].astype(float).mean(),
            "zone_precision": precision, "zone_recall": recall,
            "zone_f1": 2 * precision * recall / (precision + recall) if precision + recall > 0 else np.nan,
            "speed_mae_mps": long_tracks["speed_err"].astype(float).mean(),
            "ttc_mae_s": (both["ttc_pred"].astype(float) - both["ttc_gt"].astype(float)).abs().mean(),
            "ttc_samples": len(both),
            "ttc_lt3_precision": (soon_pred & soon_gt).sum() / soon_pred.sum() if soon_pred.sum() else np.nan,
            "ttc_lt3_recall": (soon_pred & soon_gt).sum() / soon_gt.sum() if soon_gt.sum() else np.nan,
            "id_switches": switches, "fragmentations": fragments}


# ------------------------------------------------------------------ the whole stage
def load_records(outputs: Path, adapted_dir: Path) -> Tuple[Records, Records]:
    """tracks.json of every sequence with the matching ground-truth keyframes."""
    from .detector_finetune import keyframes
    records, frames = {}, {}
    for path in sorted(Path(outputs).glob("scene-*/CAM_*/tracks.json")):
        scene, camera = path.parts[-3], path.parts[-2]
        records[(scene, camera)] = json.loads(path.read_text())
        frames[(scene, camera)] = keyframes(adapted_dir, scene, camera)
    return records, frames


def run_warning_stage(outputs: Path, adapted_dir: Path, cfg: Dict[str, Any]) -> pd.DataFrame:
    """Fit on dev, tune and freeze on dev, evaluate every scene, write warnings.json and metrics.csv."""
    from .splits import load_split
    outputs, adapted_dir = Path(outputs), Path(adapted_dir)
    split = load_split(adapted_dir)
    records, frames = load_records(outputs, adapted_dir)
    if not records:
        raise FileNotFoundError("No tracks.json below %s. Run the tracking step first." % outputs)
    dev = [k for k in records if k[0] in split["dev"]]
    model = fit_markov(records, frames, cfg, dev)
    frozen_path = outputs / "frozen_warning_params.json"
    ablations = outputs / "ablations"
    ablations.mkdir(parents=True, exist_ok=True)
    if frozen_path.exists():                      # never re-tune after the frozen run
        frozen = json.loads(frozen_path.read_text())
        k_up, m_down = frozen["k_up"], frozen["m_down"]
    else:
        k_up, m_down, table = tune_dwell(records, frames, model, cfg, dev)
        table.to_csv(ablations / "warning_dwell_tuning_dev.csv", index=False)
        frozen_path.write_text(json.dumps({"k_up": k_up, "m_down": m_down, "tuned_on": "dev",
                                           "transition_matrix": model.A.tolist()}, indent=2))
    decisions = decide(records, frames, model, cfg, k_up, m_down)
    for (scene, camera), rows in decisions.items():
        (outputs / scene / camera / "warnings.json").write_text(json.dumps(rows))

    night = split.get("night_scenes", [])
    groups = {}
    for name in ("dev", "test"):
        keys = [k for k in decisions if k[0] in split[name]]
        groups[(name, "all")] = keys
        for scene in sorted({k[0] for k in keys}):
            groups[(name, scene)] = [k for k in keys if k[0] == scene]
        groups[(name, "night")] = [k for k in keys if k[0] in night]
        groups[(name, "day")] = [k for k in keys if k[0] not in night]
        groups[(name, "false_alarm_subset")] = [k for k in keys if k[0] in split.get("fa_subset", [])]
    matches = target_matches(records, frames, cfg)
    rows = []
    for (part, group), keys in groups.items():
        if not keys:
            continue
        subset = matches[[(s, c) in set(keys) for s, c in zip(matches["scene"], matches["camera"])]]
        system = summarize_matches(subset)
        for label, field in (("markov", "state"), ("rule_fsm", "fsm_state")):
            rows.append({"split": part, "group": group, "model": label,
                         **warning_metrics([decisions[k] for k in keys], field), **system})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(outputs / "metrics.csv", index=False)
    by_range = []
    for part in ("dev", "test"):
        sub = matches[matches["scene"].isin(split[part])]
        for lo, hi in ((0, 10), (10, 20), (20, 30)):
            by_range.append({"split": part, "range_m": "%d-%d" % (lo, hi),
                             **summarize_matches(sub[(sub["range_m"] >= lo) & (sub["range_m"] < hi)])})
    pd.DataFrame(by_range).to_csv(ablations / "metrics_by_range.csv", index=False)
    for part in ("dev", "test"):
        keys = [k for k in decisions if k[0] in split[part]]
        for label, field in (("markov", "state"), ("rule_fsm", "fsm_state")):
            confusion([decisions[k] for k in keys], field).to_csv(ablations / ("confusion_%s_%s.csv" % (label, part)))
    metrics[metrics["group"] == "all"].to_csv(ablations / "a3_fsm_vs_markov.csv", index=False)

    # Ablation A5: the same metrics with ground-truth 2D boxes instead of the detector.
    oracle_records, oracle_frames = load_records(outputs / "oracle", adapted_dir)
    if oracle_records:
        om = target_matches(oracle_records, oracle_frames, cfg)
        rows = [{"input": name, "split": part, **summarize_matches(df[df["scene"].isin(split[part])])}
                for name, df in (("detector", matches), ("oracle_boxes", om)) for part in ("dev", "test")]
        pd.DataFrame(rows).to_csv(ablations / "a5_oracle_vs_detector.csv", index=False)
    return metrics
