"""Run the Member 2 experiments on the dev scenes and write the tables to outputs/member2/.

    python scripts/run_member2_eval.py                 # every experiment (about 4 minutes)
    python scripts/run_member2_eval.py --only a6       # one experiment
    python scripts/run_member2_eval.py --report        # rebuild RESULTS.md from the CSV files

Experiments: a2 (raw vs refined anchor), a6 (calibration sensitivity), yaw (assumed vs true heading),
centre (centre model), clipped (policy for bottom-clipped masks), cv (shift of clipped estimates,
leave-one-scene-out). Only dev scenes are read. The masks are simulated from ground-truth boxes
(see src/morph_eval.py), so the numbers describe the geometry, not a real detector.
"""
import argparse
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np                                              # noqa: E402
import pandas as pd                                             # noqa: E402

from src.config import load_config                              # noqa: E402
from src.morph_eval import (A6_CASES, compare_table, evaluate_geometry, run_a2, run_a6,          # noqa: E402
                            run_clipped_shift_cv, summarize_errors, write_report)
from src.morphology_geometry import MorphParams                 # noqa: E402

ALL = ["a2", "a6", "yaw", "centre", "clipped", "cv"]


def md_table(df: pd.DataFrame, floatfmt: str = "%.2f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = [floatfmt % v if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def flips_vs(base: pd.DataFrame, other: pd.DataFrame) -> float:
    m = base[base["valid"]].merge(other[other["valid"]], on=["frame_id", "track_id"], suffixes=("", "_o"))
    return float((m["est_zone"] != m["est_zone_o"]).mean()) if len(m) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapted-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--only", nargs="*", choices=ALL, default=None)
    ap.add_argument("--max-objects", type=int, default=None, help="limit objects (quick check)")
    ap.add_argument("--report", action="store_true", help="only rebuild RESULTS.md")
    args = ap.parse_args()

    root = CODE_DIR.parent
    adapted = Path(args.adapted_dir) if args.adapted_dir else root / "data" / "adapted" / "nuscenes_mini"
    out = Path(args.out_dir) if args.out_dir else root / "outputs" / "member2"
    out.mkdir(parents=True, exist_ok=True)
    if args.report:
        write_results_md(out)
        return

    cfg = load_config()
    bins = cfg["oracle"]["range_bins_m"]
    mx = args.max_objects
    todo = args.only or ALL
    meta = {"adapted_dir": str(adapted), "splits": ["dev"], "max_objects": mx, "masks": "simulated from GT boxes"}

    def done(name: str, t0: float) -> None:
        print("%-8s done in %.0fs" % (name, time.time() - t0), flush=True)

    if "a2" in todo:
        t0 = time.time()
        for level in ("mild", "heavy"):
            res = run_a2(adapted, cfg, level=level, max_objects=mx)
            tab = compare_table(res)
            tab.insert(0, "defects", level)
            tab.to_csv(out / ("a2_compare_%s.csv" % level), index=False)
            for name, df in res.items():
                summarize_errors(df, bins, by_clipped=False).to_csv(out / ("a2_by_range_%s_%s.csv" % (level, name)), index=False)
        done("a2", t0)

    if "a6" in todo:
        t0 = time.time()
        res = run_a6(adapted, cfg, max_objects=mx)
        tab = compare_table(res)
        tab["zone_flips_vs_baseline"] = [flips_vs(res["baseline"], res[n]) for n in tab["variant"]]
        tab.to_csv(out / "a6_compare.csv", index=False)
        rows = []
        for name, df in res.items():
            s = summarize_errors(df, bins, by_clipped=False)
            s.insert(0, "case", name)
            rows.append(s)
        pd.concat(rows).to_csv(out / "a6_by_range.csv", index=False)
        done("a6", t0)

    if "yaw" in todo or "centre" in todo:
        t0 = time.time()
        res = {}
        for model in ("view_ray", "corner"):
            for ysrc in ("assumed", "oracle"):
                res["%s | %s yaw" % (model, ysrc)] = evaluate_geometry(
                    adapted, cfg, yaw_source=ysrc, params=MorphParams(centre_model=model), max_objects=mx)
        compare_table(res).to_csv(out / "centre_model_and_yaw_compare.csv", index=False)
        rows = []
        for name, df in res.items():
            s = summarize_errors(df[~df["bottom_clipped"]], bins, by_clipped=False)
            s.insert(0, "variant", name)
            rows.append(s)
        pd.concat(rows).to_csv(out / "centre_model_and_yaw_by_range.csv", index=False)
        done("yaw+centre", t0)

    if "clipped" in todo:
        t0 = time.time()
        res = {n: evaluate_geometry(adapted, cfg, params=MorphParams(clipped_policy=n), max_objects=mx)
               for n in ("contact", "width", "shift")}
        compare_table(res).to_csv(out / "clipped_policy_compare.csv", index=False)
        rows = []
        for name, df in res.items():
            s = summarize_errors(df[df["bottom_clipped"]], bins, by_clipped=False)
            s.insert(0, "policy", name)
            rows.append(s)
        pd.concat(rows).to_csv(out / "clipped_policy_by_range.csv", index=False)
        done("clipped", t0)

    if "cv" in todo:
        t0 = time.time()
        grid, cv = run_clipped_shift_cv(adapted, cfg, max_objects=mx)
        grid.to_csv(out / "clipped_shift_grid.csv", index=False)
        cv.to_csv(out / "clipped_shift_cv.csv", index=False)
        done("cv", t0)

    write_report(out, {}, meta)
    write_results_md(out)


def _read(out: Path, name: str):
    p = out / name
    return pd.read_csv(p) if p.exists() else None


def write_results_md(out: Path) -> None:
    parts = ["# Member 2 results (dev scenes, simulated masks)\n",
             "Generated by scripts/run_member2_eval.py. Masks are simulated from ground-truth 3D boxes, so these "
             "numbers describe the geometry and the morphology, not a real detector. The test split is not used.\n"]
    for title, files in [("A2: raw vs refined anchor, mild defects", ["a2_compare_mild.csv"]),
                         ("A2: raw vs refined anchor, heavy defects", ["a2_compare_heavy.csv"]),
                         ("A6: calibration sensitivity (clean masks)", ["a6_compare.csv"]),
                         ("Centre model and heading", ["centre_model_and_yaw_compare.csv"]),
                         ("Policy for bottom-clipped masks", ["clipped_policy_compare.csv"]),
                         ("Shift of clipped estimates, in-sample grid", ["clipped_shift_grid.csv"]),
                         ("Shift of clipped estimates, leave-one-scene-out", ["clipped_shift_cv.csv"])]:
        for f in files:
            df = _read(out, f)
            if df is not None:
                parts.append("\n## %s\n\n%s\n" % (title, md_table(df, "%.3f" if "grid" in f or "compare" in f else "%.2f")))
    (out / "RESULTS.md").write_text("\n".join(parts))
    print("wrote", out / "RESULTS.md")


if __name__ == "__main__":
    main()
