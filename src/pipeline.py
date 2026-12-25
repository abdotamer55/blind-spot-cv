"""High-level steps shared by the notebooks and the command-line script."""
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .adapt_dataset import CODE_VERSION, adapt_nuscenes, assign_split_in_place
from .archive import ArchiveRequiredError, is_v1_output
from .nuscenes_tables import NuScenesTables
from .provenance import assert_isolated_output, detect_provenance, stamp_table
from .scenarios import write_scenario_outputs
from .splits import choose_split, load_split, save_split, split_map


def run_adaptation(tables: NuScenesTables, cfg: Dict[str, Any], out_dir: Path, force: bool = False,
                   include_sweeps: Optional[bool] = None, progress: bool = True,
                   provenance: Optional[str] = None, with_oracle: bool = True) -> pd.DataFrame:
    """Adapt the dataset, derive the scenario tables, freeze the dev/test split and return the summary.

    Order: ground-truth generation, scenario table, split v2, split assignment, oracle geometry
    and range reliability (the last needs the split to separate dev and test).

    * Synthetic data (fixture marker present) may only be written below a 'synthetic_runs' folder
      and never produces a frozen manifest (it writes split_preview.json instead).
    * An existing v2 split is never changed. To create a new one, delete the manifest first.
    * Existing outputs are reused unless force is True.
    """
    # Safety checks: synthetic data stays isolated and old outputs are never overwritten.
    out_dir = Path(out_dir)
    provenance = provenance or detect_provenance(tables.dataroot)
    assert_isolated_output(provenance, out_dir)
    if is_v1_output(out_dir):
        raise ArchiveRequiredError("%s holds v1 outputs. Run src.archive.archive_v1_outputs(paths) first; "
                                   "v1 outputs are never overwritten." % out_dir)
    if (out_dir / "manifest.json").exists() and not force:
        print("Adapted outputs already exist in %s (use force=True to recompute)" % out_dir)
        return pd.read_csv(out_dir / "scene_summary.csv")

    # A split that already exists is reused, but it must cover the same scenes.
    frozen = load_split(out_dir)
    names = {s["name"] for s in tables.scenes()}
    if frozen is not None:
        if set(frozen["dev"]) | set(frozen["test"]) != names:
            raise ValueError("The existing split does not match the scenes of this dataset. "
                             "Delete the split manifest in %s to create a new split." % out_dir)
        print("Using the existing split (%s data)" % frozen["provenance"])

    # Generate the ground truth, then the scenario tables.
    result = adapt_nuscenes(tables, cfg, out_dir, include_sweeps=include_sweeps,
                            split_map=split_map(frozen) if frozen else {}, progress=progress,
                            provenance=provenance)
    summary: pd.DataFrame = result["summary"]
    scen = write_scenario_outputs(out_dir, out_dir / "tables", cfg, provenance)
    # Choose and freeze the split the first time only.
    if frozen is None:
        split = choose_split(summary, scen["scenario_matrix"], cfg)
        path = save_split(out_dir, split, summary, scen["scenario_matrix"], cfg, provenance, CODE_VERSION)
        n = assign_split_in_place(out_dir, split_map(split), split["fa_subset"])
        print("Split written to %s (%d frame records updated)" % (path, n))
        frozen = load_split(out_dir)
    else:
        assign_split_in_place(out_dir, split_map(frozen), frozen["fa_subset"])
    summary["split"] = summary["scene"].map(split_map(frozen))
    stamp_table(summary, provenance).to_csv(out_dir / "scene_summary.csv", index=False)
    # Oracle geometry and tracking tables need the split, so they run last.
    if with_oracle:
        from .oracle import run_oracle_stage
        run_oracle_stage(out_dir, cfg, provenance)
    from .tracking import write_tracking_and_coverage_tables
    write_tracking_and_coverage_tables(out_dir, cfg, provenance)
    return summary


def describe_outputs(root: Path, max_depth: int = 3) -> str:
    """Folder listing with file counts and sizes, used to document what was saved."""
    root = Path(root)

    def size_of(p: Path) -> int:
        if p.is_file():
            return p.stat().st_size
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())

    def human(n: float) -> str:
        for unit in ("B", "KB", "MB", "GB"):
            if n < 1024 or unit == "GB":
                return "%.1f %s" % (n, unit) if unit != "B" else "%d B" % n
            n /= 1024.0
        return ""

    lines = [str(root)]

    def walk(path: Path, prefix: str, depth: int) -> None:
        entries = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name))
        for i, p in enumerate(entries):
            last = i == len(entries) - 1
            extra = ""
            if p.is_dir():
                n_files = sum(1 for f in p.rglob("*") if f.is_file())
                extra = "  (%d files, %s)" % (n_files, human(size_of(p)))
            else:
                extra = "  (%s)" % human(p.stat().st_size)
            lines.append("%s%s%s%s" % (prefix, "`-- " if last else "|-- ", p.name, extra))
            if p.is_dir() and depth < max_depth:
                walk(p, prefix + ("    " if last else "|   "), depth + 1)

    if root.exists():
        walk(root, "", 1)
    return "\n".join(lines)
