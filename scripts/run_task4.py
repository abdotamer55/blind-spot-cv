"""Run Task 4 on the tracks written by Task 3, without changing Task 3's folder.

    python scripts/run_task4.py <Task 3 outputs> <data/adapted/nuscenes_mini> <new folder>

Task 3 must have been run for BOTH splits first (--splits dev test, the default).
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from src.config import load_config                  # noqa: E402
from src.splits import load_split                   # noqa: E402
from src.warning_model import run_warning_stage     # noqa: E402


def main(source: Path, adapted: Path, work: Path):
    if work.exists():
        raise SystemExit("%s already exists. Give a new folder." % work)
    split = load_split(adapted)
    found = {p.parts[-3] for p in source.glob("scene-*/CAM_*/tracks.json")}
    for part in ("dev", "test"):
        missing = sorted(set(split[part]) - found)
        if missing:
            raise SystemExit("No Task 3 tracks for %s scenes: %s\n"
                             "Run scripts/evaluate_baselines.py --splits %s first." % (part, ", ".join(missing), part))
    shutil.copytree(source, work)
    metrics = run_warning_stage(work, adapted, load_config())
    print(metrics[metrics["group"] == "all"].to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*map(Path, sys.argv[1:]))
