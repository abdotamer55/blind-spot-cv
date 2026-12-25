"""Convert the Task 1-4 results (computer_vision/outputs) to the layout the web app reads.

    python scripts/convert_outputs.py <computer_vision/outputs> <repo/outputs>

The source folder is only read. Run it from the repository root, after copying add_to_repo/.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from src.config import load_config                    # noqa: E402
from src.schemas import SCHEMA_VERSION                # noqa: E402
from src.warning_model import target_state            # noqa: E402
from src.zones import build_zones                     # noqa: E402


def main(source: Path, dest: Path) -> int:
    if source.resolve() == dest.resolve():
        raise SystemExit("Source and destination must be different folders.")
    cfg = load_config()
    zones, gcfg = build_zones(cfg), cfg["ground_truth"]
    runs = []
    for tracks_path in sorted(source.glob("scene-*/CAM_*/tracks.json")):
        folder = tracks_path.parent
        scene, camera = folder.parent.name, folder.name
        warnings_path = folder / "warnings.json"
        if not warnings_path.exists():
            print("skipped (no warnings.json):", scene, camera)
            continue
        records = json.loads(tracks_path.read_text())
        decisions = json.loads(warnings_path.read_text())
        for rec in records:
            for target in rec["targets"]:
                target["warning_state"] = target_state(target, zones, gcfg)[0]
        header = {"provenance": "real", "stub_stages": [], "schema_version": SCHEMA_VERSION,
                  "scene": scene, "camera": camera, "n_frames": len(records)}
        out = dest / scene / camera
        out.mkdir(parents=True, exist_ok=True)
        (out / "tracks.json").write_text(json.dumps(dict(header, frames=records)))
        (out / "warnings.json").write_text(json.dumps(dict(header, frames=decisions)))
        if (folder / "view.json").exists():
            shutil.copy2(folder / "view.json", out / "view.json")
        for sub in ("overlay_frames", "bev"):
            if (folder / sub).is_dir():
                shutil.copytree(folder / sub, out / sub, dirs_exist_ok=True)
        runs.append({"scene": scene, "camera": camera, "n_frames": len(records),
                     "provenance": "real", "path": "%s/%s" % (scene, camera)})
    if not runs:
        raise SystemExit("No tracks.json + warnings.json pairs below %s" % source)
    if (source / "metrics.csv").exists():
        shutil.copy2(source / "metrics.csv", dest / "metrics.csv")
    if (source / "ablations").is_dir():
        shutil.copytree(source / "ablations", dest / "ablations", dirs_exist_ok=True)
    (dest / "index.json").write_text(json.dumps({"provenance": "real", "stub_stages": [], "runs": runs}, indent=2))
    print("converted sequences:", len(runs))
    return len(runs)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
