"""Partial nuScenes trainval subset. Four steps, each can be run on its own.

    python scripts/nuscenes_trainval_subset.py metadata   --dataroot DIR --out DIR
    python scripts/nuscenes_trainval_subset.py select     --out DIR
    python scripts/nuscenes_trainval_subset.py download   --dataroot DIR --out DIR [--max-gb 60]
    python scripts/nuscenes_trainval_subset.py inventory  --dataroot DIR --out DIR

The URLs must be set in configs/system_config.yaml (trainval.metadata_url, trainval.blob_urls),
copied from the official nuScenes download page. The download step reads the sequential gzip
archives end to end, so run it on your own machine with enough bandwidth, not in a default Colab
session. Every step is resumable: files that already exist are skipped.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd                                                    # noqa: E402

from src.adapt_dataset import write_json                               # noqa: E402
from src.config import load_config                                     # noqa: E402
from src.nuscenes_download import download_file, extract_archive       # noqa: E402
from src.nuscenes_inventory import (INVENTORY_NAME, build_inventory, needed_files,   # noqa: E402
                                    require_trainval_config, select_scenes, stream_extract,
                                    write_inventory)
from src.nuscenes_tables import NuScenesTables                         # noqa: E402
from src.pipeline import run_adaptation                                # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["metadata", "select", "download", "inventory"])
    ap.add_argument("--dataroot", type=Path, default=ROOT / "data" / "raw" / "nuscenes_trainval")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "adapted" / "nuscenes_trainval")
    ap.add_argument("--max-gb", type=float, default=None)
    args = ap.parse_args()
    cfg = load_config()
    tv = cfg["trainval"]
    selected_path = args.out / "selected_scenes.json"

    if args.step == "metadata":
        require_trainval_config(cfg, need_metadata=True)
        archive = download_file(tv["metadata_url"], args.dataroot / "v1.0-trainval_meta.tgz")
        extract_archive(archive, args.dataroot)
        tables = NuScenesTables(args.dataroot, "v1.0-trainval")
        summary = run_adaptation(tables, cfg, args.out, include_sweeps=False, with_oracle=False)
        print("Metadata adapted for %d scenes. Scenario tables are in %s" % (len(summary), args.out / "tables"))
    elif args.step == "select":
        matrix = pd.read_csv(args.out / "tables" / "scenario_matrix.csv")
        scenes = select_scenes(matrix, tv["n_scenes"], tv["target_events_per_category"])
        write_json(selected_path, {"scenes": scenes, "n_scenes": len(scenes),
                                   "rule": "greedy gap filling weighted by 1 / (1 + coverage)"})
        print("Selected %d scenes: %s" % (len(scenes), ", ".join(scenes)))
    elif args.step == "download":
        require_trainval_config(cfg, need_blobs=True)
        tables = NuScenesTables(args.dataroot, "v1.0-trainval")
        wanted = needed_files(tables, json.loads(selected_path.read_text())["scenes"], cfg)
        budget = args.max_gb if args.max_gb is not None else tv["max_gb"]
        for url in tv["blob_urls"]:
            res = stream_extract(url, wanted, args.dataroot, max_gb=budget)
            budget -= res["gb_read"]
            print("%s -> %s" % (url.split("/")[-1], res))
            if res["remaining"] == 0 or budget <= 0:
                break
    else:
        tables = NuScenesTables(args.dataroot, "v1.0-trainval")
        scenes = json.loads(selected_path.read_text())["scenes"]
        inv = build_inventory(tables, args.dataroot, scenes, cfg)
        print("Inventory written to %s: %d of %d scenes complete"
              % (write_inventory(args.out / INVENTORY_NAME, inv), len(inv["complete_scenes"]), len(scenes)))


if __name__ == "__main__":
    main()
