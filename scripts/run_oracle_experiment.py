"""Oracle experiment: replace the detector by ground-truth boxes.

Geometry only (default): exports oracle_detections.jsonl, back-projects every box, writes the error
tables and figures, the range reliability and the measurement-noise model (real data only for the
frozen files) to <adapted>/tables and outputs/ablations/oracle_geometry.csv.

Full run: pass --geometry module:function (and optionally --tracker module:function) to run another
member's geometry or tracker on the oracle boxes. The geometry function receives
(K, T_truck_cam, bbox_xyxy, label) and returns the vehicle centre (x, y) in the truck frame. The
tracker function receives the time-ordered [(time_s, x, y), ...] of one track and returns the
smoothed [(x, y), ...].
"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.adapt_dataset import read_json                              # noqa: E402
from src.config import load_config                                    # noqa: E402
from src.oracle import export_oracle_detections, run_full_oracle, run_oracle_stage   # noqa: E402
from src.paths import get_paths                                       # noqa: E402


def _callable(spec: str):
    module, name = spec.split(":")
    return getattr(importlib.import_module(module), name)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapted", type=Path, default=None)
    ap.add_argument("--geometry", default=None, help="module:function for the full run")
    ap.add_argument("--tracker", default=None, help="module:function (optional)")
    args = ap.parse_args()
    paths = get_paths()
    adapted = args.adapted or paths.adapted_nuscenes
    cfg = load_config()
    provenance = read_json(adapted / "manifest.json")["provenance"]
    n = export_oracle_detections(adapted, adapted / "oracle" / "oracle_detections.jsonl")
    print("oracle_detections.jsonl: %d frames" % n)
    res = run_oracle_stage(adapted, cfg, provenance)
    out = paths.outputs / "ablations"
    out.mkdir(parents=True, exist_ok=True)
    res["summary"].assign(provenance=provenance).to_csv(out / "oracle_geometry.csv", index=False)
    print(res["summary"].to_string(index=False))
    if args.geometry:
        full = run_full_oracle(adapted, _callable(args.geometry), _callable(args.tracker) if args.tracker else None)
        full.assign(provenance=provenance).to_csv(out / "oracle_full_run.csv", index=False)
        print("full run: median error %.3f m over %d detections" % (full["err_m"].median(), len(full)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
