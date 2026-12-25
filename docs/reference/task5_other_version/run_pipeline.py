"""Member 5: end-to-end runner.

    python scripts/run_pipeline.py --project <computer_vision> --raw <nuScenes> --weights <best.pt>
    python scripts/run_pipeline.py --project <computer_vision> --skip-detection     # reuse tracks.json

Steps: detector + geometry + tracker (Member 3) -> warnings and metrics (Member 4) ->
bird's-eye views, 3D video and interactive 3D (Member 5). Everything is written to <project>/outputs.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402

from src import scene_3d_open3d as s3d                          # noqa: E402
from src.config import load_config                              # noqa: E402
from src.warning_model import run_warning_stage, target_state   # noqa: E402
from src.zones import build_zones                               # noqa: E402


def frame_states(records, decisions, cfg, trail_length=8):
    """Scene description of every frame of one sequence, with the trail of every track."""
    # Trails grow as the sequence is read; only the last points are drawn.
    zones, trails = build_zones(cfg), {}
    for rec, dec in zip(records, decisions):
        states = {}
        for t in rec["targets"]:
            trails.setdefault(t["track_id"], []).append(t["pos_xy"])
            states[t["track_id"]] = target_state(t, zones, cfg["ground_truth"])[0]
        yield {"targets": rec["targets"], "states": states, "active_zones": dec["active_zones"],
               "trails": {k: v[-trail_length:] for k, v in trails.items()}, "state": dec["state"],
               "time_s": rec["time_s"]}


def save_bev(state, cfg, path):
    """Top-down PNG: forward is up and left is left."""
    fig, ax = plt.subplots(figsize=(5, 8), dpi=90)
    for item in s3d.build_scene(state, cfg):
        if item["name"] == "grid":
            continue
        for i, j in item["lines"]:
            p = item["points"][[i, j]]
            ax.plot(p[:, 1], p[:, 0], color=item["colour"], lw=1.5)
    for t in state["targets"]:
        ax.text(t["pos_xy"][1], t["pos_xy"][0], str(t["track_id"]), fontsize=8, ha="center")
    ax.set_xlim(15, -15)
    ax.set_ylim(-25, 25)
    ax.set_aspect("equal")
    ax.set_title("t = %.1f s   %s" % (state["time_s"], state["state"]))
    ax.set_xlabel("y left (m)")
    ax.set_ylabel("x forward (m)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render_all(outputs: Path, cfg, scenes=None, cameras=None, html=True) -> int:
    # Open3D when it can render offscreen, matplotlib otherwise.
    renderer = s3d.make_renderer()
    print("3D renderer:", type(renderer).__name__)
    done = 0
    for path in sorted(outputs.glob("scene-*/CAM_*/tracks.json")):
        folder = path.parent
        scene, camera = folder.parent.name, folder.name
        if (scenes and scene not in scenes) or (cameras and camera not in cameras):
            continue
        records = json.loads(path.read_text())
        decisions = json.loads((folder / "warnings.json").read_text())
        (folder / "bev").mkdir(exist_ok=True)
        images, graphs, titles = [], [], []
        for n, state in enumerate(frame_states(records, decisions, cfg)):
            title = "%s %s  t=%.1fs  %s" % (scene, camera, state["time_s"], state["state"])
            save_bev(state, cfg, folder / "bev" / ("%03d.png" % n))
            graph = s3d.build_scene(state, cfg)
            images.append(renderer.render(graph, title))
            graphs.append(graph)
            titles.append(title)
        if not images:
            continue
        s3d.write_video(images, folder / "scene3d.mp4")
        if html:
            try:
                s3d.export_html(graphs, titles, folder / "scene3d.html")
            except ImportError:
                print("plotly is not installed: scene3d.html skipped")
        done += 1
        print("rendered", scene, camera, flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--skip-detection", action="store_true")
    ap.add_argument("--scene", nargs="*")
    ap.add_argument("--camera", nargs="*")
    args = ap.parse_args()
    # Run the three stages in order.
    outputs = args.project / "outputs"
    cfg = load_config()
    if not args.skip_detection:
        if not (args.raw and args.weights):
            ap.error("--raw and --weights are needed unless --skip-detection is used")
        subprocess.check_call([sys.executable, str(CODE_DIR / "scripts" / "evaluate_baselines.py"),
                               "--project", str(args.project), "--raw", str(args.raw),
                               "--weights", str(args.weights)])
    metrics = run_warning_stage(outputs, args.project / "data/adapted/nuscenes_mini", cfg)
    print(metrics[metrics["group"] == "all"].to_string(index=False))
    print("rendered sequences:", render_all(outputs, cfg, args.scene, args.camera))


if __name__ == "__main__":
    main()
