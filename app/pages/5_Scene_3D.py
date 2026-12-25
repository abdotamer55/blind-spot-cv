"""Scene 3D page (Member 5).

The interactive 3D view of one frame: the virtual truck, the left and right blind-spot
zones, one box per tracked vehicle coloured by its warning state, and the trajectory
trails. It is synchronized with the frame slider in the sidebar, and it shows the rendered
Open3D video and the exported geometry for the same scene and camera.

Run on its own with:  streamlit run app/pages/5_Scene_3D.py
or as a page of the full application (app/app.py).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd                      # noqa: E402
import streamlit as st                   # noqa: E402

from src.app_io import (frame_states, load_tracks, load_warnings, provenance_note,  # noqa: E402
                     require_outputs, scene_state, sidebar_controls)
from src.scene_3d_open3d import STATE_COLORS, STATE_LABELS, plotly_figure  # noqa: E402

st.set_page_config(page_title="Scene 3D", page_icon="🧊", layout="wide")
st.title("5 · Scene 3D")
st.caption("Owner: Member 5 · 3D scene, integration and web app. Truck frame: origin on the "
           "road under the rear axle, **X forward, Y left, Z up**, all distances in metres.")

selection = sidebar_controls()
require_outputs(selection)

note = provenance_note(selection.get("provenance", "unknown"))
if note:
    st.warning(note, icon="⚠️")

outputs_dir, scene, camera = selection["outputs_dir"], selection["scene"], selection["camera"]
tracks = load_tracks(outputs_dir, scene, camera)
warnings = load_warnings(outputs_dir, scene, camera)
frames = frame_states(tracks, warnings)
if not frames:
    st.error("`tracks.json` holds no frames for %s / %s." % (scene, camera))
    st.stop()

frame_index = max(0, min(int(selection["frame_index"]), len(frames) - 1))
frame = frames[frame_index]
state = scene_state(outputs_dir, scene, camera, frame_index)

# ---------------------------------------------------------------------------------------
# 3D view and frame readout
# ---------------------------------------------------------------------------------------
left, right = st.columns([2.3, 1.0], gap="large")
with left:
    st.plotly_chart(plotly_figure(state, height=640), use_container_width=True,
                    config={"displaylogo": False, "scrollZoom": True})
    st.caption("Drag to orbit, scroll to zoom. One box per tracked vehicle, coloured by its "
               "warning state; the thin line on the ground is the trail of each track up to "
               "this frame. The wireframe is the 10.0 × 2.55 × 3.8 m truck envelope.")

with right:
    st.markdown("#### Frame %d of %d" % (frame_index + 1, len(frames)))
    st.markdown(
        "<div style='font-size:2.0rem;font-weight:600;line-height:1.1;color:%s'>%s</div>"
        "<div style='color:#6b7280;margin-bottom:0.6rem'>frame-level warning state</div>"
        % ("#%02x%02x%02x" % tuple(int(c * 255) for c in STATE_COLORS.get(state.warning_state,
                                                                        STATE_COLORS["CLEAR"])),
           state.warning_state),
        unsafe_allow_html=True)

    risk = [t.risk_ttc_sec for t in state.targets if t.risk_ttc_sec is not None]
    c1, c2 = st.columns(2)
    c1.metric("Vehicles in frame", len(state.targets))
    c2.metric("Zones occupied", ", ".join(state.active_zones) or "none")
    c3, c4 = st.columns(2)
    c3.metric("Min risk TTC", "%.1f s" % min(risk) if risk else "n/a")
    c4.metric("Ego speed", "%.1f m/s" % state.ego_speed_mps if state.ego_speed_mps is not None else "n/a")
    st.caption("t = %.2f s · %d of %d vehicles carry a defined risk TTC"
               % (state.time_s, len(risk), len(state.targets)))

    st.markdown("##### Warning states")
    legend = " ".join(
        "<span style='display:inline-block;width:10px;height:10px;border-radius:2px;"
        "background:#%02x%02x%02x;margin-right:6px'></span>%s"
        % (tuple(int(c * 255) for c in STATE_COLORS[name]) + (name,)) for name in STATE_LABELS)
    st.markdown(legend, unsafe_allow_html=True)

    st.markdown("##### Vehicles in this frame")
    rows = [{"track": t.track_id, "class": t.label, "zone": t.zone, "state": t.state,
             "risk TTC (s)": None if t.risk_ttc_sec is None else round(float(t.risk_ttc_sec), 1),
             "motion": t.motion_state, "truncated": t.truncated}
            for t in sorted(state.targets, key=lambda t: (t.zone == "none", t.track_id))]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=260, use_container_width=True)
    else:
        st.info("No tracked vehicle in this frame.")

# ---------------------------------------------------------------------------------------
# Warning timeline: the frame slider moves the marker
# ---------------------------------------------------------------------------------------
st.markdown("---")
st.subheader("Warning timeline")
timeline = pd.DataFrame([{
    "t (s)": round(float(f["time_s"]), 2),
    "risk TTC (s)": f.get("min_ttc_sec"),
    "state": STATE_LABELS.index(f["warning_state"]) if f["warning_state"] in STATE_LABELS else 0,
} for f in frames]).set_index("t (s)")
timeline["frame"] = range(1, len(timeline) + 1)
st.line_chart(timeline[["risk TTC (s)"]], height=180)
st.caption("Current frame: %d (t = %.2f s). States on this run: %s"
           % (frame_index + 1, frame["time_s"],
              ", ".join(sorted({f["warning_state"] for f in frames}))))

# ---------------------------------------------------------------------------------------
# Rendered output for the same scene and camera
# ---------------------------------------------------------------------------------------
st.markdown("---")
st.subheader("Rendered Open3D output")
video_col, data_col = st.columns([1.4, 1.0], gap="large")
run_dir = Path(outputs_dir) / scene / camera
with video_col:
    video = run_dir / "scene3d.mp4"
    if video.exists():
        st.video(str(video))
        st.caption("`scene3d.mp4` — offscreen Open3D render of every frame of this run, "
                   "the same geometry the interactive view above draws.")
    else:
        st.info("No `scene3d.mp4` video for this run (the real results do not include one). "
                "The interactive 3D view above shows the same frames.")

with data_col:
    st.markdown("##### Files this page reads")
    for name in ("tracks.json", "warnings.json", "scene3d.mp4", "scene3d.html",
                 "scene3d_last_frame.ply"):
        path = run_dir / name
        st.markdown("%s `%s`" % ("✅" if path.exists() else "—", name))
    html = run_dir / "scene3d.html"
    if html.exists():
        st.download_button("Download the interactive HTML", data=html.read_bytes(),
                           file_name="%s_%s_scene3d.html" % (scene, camera), mime="text/html")
    ply = run_dir / "scene3d_last_frame.ply"
    if ply.exists():
        st.download_button("Download the last frame as PLY", data=ply.read_bytes(),
                           file_name="%s_%s_last_frame.ply" % (scene, camera),
                           mime="application/octet-stream")
    st.caption("`scene3d.html` is the whole sequence with its own slider and play button; "
               "the PLY opens in MeshLab or Blender without a display.")

with st.expander("What is real on this page and what is still a stub"):
    st.markdown(
        "* **Real:** the scene builder, the Open3D offscreen render, the Plotly export and the "
        "MP4 stitching (`src/scene_3d_open3d.py`).\n"
        "* **Real:** the truck geometry and the blind-spot polygons, read from "
        "`configs/system_config.yaml` (the team's frozen config).\n"
        "* **Stub:** the vehicles. Detection, geometry, tracking and the warning states are the "
        "stub stages in `scripts/run_pipeline.py`, so the boxes come from the fixture's "
        "annotations and the demo sequence is rolled forward from one real keyframe.\n"
        "* Once Member 3's `detector_tracker.py` and Member 4's `warning_model.py` land, this "
        "page reads their `tracks.json` and `warnings.json` unchanged.")
