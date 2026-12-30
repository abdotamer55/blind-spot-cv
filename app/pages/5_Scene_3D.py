"""Scene 3D page (Member 5).

The interactive 3D view of one frame: the virtual truck, the left and right blind-spot
zones, one box per tracked vehicle coloured by its warning state, and the trajectory
trails. It is synchronized with the frame slider in the sidebar, and it shows the rendered
Open3D video and the exported geometry for the same scene and camera.

Run on its own with:  streamlit run app/pages/5_Scene_3D.py
or as a page of the full application (app/app.py).
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd                      # noqa: E402
import streamlit as st                   # noqa: E402

from src.app_io import (frame_states, load_tracks, load_warnings, provenance_note,  # noqa: E402
                     require_outputs, scene_state, sidebar_controls)
from src.scene_3d_open3d import (STATE_COLORS, STATE_LABELS, export_plotly_html,  # noqa: E402
                                 plotly_figure, render_video, scenes_from_frames)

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
    st.plotly_chart(plotly_figure(state, height=640), width="stretch",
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
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=260, width="stretch")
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
# Downloads: the whole sequence as an interactive HTML page or as an MP4 video
# ---------------------------------------------------------------------------------------
st.markdown("---")
st.subheader("Download this run")
run_dir = Path(outputs_dir) / scene / camera
name = "%s_%s_scene3d" % (scene, camera)
# The key changes when the results change, so an old file is never offered for new data.
run_key = (str(run_dir), (run_dir / "tracks.json").stat().st_mtime,
           (run_dir / "warnings.json").stat().st_mtime)


@st.cache_data(show_spinner="Building the HTML page...")
def build_html(key, _frames) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        path = export_plotly_html(scenes_from_frames(_frames), Path(tmp) / "scene.html",
                                  include_plotlyjs=True)   # works without internet
        return Path(path).read_bytes()


@st.cache_data(show_spinner="Rendering the video, this can take a minute...")
def build_video(key, _frames) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        # matplotlib renders on every machine; the Open3D window renderer can crash here.
        path = render_video(scenes_from_frames(_frames), Path(tmp) / "scene.mp4", fps=2,
                            backend="matplotlib")
        return Path(path).read_bytes()


html_col, video_col = st.columns(2, gap="large")
with html_col:
    st.markdown("##### Interactive HTML page")
    st.caption("All %d frames with a slider and a play button. Open it in any browser." % len(frames))
    st.download_button("⬇️ Download HTML page", data=build_html(run_key, frames),
                       file_name=name + ".html", mime="text/html")
with video_col:
    st.markdown("##### MP4 video")
    st.caption("All %d frames of the 3D view. Create it first, then download." % len(frames))
    if st.button("🎬 Create video"):
        st.session_state["video_run"] = run_key
    if st.session_state.get("video_run") == run_key:
        video_bytes = build_video(run_key, frames)
        st.video(video_bytes)
        st.download_button("⬇️ Download video", data=video_bytes,
                           file_name=name + ".mp4", mime="video/mp4")

with st.expander("Where the data on this page comes from"):
    st.markdown(
        "* **Vehicles:** YOLOv8n-seg detections, placed on the road by the Task 2 geometry and "
        "tracked over time (`tracks.json`).\n"
        "* **Warning states:** the Task 4 warning model (`warnings.json`).\n"
        "* **Truck and blind-spot zones:** `configs/system_config.yaml`.\n"
        "* **Limit:** distances are estimates from one camera and a flat-road assumption, "
        "so they are less accurate far from the truck.")
