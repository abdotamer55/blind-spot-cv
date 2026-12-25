"""Detection and Tracking page (Member 3). Shows saved results only, no model is run.

Files are written by scripts/evaluate_baselines.py.
Run on its own with:  streamlit run app/pages/3_Detection_Tracking.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Detection and Tracking", layout="wide")
st.title("Detection and Tracking")

DEFAULT_OUT = os.environ.get("CV2_OUTPUTS_DIR",
                          os.environ.get("CV2_OUTPUTS",
                                       str(Path(__file__).resolve().parents[2] / "outputs")))

with st.sidebar:
    out_dir = Path(st.text_input("Results folder", DEFAULT_OUT))

runs = sorted(out_dir.glob("*/*/view.json"))
if not runs:
    st.error("No results in %s. Run scripts/evaluate_baselines.py first." % out_dir)
    st.stop()

with st.sidebar:
    scene = st.selectbox("Scene", sorted({p.parts[-3] for p in runs}))
    camera = st.selectbox("Camera", sorted(p.parts[-2] for p in runs if p.parts[-3] == scene))

folder = out_dir / scene / camera
frames = json.loads((folder / "view.json").read_text())
tab_frame, tab_track, tab_tables = st.tabs(["Frame viewer", "One track", "Ablation tables"])

with tab_frame:
    n = st.slider("Keyframe", 0, len(frames) - 1, 0) if len(frames) > 1 else 0
    image = folder / "overlay_frames" / ("%03d.jpg" % n)
    if image.exists():
        st.image(str(image), caption="Masks and track ids. Grey 'new' = not confirmed yet.")
    else:
        st.warning("No overlay image for this frame.")
    rows = [{"id": o["track_id"], "class": o["label"],
             "x (m)": round(o["smooth_xy"][0], 1), "y (m)": round(o["smooth_xy"][1], 1),
             "rel. speed (m/s)": round(float(np.hypot(*o["kalman_vel"])), 2)}
            for o in frames[n]["objects"] if o["track_id"] is not None]
    st.dataframe(pd.DataFrame(rows) if rows else pd.DataFrame({"info": ["no confirmed tracks"]}))

with tab_track:
    tracks = {}
    for f in frames:
        for o in f["objects"]:
            if o["track_id"] is not None:
                tracks.setdefault(o["track_id"], []).append((f["time_s"], o))
    if not tracks:
        st.info("No confirmed tracks for this camera.")
    else:
        tid = st.selectbox("Track id (longest first)", sorted(tracks, key=lambda k: -len(tracks[k])))
        speed = lambda v: float(np.hypot(*v)) if v else np.nan
        data = pd.DataFrame([{
            "time (s)": t,
            "raw": speed(o["raw_vel"]), "Kalman": speed(o["kalman_vel"]),
            "ground truth": speed(o["gt_vel"]),
        } for t, o in tracks[tid]]).set_index("time (s)")
        st.subheader("Relative speed (m/s)")
        st.line_chart(data)

        points = []
        for t, o in tracks[tid]:
            for name, key in (("raw", "raw_xy"), ("Kalman", "smooth_xy"), ("ground truth", "gt_xy")):
                if o[key]:
                    points.append({"left to right (m)": -o[key][1], "forward x (m)": o[key][0],
                                   "source": name})
        st.subheader("Trajectory in the truck frame")
        st.scatter_chart(pd.DataFrame(points), x="left to right (m)", y="forward x (m)", color="source")

with tab_tables:
    # Member 3 tables, including the comparison with the keypoint baseline (ablation A4).
    tables = sorted((out_dir / "ablations").glob("*.csv"))
    for csv in tables:
        st.subheader(csv.stem)
        st.dataframe(pd.read_csv(csv))
    if not tables:
        st.info("No tables yet.")
