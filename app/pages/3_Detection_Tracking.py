"""Page 3 placeholder - owner: Member 3 (detection, tracking and Kalman filtering).

Member 3 replaces this file with the real Detection & Tracking page. The shell, the shared
sidebar and the cached loaders already live in ``app/app.py``.

Run on its own with:  streamlit run app/pages/3_Detection_Tracking.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd                                  # noqa: E402
import streamlit as st                               # noqa: E402

from src.app_io import (PAGE_INPUTS, PAGES, load_tracks, require_outputs,  # noqa: E402
                     sidebar_controls)

PAGE = "3 · Detection & Tracking"
_name, _file, owner, role, what = next(page for page in PAGES if page[0] == PAGE)

st.set_page_config(page_title="Detection and Tracking", page_icon="🎯", layout="wide")
st.title(PAGE)
st.caption("Owner: %s · %s" % (owner, role))

selection = sidebar_controls()
require_outputs(selection)

st.info("**Placeholder.** %s replaces this file with the real page. The shell, the shared "
        "sidebar and the cached loaders already work, so the real page only adds content."
        % owner, icon="🧩")
st.markdown("**What this page will show.** " + what)

tracks = load_tracks(selection["outputs_dir"], selection["scene"], selection["camera"])
frames = tracks.get("frames", [])
left, right = st.columns([1.2, 1.0], gap="large")
with left:
    overlay = (Path(selection["outputs_dir"]) / selection["scene"] / selection["camera"]
               / "overlay_frames" / ("%03d.jpg" % selection["frame_index"]))
    if overlay.exists():
        st.image(str(overlay), caption="Camera overlay for the selected frame")
    else:
        st.info("No overlay image for this frame yet.")
with right:
    st.markdown("##### Tracks in this run")
    st.write("%d frames · %d tracks in the first frame"
             % (len(frames), len(frames[0].get("targets", [])) if frames else 0))
    if frames:
        st.dataframe(pd.DataFrame(frames[min(selection["frame_index"], len(frames) - 1)]
                                  .get("targets", []))[["track_id", "label", "zone", "truncated"]],
                     hide_index=True, height=240, use_container_width=True)
    st.markdown("##### Files it reads")
    for path in PAGE_INPUTS[PAGE]:
        st.markdown("- `%s`" % path)

st.markdown("---")
st.code("streamlit run app/pages/3_Detection_Tracking.py", language="bash")
