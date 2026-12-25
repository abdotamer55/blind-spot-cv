"""Streamlit shell for the blind-spot web application (Member 5).

This file is the entry point: it builds the navigation and runs the pages.

    streamlit run app/app.py

The shared state - the cached loaders, the scene/camera/frame sidebar and the page
directory - lives in ``src/app_io.py``, because when Streamlit runs this file the module
name ``app`` belongs to the running script and a page could not import it. A single page
also runs on its own, which is handy while a page owner is developing:

    streamlit run app/pages/5_Scene_3D.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd                                  # noqa: E402
import streamlit as st                               # noqa: E402

from src.app_io import (PAGES, load_index, provenance_note,  # noqa: E402
                        scene_state, sidebar_controls)

st.set_page_config(page_title="Truck Blind-Spot Monitor", page_icon="🚚", layout="wide")


def overview() -> None:
    """Landing page: what the application is, the current frame and the run inventory."""
    st.title("Truck blind-spot monitor")
    st.caption("Vision-only blind-spot detection, speed estimation and 3D scene · "
               "Computer Vision course project · schema 2.0")

    selection = sidebar_controls()
    note = provenance_note(selection.get("provenance", "unknown"))
    if note:
        st.warning(note, icon="⚠️")

    if selection.get("scene"):
        state = scene_state(selection["outputs_dir"], selection["scene"], selection["camera"],
                            selection["frame_index"])
        if state is not None:
            left, right = st.columns([3, 2], gap="large")
            run_dir = Path(selection["outputs_dir"]) / selection["scene"] / selection["camera"]
            with left:
                overlay = run_dir / "overlay_frames" / ("%03d.jpg" % selection["frame_index"])
                bev = run_dir / "bev" / ("%03d.png" % selection["frame_index"])
                if overlay.exists():
                    st.image(str(overlay), caption="Camera overlay of the selected frame "
                                                   "(stub canvas: the dataset images are not in "
                                                   "the repository)")
                if bev.exists():
                    st.image(str(bev), caption="Bird's-eye view of the same frame")
            with right:
                st.markdown("#### Current frame")
                c1, c2 = st.columns(2)
                c1.metric("Warning state", state.warning_state)
                c2.metric("Vehicles", len(state.targets))
                c3, c4 = st.columns(2)
                c3.metric("Zones occupied", ", ".join(state.active_zones) or "none")
                risk = [t.risk_ttc_sec for t in state.targets if t.risk_ttc_sec is not None]
                c4.metric("Min risk TTC", "%.1f s" % min(risk) if risk else "n/a")
                st.caption("Scene `%s` · camera `%s` · frame %d · t = %.2f s"
                           % (selection["scene"], selection["camera"],
                              selection["frame_index"], state.time_s))
                st.markdown("---")
                st.markdown("**Start here:** page 5 draws the 3D scene of this frame.")

    st.markdown("---")
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("What each page shows")
        st.dataframe(pd.DataFrame(
            [{"Page": name, "Owner": owner, "Module": role, "Content": what}
             for name, _file, owner, role, what in PAGES]),
            hide_index=True, use_container_width=True)
    with right:
        st.subheader("Available runs")
        runs = load_index(selection.get("outputs_dir", "")).get("runs", [])
        if runs:
            st.dataframe(pd.DataFrame(runs)[["scene", "camera", "n_frames", "provenance"]],
                         hide_index=True, use_container_width=True)
        else:
            st.info("No runs yet. Run `python scripts/run_pipeline.py`.")
        st.caption("Listed in `outputs/index.json`, written by `scripts/run_pipeline.py`.")

    with st.expander("How to run this application", expanded=False):
        st.code(
            "pip install -r requirements.txt\n"
            "python scripts/run_pipeline.py --frames 12     # writes outputs/\n"
            "streamlit run app/app.py                       # opens the five pages",
            language="bash")
        st.markdown(
            "Every page reads `outputs/` only: no model runs in the app, so the demo needs no "
            "GPU and no dataset. The sidebar picks a scene, a camera and a frame, and the "
            "selection follows you across the five pages.")


NAVIGATION = [
    st.Page(overview, title="Overview", icon="🚚", url_path="overview", default=True),
    st.Page("pages/1_Data_Explorer.py", title="1 · Data Explorer", icon="🗂️",
            url_path="data-explorer"),
    st.Page("pages/2_Geometry_BEV.py", title="2 · Geometry & BEV", icon="📐",
            url_path="geometry-bev"),
    st.Page("pages/3_Detection_Tracking.py", title="3 · Detection & Tracking", icon="🎯",
            url_path="detection-tracking"),
    st.Page("pages/4_Warning_Evaluation.py", title="4 · Warning & Evaluation", icon="🚨",
            url_path="warning-evaluation"),
    st.Page("pages/5_Scene_3D.py", title="5 · Scene 3D", icon="🧊", url_path="scene-3d"),
]

st.navigation(NAVIGATION).run()
