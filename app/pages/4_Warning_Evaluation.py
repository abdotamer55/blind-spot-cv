"""Page 4 placeholder - owner: Member 4 (Markov warning model and evaluation).

Member 4 replaces this file with the real Warning & Evaluation page. The shell, the shared
sidebar and the cached loaders already live in ``app/app.py``.

Run on its own with:  streamlit run app/pages/4_Warning_Evaluation.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd                                  # noqa: E402
import streamlit as st                               # noqa: E402

from src.app_io import (PAGE_INPUTS, PAGES, load_metrics, load_warnings,  # noqa: E402
                     require_outputs, sidebar_controls)

PAGE = "4 · Warning & Evaluation"
_name, _file, owner, role, what = next(page for page in PAGES if page[0] == PAGE)

st.set_page_config(page_title="Warning and Evaluation", page_icon="🚨", layout="wide")
st.title(PAGE)
st.caption("Owner: %s · %s" % (owner, role))

selection = sidebar_controls()
require_outputs(selection)

st.info("**Placeholder.** %s replaces this file with the real page. The shell, the shared "
        "sidebar and the cached loaders already work, so the real page only adds content."
        % owner, icon="🧩")
st.markdown("**What this page will show.** " + what)

warnings = load_warnings(selection["outputs_dir"], selection["scene"], selection["camera"])
frames = warnings.get("frames", [])
left, right = st.columns([1.2, 1.0], gap="large")
with left:
    st.markdown("##### Warning decisions in this run")
    if frames:
        table = pd.DataFrame([{"frame_id": f["frame_id"], "state": f["state"],
                               "active zones": ", ".join(f.get("active_zones") or []) or "none",
                               "min TTC (s)": f.get("min_ttc_sec"),
                               "targets": len(f.get("target_ids", []))} for f in frames])
        st.dataframe(table, hide_index=True, height=280, use_container_width=True)
    else:
        st.info("No warning decisions for this run yet.")
with right:
    st.markdown("##### Metrics table")
    metrics = load_metrics(selection["outputs_dir"])
    if metrics.empty:
        st.caption("`outputs/metrics.csv` has headers only: metrics need the real detector, "
                   "tracker and warning model. Member 4 fills it in.")
    else:
        st.dataframe(metrics.head(20), hide_index=True, use_container_width=True)
    st.markdown("##### Files it reads")
    for path in PAGE_INPUTS[PAGE]:
        st.markdown("- `%s`" % path)

st.markdown("---")
st.code("streamlit run app/pages/4_Warning_Evaluation.py", language="bash")
