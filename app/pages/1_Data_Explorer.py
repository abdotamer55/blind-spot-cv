"""Page 1 placeholder - owner: Member 1 (data, ground truth and baselines).

This file exists so the application has all five pages from day one. Member 1 replaces it
with the real Data Explorer page; nothing else has to change, because the sidebar controls
and the cached loaders already live in ``app/app.py``.

Run on its own with:  streamlit run app/pages/1_Data_Explorer.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd                                  # noqa: E402
import streamlit as st                               # noqa: E402

from src.app_io import PAGE_INPUTS, PAGES, load_index, require_outputs, sidebar_controls  # noqa: E402

PAGE = "1 · Data Explorer"
_name, _file, owner, role, what = next(page for page in PAGES if page[0] == PAGE)

st.set_page_config(page_title="Data Explorer", page_icon="🗂️", layout="wide")
st.title(PAGE)
st.caption("Owner: %s · %s" % (owner, role))

selection = sidebar_controls()
require_outputs(selection)

st.info("**Placeholder.** %s replaces this file with the real page. The shell, the shared "
        "sidebar and the cached loaders already work, so the real page only adds content."
        % owner, icon="🧩")
st.markdown("**What this page will show.** " + what)

left, right = st.columns(2)
with left:
    st.markdown("##### Files it reads")
    for path in PAGE_INPUTS[PAGE]:
        st.markdown("- `%s`" % path)
with right:
    st.markdown("##### What exists right now")
    index = load_index(selection["outputs_dir"])
    runs = index.get("runs", [])
    if runs:
        st.dataframe(pd.DataFrame(runs)[["scene", "camera", "n_frames", "provenance"]],
                     hide_index=True, use_container_width=True)
    else:
        st.caption("No pipeline runs yet.")
    adapted = ROOT / "data" / "adapted"
    st.caption("Adapted dataset: %s" % ("present" if any(adapted.rglob("manifest.json"))
                                        else "not in this checkout (Member 1 produces it)"))

st.markdown("---")
st.code("streamlit run app/pages/1_Data_Explorer.py", language="bash")
