"""Page 2 placeholder - owner: Member 2 (camera geometry, morphology and polygons).

Member 2 replaces this file with the real Geometry & BEV page. The shell, the shared sidebar
and the cached loaders already live in ``app/app.py``.

Run on its own with:  streamlit run app/pages/2_Geometry_BEV.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st                               # noqa: E402

from src.app_io import PAGE_INPUTS, PAGES, require_outputs, sidebar_controls  # noqa: E402

PAGE = "2 · Geometry & BEV"
_name, _file, owner, role, what = next(page for page in PAGES if page[0] == PAGE)

st.set_page_config(page_title="Geometry and BEV", page_icon="📐", layout="wide")
st.title(PAGE)
st.caption("Owner: %s · %s" % (owner, role))

selection = sidebar_controls()
require_outputs(selection)

st.info("**Placeholder.** %s replaces this file with the real page. The shell, the shared "
        "sidebar and the cached loaders already work, so the real page only adds content."
        % owner, icon="🧩")
st.markdown("**What this page will show.** " + what)

run_dir = Path(selection["outputs_dir"]) / selection["scene"] / selection["camera"]
left, right = st.columns([1.2, 1.0], gap="large")
with left:
    bev = run_dir / "bev" / ("%03d.png" % selection["frame_index"])
    if bev.exists():
        st.image(str(bev), caption="Bird's-eye view of the selected frame (written by the runner)")
    else:
        st.info("No bird's-eye image for this frame yet.")
with right:
    st.markdown("##### Files it reads")
    for path in PAGE_INPUTS[PAGE]:
        st.markdown("- `%s`" % path)
    n_bev = len(list((run_dir / "bev").glob("*.png"))) if (run_dir / "bev").exists() else 0
    st.caption("Bird's-eye images in this run: %d" % n_bev)

st.markdown("---")
st.code("streamlit run app/pages/2_Geometry_BEV.py", language="bash")
