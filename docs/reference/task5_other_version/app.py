"""Member 5: shell of the web application and the shared loaders.

    streamlit run app/app.py

The application only reads files from the outputs folder; it never runs a model.
"""
import json
import os
import sys
from pathlib import Path

import streamlit as st

OUTPUTS = Path(os.environ.get("CV2_OUTPUTS", "computer_vision/outputs"))


@st.cache_data(show_spinner=False)
def load_json(path: str):
    return json.loads(Path(path).read_text())


def select_sequence(out_dir: Path, needed: str):
    """Sidebar selection of scene and camera, shared by the pages through session state."""
    runs = sorted(out_dir.glob("scene-*/CAM_*/" + needed))
    if not runs:
        st.error("No %s below %s. Run scripts/run_pipeline.py first." % (needed, out_dir))
        st.stop()
    scenes = sorted({p.parts[-3] for p in runs})
    scene = st.sidebar.selectbox("Scene", scenes, index=_index(scenes, "scene"))
    cameras = sorted(p.parts[-2] for p in runs if p.parts[-3] == scene)
    camera = st.sidebar.selectbox("Camera", cameras, index=_index(cameras, "camera"))
    st.session_state["scene"], st.session_state["camera"] = scene, camera
    return out_dir / scene / camera


def _index(options, key):
    value = st.session_state.get(key)
    return options.index(value) if value in options else 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    st.set_page_config(page_title="Truck blind-spot monitoring", layout="wide")
    st.title("Vision-only truck blind-spot monitoring")
    st.markdown("""Pages (left sidebar):
1. **Data Explorer** - dataset and ground truth
2. **Geometry** - morphology and ground-plane projection
3. **Detection & Tracking** - masks, ids and ablations
4. **Warning & Evaluation** - warning timeline, TTC and metrics
5. **Scene 3D** - interactive 3D view and video""")
    st.caption("Results folder: %s (set CV2_OUTPUTS to change it)" % OUTPUTS.resolve())
