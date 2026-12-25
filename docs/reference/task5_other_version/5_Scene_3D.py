"""Page 5 (Member 5): interactive 3D view, rendered video, camera overlay and bird's-eye view per frame."""
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import OUTPUTS, load_json, select_sequence      # noqa: E402

st.set_page_config(page_title="Scene 3D", layout="wide")
st.title("Scene 3D")
out_dir = Path(st.sidebar.text_input("Results folder", str(OUTPUTS)))
folder = select_sequence(out_dir, "warnings.json")
rows = load_json(str(folder / "warnings.json"))

n = st.slider("Keyframe", 0, len(rows) - 1, 0) if len(rows) > 1 else 0
st.metric("Warning state", rows[n]["state"])
left, right = st.columns(2)
overlay, bev = folder / "overlay_frames" / ("%03d.jpg" % n), folder / "bev" / ("%03d.png" % n)
if overlay.exists():
    left.image(str(overlay), caption="Camera")
if bev.exists():
    right.image(str(bev), caption="Bird's-eye view")
if (folder / "scene3d.html").exists():
    components.html((folder / "scene3d.html").read_text(encoding="utf-8"), height=650)
if (folder / "scene3d.mp4").exists():
    st.video(str(folder / "scene3d.mp4"))
