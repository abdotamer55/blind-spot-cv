"""Page 4 (Member 4): warning timeline (ground truth, rule FSM, Markov), TTC curve and metric tables."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.app_io import load_warnings, require_outputs, sidebar_controls     # noqa: E402

st.set_page_config(page_title="Warning and Evaluation", layout="wide")
st.title("Warning and Evaluation")
selection = sidebar_controls()
require_outputs(selection)
out_dir = Path(selection["outputs_dir"])
rows = load_warnings(selection["outputs_dir"], selection["scene"], selection["camera"])["frames"]
if rows and "gt_state" not in rows[0]:
    st.info("This run has no ground-truth warning states (stub run). Convert the real results with scripts/convert_outputs.py.")
    st.stop()
levels = {"CLEAR": 0, "MONITOR": 1, "WARNING": 2, "CRITICAL": 3}

st.subheader("Warning level over time (0 CLEAR, 1 MONITOR, 2 WARNING, 3 CRITICAL)")
data = pd.DataFrame([{"time (s)": r["time_s"], "ground truth": levels[r["gt_state"]],
                      "rule FSM": levels[r["fsm_state"]], "Markov": levels[r["state"]]} for r in rows])
st.line_chart(data.set_index("time (s)"))

st.subheader("Minimum time to collision (s)")
curve = pd.DataFrame([{"time (s)": r["time_s"], "TTC": r["min_ttc_sec"]} for r in rows]).set_index("time (s)")
if curve["TTC"].notna().any():
    st.line_chart(curve)
else:
    st.info("No closing target in this sequence.")

st.subheader("Metrics")
if (out_dir / "metrics.csv").exists():
    metrics = pd.read_csv(out_dir / "metrics.csv")
    scene = selection["scene"]
    st.dataframe(metrics[metrics["group"].isin(["all", scene])])
for table in sorted((out_dir / "ablations").glob("*.csv")):
    with st.expander(table.stem):
        st.dataframe(pd.read_csv(table))
