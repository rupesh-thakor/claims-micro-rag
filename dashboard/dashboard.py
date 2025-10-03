"""
dashboard.py

Streamlit dashboard for Claims Micro-RAG evaluation.
Shows metrics, plots, and stress-test results.
"""

import streamlit as st
import pandas as pd
import os
import subprocess

#  Helpers 
def load_csv(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def run_eval():
    """Re-run eval.py to regenerate results."""
    with st.spinner("Running eval..."):
        subprocess.run(["python", "eval.py"], check=False)
    st.success("Eval completed!")


def run_stress():
    """Re-run eval.py in stress mode."""
    with st.spinner("Running stress tests..."):
        subprocess.run(["python", "eval.py", "--stress"], check=False)
    st.success("Stress eval completed!")


#  Streamlit UI 
st.set_page_config(page_title="Claims Micro-RAG Dashboard", layout="wide")

st.title("Claims Micro-RAG Evaluation Dashboard")

# Buttons to regenerate
col1, col2 = st.columns(2)
with col1:
    if st.button("Run Eval"):
        run_eval()
with col2:
    if st.button("Run Stress Tests"):
        run_stress()

# Load data
threshold_path = "threshold_results.csv"
stress_path = "stress_results.csv"

df_threshold = load_csv(threshold_path)
df_stress = load_csv(stress_path)

st.subheader("Evaluation Metrics")

if not df_threshold.empty:
    st.success(f"Loaded {threshold_path}")
    st.dataframe(df_threshold)

    # Plot baseline metrics
    st.subheader("Threshold Tuning")
    st.line_chart(
        df_threshold.set_index("Threshold")[["HitRate", "Precision", "Recall", "MRR", "nDCG"]]
    )
else:
    st.warning("No threshold_results.csv found. Run Eval to generate it.")

# Stress results
st.subheader("Stress Test Results")

if not df_stress.empty:
    st.success(f"Loaded {stress_path}")
    st.dataframe(df_stress)

    # Group by type (Synthetic vs Adversarial)
    metrics = df_stress.groupby("Type").agg(
        HitRate=("Hit", "mean"),
        AvgScore=("GroundingScore", "mean"),
        AvgLatency=("LatencyMs", "mean"),
    )

    st.write("### Aggregated Stress Results")
    st.dataframe(metrics)

    # Plot comparison
    st.bar_chart(metrics[["HitRate", "AvgScore"]])

else:
    st.warning("No stress_results.csv found. Run Stress Tests to generate it.")
