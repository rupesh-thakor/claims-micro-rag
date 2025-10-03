# dashboard.py
# Streamlit app to visualize eval + stress test results for Claims Micro-RAG.

import streamlit as st
import pandas as pd
import os, subprocess
import altair as alt


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def run_eval():
    with st.spinner("Running eval.py..."):
        subprocess.run(["python", "eval.py"], check=False)
    st.success("Eval done.")


def run_stress():
    with st.spinner("Running eval.py --stress..."):
        subprocess.run(["python", "eval.py", "--stress"], check=False)
    st.success("Stress test done.")


# --- UI Setup ---
st.set_page_config(page_title="Claims Micro-RAG Dashboard", layout="wide")
st.title("Claims Micro-RAG Dashboard")

col1, col2 = st.columns(2)
with col1:
    if st.button("Run Eval"):
        run_eval()
with col2:
    if st.button("Run Stress Tests"):
        run_stress()

# --- Load Results ---
df_threshold = load_csv("threshold_results.csv")
df_stress = load_csv("stress_results.csv")

# --- Eval Metrics Section ---
st.subheader("Eval Metrics")
if not df_threshold.empty:
    st.success("threshold_results.csv loaded")
    st.dataframe(df_threshold)

    # ✅ FIX: use MIN_SCORE instead of Threshold
    st.subheader("Threshold Tuning (Quick View)")
    st.line_chart(
        df_threshold.set_index("MIN_SCORE")[["HitRate", "Precision", "Recall", "MRR", "nDCG"]]
    )

    # 🔥 Upgrade: Local vs Azure comparison with Altair
    st.subheader("Threshold Tuning (Local vs Azure)")
    chart = (
        alt.Chart(df_threshold)
        .mark_line(point=True)
        .encode(
            x="MIN_SCORE:O",
            y=alt.Y("value:Q", title="Score"),
            color="Mode:N",
            column="variable:N"
        )
        .transform_fold(
            ["HitRate", "Precision", "Recall", "MRR", "nDCG"],
            as_=["variable", "value"]
        )
    )
    st.altair_chart(chart, use_container_width=True)

else:
    st.warning("threshold_results.csv not found – click Run Eval.")

# --- Stress Test Section ---
st.subheader("Stress Test Metrics")
if not df_stress.empty:
    st.success("stress_results.csv loaded")
    st.dataframe(df_stress)

    grouped = df_stress.groupby("Type").agg(
        HitRate=("Hit", "mean"),
        AvgScore=("GroundingScore", "mean"),
        AvgLatency=("LatencyMs", "mean"),
    )

    st.write("### Aggregated Stress Results")
    st.dataframe(grouped)
    st.bar_chart(grouped[["HitRate", "AvgScore"]])

else:
    st.warning("stress_results.csv not found – click Run Stress Tests.")
