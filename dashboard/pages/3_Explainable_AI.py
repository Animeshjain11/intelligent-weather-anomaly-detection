
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Explainable AI",
    page_icon="🧠",
    layout="wide"
)

# Load shared dashboard theme
CSS_PATH = Path(__file__).resolve().parents[1] / "styles.css"
with open(CSS_PATH, encoding="utf-8") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports" / "evaluation"

st.title("Explainable AI - SHAP Analysis")
st.caption(
    "Understanding why the Isolation Forest model "
    "identifies unusual weather observations."
)

# Load global importance
global_file = REPORTS / "global_shap_importance.csv"

individual_file = (
    REPORTS / "individual_shap_explanation_bhopal.csv"
)

if not global_file.exists() or not individual_file.exists():
    st.error("Required SHAP files are missing.")
    st.stop()

global_df = pd.read_csv(global_file)
individual_df = pd.read_csv(individual_file)

def readable_feature_names(series):
    return (
        series.astype(str)
        .str.replace("_rolling_mean_24h", " Rolling Mean (24h)", regex=False)
        .str.replace("_rolling_std_24h", " Rolling Std (24h)", regex=False)
        .str.replace("_", " ", regex=False)
        .str.title()
    )

global_df["Display Feature"] = readable_feature_names(global_df["Feature"])
individual_df["Display Feature"] = readable_feature_names(individual_df["Feature"])

# Global SHAP
st.header("1. Global Feature Importance")

st.write(
    "Mean absolute SHAP values show how strongly "
    "features influence the model anomaly score "
    "across the sampled observations."
)

fig = px.bar(
    global_df.sort_values("Mean_Absolute_SHAP"),
    x="Mean_Absolute_SHAP",
    y="Display Feature",
    orientation="h",
    title="Global SHAP Feature Importance"
)

st.plotly_chart(fig, use_container_width=True)

global_display_df = global_df[
    ["Display Feature", "Mean_Absolute_SHAP"]
].copy()

global_display_df = global_display_df.rename(columns={
    "Display Feature": "Feature",
    "Mean_Absolute_SHAP": "Mean Absolute SHAP"
})

st.dataframe(
    global_display_df,
    use_container_width=True,
    hide_index=True
)

# Individual SHAP
st.divider()

st.header("2. Individual Anomaly Explanation")

st.info(
    "Example observation: Bhopal, 29 July 2025, 06:00 AM. "
    "This observation was flagged by Isolation Forest, "
    "but its synthetic ground-truth label was normal."
)

individual_df = individual_df.sort_values(
    "Absolute_Impact",
    ascending=True
)

fig2 = px.bar(
    individual_df,
    x="SHAP_Value",
    y="Display Feature",
    orientation="h",
    color="SHAP_Value",
    color_continuous_midpoint=0,
    title="Individual SHAP Feature Contributions"
)

st.plotly_chart(fig2, use_container_width=True)

st.write(
    "Positive SHAP values increase the anomaly score. "
    "Negative SHAP values decrease the anomaly score."
)

individual_display_df = individual_df.sort_values(
    "Absolute_Impact",
    ascending=False
)[["Display Feature", "SHAP_Value", "Absolute_Impact"]].copy()

individual_display_df = individual_display_df.rename(columns={
    "Display Feature": "Feature",
    "SHAP_Value": "SHAP Value",
    "Absolute_Impact": "Absolute Impact"
})

st.dataframe(
    individual_display_df,
    use_container_width=True,
    hide_index=True
)

# Individual SHAP Contribution Waterfall
st.divider()
st.header("3. Individual SHAP Contribution Waterfall")

waterfall_df = individual_df.copy()
waterfall_df = waterfall_df.sort_values(
    "Absolute_Impact", ascending=False
).reset_index(drop=True)

waterfall_df["Display Feature"] = readable_feature_names(waterfall_df["Feature"])

fig3 = go.Figure(go.Waterfall(
    orientation="h",
    measure=["relative"] * len(waterfall_df),
    x=waterfall_df["SHAP_Value"],
    y=waterfall_df["Display Feature"],
    text=[f"{v:+.4f}" for v in waterfall_df["SHAP_Value"]],
    textposition="outside",
    increasing={"marker": {"color": "#22D3EE"}},
    decreasing={"marker": {"color": "#FB7185"}},
    connector={"line": {"color": "#64748B", "width": 1}},
    hovertemplate=(
        "<b>%{y}</b><br>"
        "SHAP Contribution: %{x:.6f}"
        "<extra></extra>"
    )
))

fig3.update_layout(
    title="How Each Feature Contributes to the Anomaly Score",
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.65)",
    font={"color": "#E2E8F0", "family": "Arial"},
    xaxis_title="SHAP Contribution",
    yaxis_title="Weather Features",
    height=720,
    margin={"l": 20, "r": 45, "t": 75, "b": 55},
    showlegend=False
)

fig3.update_xaxes(
    zeroline=True,
    zerolinecolor="#94A3B8",
    gridcolor="rgba(148,163,184,0.15)"
)
fig3.update_yaxes(
    gridcolor="rgba(148,163,184,0.08)"
)

st.plotly_chart(fig3, use_container_width=True)

st.caption(
    "This chart displays individual SHAP contributions in descending "
    "order of absolute impact. It is a contribution waterfall, not an "
    "exact SHAP cumulative waterfall, because the exported CSV does "
    "not contain the explainer base value."
)

st.caption(
    "SHAP explains model behaviour, not physical sensor faults. "
    "Global importance is based on a sample of 300 observations."
)
