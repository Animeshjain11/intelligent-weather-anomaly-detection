
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Explainable AI",
    page_icon="🧠",
    layout="wide"
)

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
    y="Feature",
    orientation="h",
    title="Global SHAP Feature Importance"
)

st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    global_df,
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
    y="Feature",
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

st.dataframe(
    individual_df.sort_values(
        "Absolute_Impact",
        ascending=False
    ),
    use_container_width=True,
    hide_index=True
)

# Existing waterfall image
st.divider()

st.header("3. Individual SHAP Waterfall Plot")

waterfall_path = (
    REPORTS / "individual_shap_waterfall_bhopal.png"
)

if waterfall_path.exists():
    st.image(
        str(waterfall_path),
        caption="Individual anomaly explanation - Bhopal",
        use_container_width=True
    )
else:
    st.warning(
        "Waterfall image has not been exported yet. "
        "The feature contribution chart is available above."
    )

st.caption(
    "SHAP explains model behaviour, not physical sensor faults. "
    "Global importance is based on a sample of 300 observations."
)
