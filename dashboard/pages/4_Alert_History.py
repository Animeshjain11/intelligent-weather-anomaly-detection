
import streamlit as st
import pandas as pd
import sqlite3
from pathlib import Path
import plotly.express as px

st.set_page_config(
    page_title="Alert History",
    page_icon="bell",
    layout="wide"
)

# Load shared dashboard theme
CSS_PATH = Path(__file__).resolve().parents[1] / "styles.css"
with open(CSS_PATH, encoding="utf-8") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)


ROOT = Path(__file__).resolve().parents[2]

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database.bootstrap import ensure_demo_database

ensure_demo_database()
DB_PATH = ROOT / "database" / "weather_anomaly.db"


@st.cache_data
def load_alerts():
    conn = sqlite3.connect(DB_PATH)

    df = pd.read_sql_query("""
        SELECT
            a.id,
            w.city,
            w.timestamp,
            a.model_name,
            a.alert_message,
            a.severity,
            a.status,
            a.created_at
        FROM alert_history a
        JOIN weather_observations w
        ON a.observation_id = w.id
        ORDER BY a.id DESC
    """, conn)

    conn.close()
    return df


st.title("Anomaly Alert History")
st.caption("Database-backed anomaly alerts")

df = load_alerts()

if df.empty:
    st.info("No alerts available.")
    st.stop()

col1, col2, col3 = st.columns(3)

col1.metric("Total Alerts", len(df))
col2.metric("Cities Affected", df["city"].nunique())
col3.metric("Models", df["model_name"].nunique())

st.divider()

st.sidebar.header("Alert Filters")

cities = ["All Cities"] + sorted(df["city"].unique())

selected_city = st.sidebar.selectbox(
    "City",
    cities
)

models = ["All Models"] + sorted(df["model_name"].unique())

selected_model = st.sidebar.selectbox(
    "Model",
    models
)

filtered = df.copy()

if selected_city != "All Cities":
    filtered = filtered[filtered["city"] == selected_city]

if selected_model != "All Models":
    filtered = filtered[filtered["model_name"] == selected_model]

st.subheader("Alert Distribution by Model")

summary = (
    filtered.groupby("model_name")
    .size()
    .reset_index(name="Alerts")
)

fig = px.bar(
    summary,
    x="model_name",
    y="Alerts",
    color="model_name",
    text="Alerts",
    title="Model-wise Alert Count"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Alert Records")

st.dataframe(
    filtered.rename(columns={
        "id": "Alert ID",
        "city": "City",
        "timestamp": "Observation Time",
        "model_name": "Model Name",
        "alert_message": "Alert Message",
        "severity": "Severity",
        "status": "Status",
        "created_at": "Alert Created At"
    }),
    use_container_width=True,
    hide_index=True
)

csv = filtered.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Alert History CSV",
    csv,
    file_name="weather_alert_history.csv",
    mime="text/csv"
)

st.caption(
    "Alerts represent model-flagged unusual observations, "
    "not confirmed sensor faults."
)
