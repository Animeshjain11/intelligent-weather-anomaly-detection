
import streamlit as st
import pandas as pd
import sqlite3
import subprocess
import sys

from pathlib import Path

st.set_page_config(
    page_title="Weather Reports",
    page_icon="Reports",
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

PDF_PATH = (
    ROOT / "reports" / "generated"
    / "weather_anomaly_report.pdf"
)

st.title("Weather Intelligence Reports")
st.caption(
    "Generate and download weather anomaly analysis reports."
)

# Database summary
conn = sqlite3.connect(DB_PATH)

model_df = pd.read_sql_query("""
    SELECT
        model_name,
        COUNT(*) AS total_records,
        SUM(is_anomaly) AS anomalies
    FROM anomaly_predictions
    GROUP BY model_name
""", conn)

city_df = pd.read_sql_query("""
    SELECT
        w.city,
        p.model_name,
        SUM(p.is_anomaly) AS anomalies
    FROM anomaly_predictions p
    JOIN weather_observations w
    ON p.observation_id = w.id
    GROUP BY w.city, p.model_name
""", conn)

conn.close()

st.header("1. Model Performance Summary")

st.dataframe(
    model_df.rename(columns={
        "model_name": "Model Name",
        "total_records": "Total Records",
        "anomalies": "Detected Anomalies"
    }),
    use_container_width=True,
    hide_index=True
)

st.header("2. City-wise Anomaly Summary")

st.dataframe(
    city_df.rename(columns={
        "city": "City",
        "model_name": "Model Name",
        "anomalies": "Detected Anomalies"
    }),
    use_container_width=True,
    hide_index=True
)

st.divider()

st.header("3. Generate PDF Report")

st.write(
    "Generate a PDF containing dataset overview, "
    "model-wise anomaly counts, city-wise distribution "
    "and SHAP feature importance."
)

if st.button("Generate PDF Report", type="primary"):

    with st.spinner("Generating PDF report..."):

        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "reports" / "generate_pdf_report.py")
            ],
            capture_output=True,
            text=True
        )

    if result.returncode == 0 and PDF_PATH.exists():

        st.success("PDF report generated successfully!")

    else:

        st.error("PDF generation failed.")
        st.code(result.stderr)

if PDF_PATH.exists():

    with open(PDF_PATH, "rb") as pdf_file:

        st.download_button(
            label="Download PDF Report",
            data=pdf_file.read(),
            file_name="weather_anomaly_report.pdf",
            mime="application/pdf"
        )

st.divider()

st.header("4. Download CSV Reports")

csv_files = [
    "model_comparison.csv",
    "anomaly_type_performance.csv",
    "threshold_comparison.csv",
    "global_shap_importance.csv"
]

for filename in csv_files:

    file_path = ROOT / "reports" / "evaluation" / filename

    if file_path.exists():

        with open(file_path, "rb") as file:

            st.download_button(
                label=f"Download {filename}",
                data=file.read(),
                file_name=filename,
                mime="text/csv",
                key=filename
            )

st.caption(
    "Note: Anomaly flags are model-generated candidates, "
    "not confirmed physical sensor faults. "
    "Historical source: Open-Meteo ERA5 reanalysis."
)
