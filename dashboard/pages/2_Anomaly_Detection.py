
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Anomaly Detection",
    page_icon="🔍",
    layout="wide"
)

# Load shared dashboard theme
CSS_PATH = Path(__file__).resolve().parents[1] / "styles.css"
with open(CSS_PATH, encoding="utf-8") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_outputs"
    / "dashboard_test_predictions.csv"
)

@st.cache_data
def load_predictions():
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


st.title("Weather Anomaly Detection")
st.caption("Machine Learning Based Anomaly Analysis | 2025")

try:
    df = load_predictions()
except Exception as e:
    st.error(f"Unable to load predictions: {e}")
    st.stop()


# Sidebar filters
st.sidebar.header("Detection Filters")

selected_city = st.sidebar.selectbox(
    "Select City",
    ["All Cities"] + sorted(df["city"].unique().tolist())
)

model_options = {
    "Isolation Forest": ("if_anomaly", "if_score"),
    "Local Outlier Factor": ("lof_anomaly", "lof_score"),
    "Autoencoder": ("ae_anomaly", "ae_score")
}

selected_model = st.sidebar.selectbox(
    "Select ML Model",
    list(model_options.keys())
)

flag_column, score_column = model_options[selected_model]

# Filter city
filtered_df = df.copy()

if selected_city != "All Cities":
    filtered_df = filtered_df[
        filtered_df["city"] == selected_city
    ]

# Metrics
total_records = len(filtered_df)

anomaly_count = int(
    filtered_df[flag_column].sum()
)

normal_count = total_records - anomaly_count

anomaly_rate = (
    anomaly_count / total_records * 100
    if total_records else 0
)

st.subheader(f"{selected_model} Results")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{total_records:,}")
col2.metric("Anomalies", f"{anomaly_count:,}")
col3.metric("Normal Records", f"{normal_count:,}")
col4.metric("Detection Rate", f"{anomaly_rate:.2f}%")

st.divider()

# Anomaly distribution by city
st.subheader("City-wise Anomaly Distribution")

city_summary = (
    filtered_df.groupby("city")[flag_column]
    .sum()
    .reset_index()
    .rename(columns={flag_column: "Anomalies"})
)

fig = px.bar(
    city_summary,
    x="city",
    y="Anomalies",
    color="city",
    title=f"{selected_model} - City-wise Anomalies",
    text="Anomalies"
)

st.plotly_chart(fig, use_container_width=True)

# Model comparison
st.subheader("ML Model Comparison")

comparison_data = []

for model_name, (flag, score) in model_options.items():
    count = int(filtered_df[flag].sum())

    comparison_data.append({
        "Model": model_name,
        "Anomalies": count,
        "Detection Rate (%)": round(
            count / total_records * 100, 2
        ) if total_records else 0
    })

comparison_df = pd.DataFrame(comparison_data)

st.dataframe(
    comparison_df.rename(columns={
        "Model": "Model Name",
        "Anomalies": "Detected Anomalies",
        "Detection Rate (%)": "Detection Rate (%)"
    }),
    use_container_width=True,
    hide_index=True
)

# Anomaly records
st.subheader("Detected Anomaly Records")

anomalies = filtered_df[
    filtered_df[flag_column] == 1
].copy()

if not anomalies.empty:

    anomalies = anomalies.sort_values(
        score_column,
        ascending=False
    )

    display_columns = [
        "timestamp",
        "city",
        "temperature_c",
        "humidity_percent",
        "rainfall_mm",
        "wind_speed_ms",
        "surface_pressure_hpa",
        score_column
    ]

    st.dataframe(
        anomalies[display_columns].rename(columns={
            "timestamp": "Timestamp",
            "city": "City",
            "temperature_c": "Temperature (°C)",
            "humidity_percent": "Humidity (%)",
            "rainfall_mm": "Rainfall (mm)",
            "wind_speed_ms": "Wind Speed (m/s)",
            "surface_pressure_hpa": "Surface Pressure (hPa)"
        }).rename(columns={
            score_column: "Anomaly Score"
        }),
        use_container_width=True,
        hide_index=True
    )

    csv_data = anomalies.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Anomaly Records CSV",
        data=csv_data,
        file_name="weather_anomaly_records.csv",
        mime="text/csv"
    )

else:
    st.info("No anomalies detected for the selected filters.")

st.caption(
    "Anomaly flags indicate unusual observations identified by "
    "the selected model. They do not confirm physical sensor faults. "
    "Dataset source: Open-Meteo ERA5 reanalysis."
)
