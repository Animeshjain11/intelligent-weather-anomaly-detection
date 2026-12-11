
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="AI Weather Intelligence",
    page_icon="🌦️",
    layout="wide"
)

# Load custom dashboard styling
CSS_PATH = Path(__file__).resolve().parent / "styles.css"
with open(CSS_PATH, encoding="utf-8") as css_file:
    st.markdown(f"<style>{css_file.read()}</style>", unsafe_allow_html=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data/raw/all_cities_weather_2021_2025.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

st.title("AI/ML Weather Intelligence Platform")
st.caption("Historical Weather Monitoring | Delhi • Bhopal • Mumbai")

try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load weather dataset: {e}")
    st.stop()

# Sidebar filters
st.sidebar.header("Dashboard Filters")

cities = sorted(df["city"].unique().tolist())

selected_city = st.sidebar.selectbox(
    "Select City",
    cities
)

city_df = df[df["city"] == selected_city].copy()

st.divider()

# Date filter
min_date = city_df["timestamp"].min().date()
max_date = city_df["timestamp"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range

    filtered_df = city_df[
        (city_df["timestamp"].dt.date >= start_date) &
        (city_df["timestamp"].dt.date <= end_date)
    ]
else:
    filtered_df = city_df

# KPI metrics based on selected city and date range
st.subheader(f"{selected_city} - Weather Overview")

if filtered_df.empty:
    st.warning("No weather records found for the selected date range.")
    st.stop()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Temperature", f"{filtered_df['temperature_c'].mean():.2f} °C")
col2.metric("Humidity", f"{filtered_df['humidity_percent'].mean():.2f} %")
col3.metric("Rainfall", f"{filtered_df['rainfall_mm'].mean():.2f} mm")
col4.metric("Wind Speed", f"{filtered_df['wind_speed_ms'].mean():.2f} m/s")

st.subheader("Weather Trends")

parameter = st.selectbox(
    "Select Weather Parameter",
    {
        "Temperature (°C)": "temperature_c",
        "Humidity (%)": "humidity_percent",
        "Rainfall (mm)": "rainfall_mm",
        "Wind Speed (m/s)": "wind_speed_ms",
        "Surface Pressure (hPa)": "surface_pressure_hpa"
    }
)

parameter_map = {
    "Temperature (°C)": "temperature_c",
    "Humidity (%)": "humidity_percent",
    "Rainfall (mm)": "rainfall_mm",
    "Wind Speed (m/s)": "wind_speed_ms",
    "Surface Pressure (hPa)": "surface_pressure_hpa"
}

column = parameter_map[parameter]

fig = px.line(
    filtered_df,
    x="timestamp",
    y=column,
    title=f"{parameter} - {selected_city}",
    labels={"timestamp": "Date", column: parameter}
)

fig.update_layout(height=450)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Weather Data Preview")

display_df = filtered_df.head(100).rename(columns={
    "timestamp": "Timestamp",
    "city": "City",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "elevation_m": "Elevation (m)",
    "temperature_c": "Temperature (°C)",
    "humidity_percent": "Humidity (%)",
    "rainfall_mm": "Rainfall (mm)",
    "wind_speed_ms": "Wind Speed (m/s)",
    "wind_direction_degrees": "Wind Direction (°)",
    "surface_pressure_hpa": "Surface Pressure (hPa)"
})

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Source: Open-Meteo ERA5 historical reanalysis. "
    "These are not direct AWS sensor measurements."
)
