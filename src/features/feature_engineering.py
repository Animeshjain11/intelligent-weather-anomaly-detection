
"""
Weather Data Cleaning and Feature Engineering

Project:
AI/ML-Based Intelligent Anomaly Detection System
for Automatic Weather Stations

Input:
data/raw/all_cities_weather_2021_2025.csv

Output:
data/processed/weather_features.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "all_cities_weather_2021_2025.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_FILE = (
    OUTPUT_DIR / "weather_features.csv"
)

WEATHER_COLUMNS = [
    "temperature_c",
    "humidity_percent",
    "rainfall_mm",
    "wind_speed_ms",
    "wind_direction_degrees",
    "surface_pressure_hpa",
]

# Numerical variables for lag and rolling features
TIME_SERIES_COLUMNS = [
    "temperature_c",
    "humidity_percent",
    "rainfall_mm",
    "wind_speed_ms",
    "surface_pressure_hpa",
]


# ==================================================
# 2. LOAD AND CLEAN DATA
# ==================================================

def load_and_clean_data():

    print("\nLoading raw weather dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    # Parse timestamps
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    if df["timestamp"].isna().any():
        raise ValueError(
            "Invalid timestamps found in dataset."
        )

    # Convert numerical columns
    numerical_columns = (
        WEATHER_COLUMNS
        + ["latitude", "longitude", "elevation_m"]
    )

    for column in numerical_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    # Check missing weather values
    missing_values = (
        df[WEATHER_COLUMNS].isnull().sum()
    )

    if missing_values.any():
        raise ValueError(
            "Missing weather values detected:\n"
            f"{missing_values}"
        )

    # Check duplicate city timestamps
    duplicate_count = df.duplicated(
        subset=["city", "timestamp"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate records."
        )

    # Sort records
    df = df.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    print("Raw dataset loaded successfully.")
    print("Original records:", len(df))

    return df


# ==================================================
# 3. CALENDAR FEATURES
# ==================================================

def add_calendar_features(df):

    print("\nCreating calendar features...")

    df["hour"] = df["timestamp"].dt.hour

    df["day"] = df["timestamp"].dt.day

    df["month"] = df["timestamp"].dt.month

    df["day_of_week"] = (
        df["timestamp"].dt.dayofweek
    )

    df["day_of_year"] = (
        df["timestamp"].dt.dayofyear
    )

    df["year"] = df["timestamp"].dt.year

    # Hour cyclical encoding
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # Month cyclical encoding
    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    # Day of year cyclical encoding
    df["day_of_year_sin"] = np.sin(
        2 * np.pi * (df["day_of_year"] - 1) / 365.25
    )

    df["day_of_year_cos"] = np.cos(
        2 * np.pi * (df["day_of_year"] - 1) / 365.25
    )

    # Meteorological seasons in India
    season_mapping = {
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Summer",
        4: "Summer",
        5: "Summer",
        6: "Monsoon",
        7: "Monsoon",
        8: "Monsoon",
        9: "Monsoon",
        10: "Post_Monsoon",
        11: "Post_Monsoon",
    }

    df["season"] = df["month"].map(
        season_mapping
    )

    return df


# ==================================================
# 4. WIND DIRECTION FEATURES
# ==================================================

def add_wind_features(df):

    print("\nCreating wind direction features...")

    radians = np.deg2rad(
        df["wind_direction_degrees"]
    )

    df["wind_direction_sin"] = np.sin(
        radians
    )

    df["wind_direction_cos"] = np.cos(
        radians
    )

    return df


# ==================================================
# 5. LAG AND ROLLING FEATURES
# ==================================================

def add_time_series_features(df):

    print("\nCreating lag and rolling features...")

    city_groups = []

    for city, group in df.groupby(
        "city",
        sort=False,
    ):

        group = group.sort_values(
            "timestamp"
        ).copy()

        # Previous readings
        for column in TIME_SERIES_COLUMNS:

            group[f"{column}_lag_1"] = (
                group[column].shift(1)
            )

            group[f"{column}_lag_3"] = (
                group[column].shift(3)
            )

            group[f"{column}_lag_24"] = (
                group[column].shift(24)
            )

            # Previous 6 hours, excluding current reading
            previous_values = group[column].shift(1)

            group[f"{column}_rolling_mean_6h"] = (
                previous_values
                .rolling(
                    window=6,
                    min_periods=6,
                )
                .mean()
            )

            # Previous 24 hours
            group[f"{column}_rolling_mean_24h"] = (
                previous_values
                .rolling(
                    window=24,
                    min_periods=24,
                )
                .mean()
            )

            group[f"{column}_rolling_std_24h"] = (
                previous_values
                .rolling(
                    window=24,
                    min_periods=24,
                )
                .std()
            )

        city_groups.append(group)

    result = pd.concat(
        city_groups,
        ignore_index=True,
    )

    return result


# ==================================================
# 6. FEATURE QUALITY CHECK
# ==================================================

def feature_quality_check(df):

    print("\nRunning feature quality checks...")

    feature_columns = [
        column
        for column in df.columns
        if "_lag_" in column
        or "_rolling_" in column
    ]

    missing_features = (
        df[feature_columns].isnull().sum()
    )

    print("\nMissing values in engineered features:")

    print(
        missing_features[
            missing_features > 0
        ]
    )

    # Expected warm-up rows:
    # First 24 hours per city do not have
    # sufficient historical observations.

    expected_warmup = 24 * df["city"].nunique()

    print(
        "\nExpected initial warm-up records:",
        expected_warmup,
    )

    print(
        "Records retained:",
        len(df),
    )

    return df


# ==================================================
# 7. SAVE PROCESSED DATASET
# ==================================================

def save_processed_data(df):

    print("\nSaving processed dataset...")

    df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("Saved:", OUTPUT_FILE)

    print(
        "Processed records:",
        len(df),
    )

    print(
        "Total features:",
        len(df.columns),
    )


# ==================================================
# 8. MAIN EXECUTION
# ==================================================

def main():

    print("=" * 65)

    print(
        "INTELLIGENT WEATHER ANOMALY DETECTION SYSTEM"
    )

    print(
        "DATA CLEANING AND FEATURE ENGINEERING"
    )

    print("=" * 65)

    df = load_and_clean_data()

    df = add_calendar_features(df)

    df = add_wind_features(df)

    df = add_time_series_features(df)

    df = feature_quality_check(df)

    save_processed_data(df)

    print("\n" + "=" * 65)

    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")

    print("=" * 65)

    print("\nFinal dataset shape:", df.shape)

    print("\nAvailable cities:")

    print(
        df["city"].value_counts()
    )

    print("\nSample engineered features:")

    selected_columns = [
        "timestamp",
        "city",
        "temperature_c",
        "hour",
        "season",
        "temperature_c_lag_1",
        "temperature_c_lag_24",
        "temperature_c_rolling_mean_24h",
    ]

    print(
        df[selected_columns].head(30).tail(10)
        .to_string(index=False)
    )


if __name__ == "__main__":

    main()
