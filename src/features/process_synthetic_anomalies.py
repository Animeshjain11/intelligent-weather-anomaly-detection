
from pathlib import Path
import sys
import pandas as pd

# Project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_engineering import (
    add_calendar_features,
    add_wind_features,
    add_time_series_features,
)

# Input files
VALIDATION_PATH = (
    PROJECT_ROOT / "data/processed/splits/validation.csv"
)
SYNTHETIC_PATH = (
    PROJECT_ROOT / "data/synthetic/synthetic_anomaly_test.csv"
)

# Output file
OUTPUT_PATH = (
    PROJECT_ROOT / "data/synthetic/synthetic_anomaly_test_processed.csv"
)

RAW_COLUMNS = [
    "timestamp",
    "city",
    "latitude",
    "longitude",
    "elevation_m",
    "temperature_c",
    "humidity_percent",
    "rainfall_mm",
    "wind_speed_ms",
    "wind_direction_degrees",
    "surface_pressure_hpa",
    "data_source",
    "weather_model",
]

def main():
    print("Loading validation and synthetic test data...")

    validation = pd.read_csv(VALIDATION_PATH)
    synthetic = pd.read_csv(SYNTHETIC_PATH)

    # Preserve synthetic ground-truth labels
    labels = synthetic[
        ["timestamp", "city", "synthetic_anomaly", "anomaly_type"]
    ].copy()

    # Keep only original weather columns
    validation_raw = validation[RAW_COLUMNS].copy()
    synthetic_raw = synthetic[RAW_COLUMNS].copy()

    validation_raw["timestamp"] = pd.to_datetime(
        validation_raw["timestamp"]
    )
    synthetic_raw["timestamp"] = pd.to_datetime(
        synthetic_raw["timestamp"]
    )
    labels["timestamp"] = pd.to_datetime(labels["timestamp"])

    # Include 2024 validation data to provide historical context
    combined = pd.concat(
        [validation_raw, synthetic_raw],
        ignore_index=True
    )

    combined = combined.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    print("Recalculating calendar features...")
    combined = add_calendar_features(combined)

    print("Recalculating wind features...")
    combined = add_wind_features(combined)

    print("Recalculating time-series features...")
    combined = add_time_series_features(combined)

    # Keep only the 2025 synthetic test observations
    processed_test = combined[
        combined["timestamp"].isin(synthetic_raw["timestamp"])
    ].copy()

    # Restore synthetic labels using city + timestamp
    processed_test = processed_test.merge(
        labels,
        on=["timestamp", "city"],
        how="left",
        validate="one_to_one"
    )

    processed_test = processed_test.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    # Verify results
    print("\n========== PROCESSING SUMMARY ==========")
    print("Output shape:", processed_test.shape)
    print(
        "Synthetic anomalies:",
        int(processed_test["synthetic_anomaly"].sum())
    )
    print(
        "Normal observations:",
        int((processed_test["synthetic_anomaly"] == 0).sum())
    )
    print(
        "Missing values in labels:",
        processed_test["synthetic_anomaly"].isna().sum()
    )

    print("\nAnomaly types:")
    print(processed_test["anomaly_type"].value_counts())

    # Save processed dataset
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    processed_test.to_csv(OUTPUT_PATH, index=False)

    print("\nProcessed dataset saved:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
