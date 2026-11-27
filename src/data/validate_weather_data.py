
"""
Weather Dataset Validation
Project: Intelligent Weather Anomaly Detection System

Validates:
1. Missing values
2. Duplicate records
3. Timestamp continuity
4. Weather parameter ranges
5. City-wise data completeness

Original raw data is never modified.
"""

from pathlib import Path
import json

import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "all_cities_weather_2021_2025.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_REPORT = (
    REPORT_DIR / "initial_validation_report.json"
)

EXPECTED_CITIES = [
    "Delhi",
    "Bhopal",
    "Mumbai",
]

WEATHER_COLUMNS = [
    "temperature_c",
    "humidity_percent",
    "rainfall_mm",
    "wind_speed_ms",
    "wind_direction_degrees",
    "surface_pressure_hpa",
]


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
    )

    for column in WEATHER_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    print("\nDataset loaded successfully.")
    print("Dataset shape:", df.shape)

    return df


# ==========================================
# 3. MISSING VALUE CHECK
# ==========================================

def check_missing_values(df):

    missing = df.isnull().sum()

    percentages = (
        df.isnull().mean() * 100
    ).round(2)

    result = {}

    for column in df.columns:

        result[column] = {
            "missing_count": int(missing[column]),
            "missing_percentage": float(
                percentages[column]
            ),
        }

    return result


# ==========================================
# 4. DUPLICATE CHECK
# ==========================================

def check_duplicates(df):

    duplicate_rows = int(
        df.duplicated().sum()
    )

    duplicate_city_timestamps = int(
        df.duplicated(
            subset=["city", "timestamp"]
        ).sum()
    )

    return {
        "duplicate_rows": duplicate_rows,
        "duplicate_city_timestamps": (
            duplicate_city_timestamps
        ),
    }


# ==========================================
# 5. WEATHER RANGE CHECK
# ==========================================

def check_weather_ranges(df):

    ranges = {

        "temperature_c": (-90, 65),

        "humidity_percent": (0, 100),

        "rainfall_mm": (0, None),

        "wind_speed_ms": (0, None),

        "wind_direction_degrees": (0, 360),

        "surface_pressure_hpa": (0, None),
    }

    results = {}

    for column, limits in ranges.items():

        lower, upper = limits

        invalid = pd.Series(
            False,
            index=df.index,
        )

        if lower is not None:
            invalid |= df[column] < lower

        if upper is not None:
            invalid |= df[column] > upper

        results[column] = {
            "minimum": (
                float(df[column].min())
                if df[column].notna().any()
                else None
            ),
            "maximum": (
                float(df[column].max())
                if df[column].notna().any()
                else None
            ),
            "invalid_count": int(invalid.sum()),
        }

    return results


# ==========================================
# 6. CITY-WISE DATA CHECK
# ==========================================

def check_cities(df):

    results = {}

    for city in EXPECTED_CITIES:

        city_df = df[df["city"] == city]

        results[city] = {
            "total_records": int(len(city_df)),
            "start_timestamp": (
                str(city_df["timestamp"].min())
                if not city_df.empty
                else None
            ),
            "end_timestamp": (
                str(city_df["timestamp"].max())
                if not city_df.empty
                else None
            ),
            "missing_weather_values": {
                column: int(
                    city_df[column].isnull().sum()
                )
                for column in WEATHER_COLUMNS
            },
        }

    unexpected_cities = sorted(
        set(df["city"].dropna().unique())
        - set(EXPECTED_CITIES)
    )

    missing_cities = [
        city
        for city in EXPECTED_CITIES
        if city not in df["city"].unique()
    ]

    return {
        "city_details": results,
        "missing_expected_cities": missing_cities,
        "unexpected_cities": unexpected_cities,
    }


# ==========================================
# 7. TIMESTAMP CONTINUITY
# ==========================================

def check_timestamp_gaps(df):

    results = {}

    for city, city_df in df.groupby("city"):

        timestamps = (
            city_df["timestamp"]
            .dropna()
            .sort_values()
        )

        differences = timestamps.diff()

        gaps = differences[
            differences > pd.Timedelta(hours=1)
        ]

        results[city] = {
            "timestamp_count": int(
                len(timestamps)
            ),
            "hourly_gaps_count": int(
                len(gaps)
            ),
            "largest_gap_hours": (
                float(
                    gaps.max().total_seconds() / 3600
                )
                if not gaps.empty
                else 0
            ),
        }

    return results


# ==========================================
# 8. GENERATE FINAL REPORT
# ==========================================

def main():

    print("=" * 60)
    print("WEATHER DATA VALIDATION")
    print("=" * 60)

    df = load_data()

    report = {

        "dataset": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "file": str(INPUT_FILE),
        },

        "missing_values": check_missing_values(df),

        "duplicates": check_duplicates(df),

        "weather_ranges": check_weather_ranges(df),

        "city_checks": check_cities(df),

        "timestamp_continuity": check_timestamp_gaps(df),
    }

    with open(
        OUTPUT_REPORT,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    # ======================================
    # PRINT SUMMARY
    # ======================================

    print("\n--- DATASET SUMMARY ---")

    print("Total records:", len(df))

    print("\n--- MISSING VALUES ---")

    for column, details in (
        report["missing_values"].items()
    ):

        print(
            f"{column}: "
            f"{details['missing_count']} "
            f"({details['missing_percentage']}%)"
        )

    print("\n--- DUPLICATE CHECK ---")

    print(report["duplicates"])

    print("\n--- WEATHER RANGE CHECK ---")

    for column, details in (
        report["weather_ranges"].items()
    ):

        print(
            f"{column}: "
            f"Min={details['minimum']}, "
            f"Max={details['maximum']}, "
            f"Invalid={details['invalid_count']}"
        )

    print("\n--- CITY-WISE RECORDS ---")

    for city, details in (
        report["city_checks"]["city_details"].items()
    ):

        print(
            f"{city}: {details['total_records']}"
        )

    print("\n--- TIMESTAMP GAPS ---")

    for city, details in (
        report["timestamp_continuity"].items()
    ):

        print(
            f"{city}: "
            f"{details['hourly_gaps_count']} gaps"
        )

    print("\nReport saved at:")
    print(OUTPUT_REPORT)

    print("\nVALIDATION COMPLETED.")


if __name__ == "__main__":
    main()
