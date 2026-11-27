
"""
Historical Weather Data Downloader
Project: Intelligent Weather Anomaly Detection System

Source: Open-Meteo Historical Weather API
Model: ERA5 Reanalysis
Period: 2021-01-01 to 2025-12-31

Cities: Delhi, Bhopal, Mumbai
"""

from pathlib import Path
import json
import time

import pandas as pd
import requests

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

API_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2021-01-01"
END_DATE = "2025-12-31"

MODEL_NAME = "era5"

DATA_SOURCE = "Open-Meteo ERA5 Reanalysis"

CITIES = {
    "Delhi": {
        "latitude": 28.6139,
        "longitude": 77.2090,
    },
    "Bhopal": {
        "latitude": 23.2599,
        "longitude": 77.4126,
    },
    "Mumbai": {
        "latitude": 19.0760,
        "longitude": 72.8777,
    },
}

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
]

RENAME_COLUMNS = {
    "time": "timestamp",
    "temperature_2m": "temperature_c",
    "relative_humidity_2m": "humidity_percent",
    "precipitation": "rainfall_mm",
    "wind_speed_10m": "wind_speed_ms",
    "wind_direction_10m": "wind_direction_degrees",
    "surface_pressure": "surface_pressure_hpa",
}

EXPECTED_COLUMNS = list(RENAME_COLUMNS.keys())


# ==================================================
# 2. CREATE HTTP SESSION
# ==================================================

def create_session():

    session = requests.Session()

    retry_strategy = Retry(
        total=5,
        backoff_factor=1,
        status_forcelist=[
            429,
            500,
            502,
            503,
            504,
        ],
        allowed_methods=["GET"],
    )

    adapter = HTTPAdapter(
        max_retries=retry_strategy
    )

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


# ==================================================
# 3. DOWNLOAD WEATHER DATA
# ==================================================

def download_city_data(
    session,
    city_name,
    coordinates,
):

    print(f"\nDownloading data for {city_name}...")

    params = {
        "latitude": coordinates["latitude"],
        "longitude": coordinates["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "Asia/Kolkata",
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "models": MODEL_NAME,
    }

    response = session.get(
        API_URL,
        params=params,
        timeout=180,
    )

    response.raise_for_status()

    result = response.json()

    if result.get("error"):
        raise RuntimeError(
            result.get(
                "reason",
                "Unknown API error",
            )
        )

    hourly_data = result.get("hourly")

    if not hourly_data:
        raise ValueError(
            f"No hourly data received for {city_name}"
        )

    # Verify that all requested variables are returned
    missing_api_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in hourly_data
    ]

    if missing_api_columns:
        raise ValueError(
            f"API did not return these variables: "
            f"{missing_api_columns}"
        )

    dataframe = pd.DataFrame(hourly_data)

    # Rename weather columns
    dataframe = dataframe.rename(
        columns=RENAME_COLUMNS
    )

    # Convert timestamp
    dataframe["timestamp"] = pd.to_datetime(
        dataframe["timestamp"],
        errors="coerce",
    )

    # Add city and location information
    dataframe["city"] = city_name

    dataframe["latitude"] = result.get(
        "latitude"
    )

    dataframe["longitude"] = result.get(
        "longitude"
    )

    dataframe["elevation_m"] = result.get(
        "elevation"
    )

    dataframe["data_source"] = DATA_SOURCE

    dataframe["weather_model"] = MODEL_NAME

    # Convert weather measurements to numeric
    weather_columns = [
        "temperature_c",
        "humidity_percent",
        "rainfall_mm",
        "wind_speed_ms",
        "wind_direction_degrees",
        "surface_pressure_hpa",
    ]

    for column in weather_columns:

        dataframe[column] = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

        # Reject completely empty variables
        if dataframe[column].notna().sum() == 0:
            raise ValueError(
                f"{column} contains no valid values "
                f"for {city_name}"
            )

    # Check timestamp validity
    if dataframe["timestamp"].isna().any():
        raise ValueError(
            f"Invalid timestamps found for {city_name}"
        )

    # Arrange columns
    columns = [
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

    dataframe = dataframe[columns]

    # Save individual city file
    output_file = (
        RAW_DATA_DIR
        / f"{city_name.lower()}_weather_2021_2025.csv"
    )

    dataframe.to_csv(
        output_file,
        index=False,
    )

    print(f"Saved: {output_file}")

    print(
        f"Rows downloaded: {len(dataframe):,}"
    )

    print("\nMissing values by weather variable:")

    print(
        dataframe[weather_columns]
        .isnull()
        .sum()
    )

    return dataframe


# ==================================================
# 4. GENERATE DATA QUALITY REPORT
# ==================================================

def generate_quality_report(dataframe):

    weather_columns = [
        "temperature_c",
        "humidity_percent",
        "rainfall_mm",
        "wind_speed_ms",
        "wind_direction_degrees",
        "surface_pressure_hpa",
    ]

    missing_counts = (
        dataframe.isnull().sum()
    )

    missing_percentages = (
        dataframe.isnull().mean() * 100
    ).round(2)

    duplicate_count = int(
        dataframe.duplicated(
            subset=["city", "timestamp"]
        ).sum()
    )

    report = {

        "project": (
            "Intelligent Weather Anomaly Detection System"
        ),

        "data_source": DATA_SOURCE,

        "weather_model": MODEL_NAME,

        "period": {
            "start": START_DATE,
            "end": END_DATE,
        },

        "dataset_rows": int(
            len(dataframe)
        ),

        "dataset_columns": int(
            len(dataframe.columns)
        ),

        "date_start": str(
            dataframe["timestamp"].min()
        ),

        "date_end": str(
            dataframe["timestamp"].max()
        ),

        "cities": sorted(
            dataframe["city"].unique().tolist()
        ),

        "missing_values": {
            column: int(value)
            for column, value
            in missing_counts.items()
        },

        "missing_percentage": {
            column: float(value)
            for column, value
            in missing_percentages.items()
        },

        "duplicate_timestamps_per_city": (
            duplicate_count
        ),

        "weather_variables_completely_missing": [
            column
            for column in weather_columns
            if dataframe[column].isna().all()
        ],

        "note": (
            "ERA5 is reanalysis data and not direct "
            "observations from physical AWS sensors."
        ),
    }

    report_file = (
        RAW_DATA_DIR / "data_quality_report.json"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    print(
        f"\nQuality report saved: {report_file}"
    )

    return report


# ==================================================
# 5. MAIN EXECUTION
# ==================================================

def main():

    print("=" * 65)

    print(
        "INTELLIGENT WEATHER ANOMALY DETECTION SYSTEM"
    )

    print(
        "HISTORICAL WEATHER DATA DOWNLOADER"
    )

    print(
        f"Weather Model: {MODEL_NAME.upper()}"
    )

    print("=" * 65)

    session = create_session()

    city_dataframes = []

    try:

        # Download all cities
        for city_name, coordinates in CITIES.items():

            city_df = download_city_data(
                session,
                city_name,
                coordinates,
            )

            city_dataframes.append(city_df)

            time.sleep(1)

        # Combine all city datasets
        combined_df = pd.concat(
            city_dataframes,
            ignore_index=True,
        )

        combined_df = combined_df.sort_values(
            by=["city", "timestamp"]
        ).reset_index(drop=True)

        # Save combined dataset
        combined_file = (
            RAW_DATA_DIR
            / "all_cities_weather_2021_2025.csv"
        )

        combined_df.to_csv(
            combined_file,
            index=False,
        )

        # Generate quality report
        report = generate_quality_report(
            combined_df
        )

        # Final summary
        print("\n" + "=" * 65)

        print("DOWNLOAD SUMMARY")

        print("=" * 65)

        print(
            f"Total rows: {len(combined_df):,}"
        )

        print(
            f"Cities downloaded: "
            f"{len(city_dataframes)}"
        )

        print(
            f"Combined dataset: {combined_file}"
        )

        print(
            "Total missing values: "
            f"{sum(report['missing_values'].values())}"
        )

        print(
            "Duplicate timestamps: "
            f"{report['duplicate_timestamps_per_city']}"
        )

        print("\nMissing percentage by column:")

        for column, percentage in (
            report["missing_percentage"].items()
        ):

            print(
                f"{column}: {percentage}%"
            )

        print("\nDownload process completed successfully.")

    except Exception as error:

        print("\nDOWNLOAD FAILED")

        print(f"Reason: {error}")

        print(
            "\nPlease resolve the issue before "
            "using this dataset."
        )

        raise

    finally:

        session.close()


# ==================================================
# 6. RUN SCRIPT
# ==================================================

if __name__ == "__main__":

    main()
