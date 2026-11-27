
import pandas as pd
from pathlib import Path

try:
    from .db_manager import initialize_database, get_connection
except ImportError:
    from db_manager import initialize_database, get_connection


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "model_outputs"
    / "dashboard_test_predictions.csv"
)


def import_predictions():

    print("Loading prediction dataset...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Prediction dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "timestamp",
        "city",
        "temperature_c",
        "humidity_percent",
        "rainfall_mm",
        "wind_speed_ms",
        "wind_direction_degrees",
        "surface_pressure_hpa",
        "if_score",
        "if_anomaly",
        "lof_score",
        "lof_anomaly",
        "ae_score",
        "ae_anomaly"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise"
    )

    if df[["timestamp", "city"]].isnull().any().any():
        raise ValueError("Timestamp or city contains missing values.")

    df["timestamp"] = df["timestamp"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    print("Initializing database...")

    initialize_database()

    weather_columns = [
        "timestamp",
        "city",
        "temperature_c",
        "humidity_percent",
        "rainfall_mm",
        "wind_speed_ms",
        "wind_direction_degrees",
        "surface_pressure_hpa"
    ]

    weather_df = df[weather_columns].drop_duplicates(
        subset=["city", "timestamp"]
    )

    model_columns = [
        ("Isolation Forest", "if_score", "if_anomaly"),
        ("Local Outlier Factor", "lof_score", "lof_anomaly"),
        ("Autoencoder", "ae_score", "ae_anomaly")
    ]

    with get_connection() as conn:

        cursor = conn.cursor()

        before_weather = cursor.execute(
            "SELECT COUNT(*) FROM weather_observations"
        ).fetchone()[0]

        before_predictions = cursor.execute(
            "SELECT COUNT(*) FROM anomaly_predictions"
        ).fetchone()[0]

        print("Importing weather observations...")

        weather_records = list(
            weather_df.itertuples(index=False, name=None)
        )

        cursor.executemany(
            """
            INSERT OR IGNORE INTO weather_observations (
                timestamp,
                city,
                temperature_c,
                humidity_percent,
                rainfall_mm,
                wind_speed_ms,
                wind_direction_degrees,
                surface_pressure_hpa
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            weather_records
        )

        print("Importing model predictions...")

        observation_ids = pd.read_sql_query(
            """
            SELECT id, city, timestamp
            FROM weather_observations
            """,
            conn
        )

        merged = df.merge(
            observation_ids,
            on=["city", "timestamp"],
            how="left",
            validate="many_to_one"
        )

        if merged["id"].isnull().any():
            raise ValueError(
                "Some weather observations have no database ID."
            )

        prediction_records = []

        for model_name, score_col, flag_col in model_columns:

            records = zip(
                merged["id"].astype(int),
                [model_name] * len(merged),
                merged[score_col].astype(float),
                merged[flag_col].astype(int)
            )

            prediction_records.extend(records)

        cursor.executemany(
            """
            INSERT OR IGNORE INTO anomaly_predictions (
                observation_id,
                model_name,
                anomaly_score,
                is_anomaly
            )
            VALUES (?, ?, ?, ?)
            """,
            prediction_records
        )

        conn.commit()

        after_weather = cursor.execute(
            "SELECT COUNT(*) FROM weather_observations"
        ).fetchone()[0]

        after_predictions = cursor.execute(
            "SELECT COUNT(*) FROM anomaly_predictions"
        ).fetchone()[0]

    print("\nDATABASE IMPORT COMPLETED")

    print("Weather observations added:", after_weather - before_weather)
    print("Predictions added:", after_predictions - before_predictions)

    print("Total weather observations:", after_weather)
    print("Total predictions:", after_predictions)


if __name__ == "__main__":
    import_predictions()
