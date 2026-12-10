import sqlite3

import pandas as pd
import pytest

import alerts.generate_alerts as generate_alerts_module
import database.db_manager as db_manager
import database.import_predictions as import_predictions_module


SAMPLE_PREDICTIONS = [
    {
        "timestamp": "2025-01-01 00:00:00",
        "city": "Delhi",
        "temperature_c": 12.4,
        "humidity_percent": 85.0,
        "rainfall_mm": 0.0,
        "wind_speed_ms": 2.1,
        "wind_direction_degrees": 270.0,
        "surface_pressure_hpa": 992.5,
        "if_score": 0.0421,
        "if_anomaly": 1,
        "lof_score": -0.1120,
        "lof_anomaly": 0,
        "ae_score": 0.0150,
        "ae_anomaly": 0,
    },
    {
        "timestamp": "2025-01-01 00:00:00",
        "city": "Bhopal",
        "temperature_c": 13.2,
        "humidity_percent": 93.0,
        "rainfall_mm": 0.0,
        "wind_speed_ms": 1.57,
        "wind_direction_degrees": 53.0,
        "surface_pressure_hpa": 960.6,
        "if_score": -0.0721,
        "if_anomaly": 0,
        "lof_score": 0.1450,
        "lof_anomaly": 1,
        "ae_score": 0.0812,
        "ae_anomaly": 1,
    },
    {
        "timestamp": "2025-01-01 00:00:00",
        "city": "Mumbai",
        "temperature_c": 27.3,
        "humidity_percent": 89.0,
        "rainfall_mm": 14.5,
        "wind_speed_ms": 6.96,
        "wind_direction_degrees": 253.0,
        "surface_pressure_hpa": 1000.1,
        "if_score": 0.0915,
        "if_anomaly": 1,
        "lof_score": 0.2310,
        "lof_anomaly": 1,
        "ae_score": 0.1204,
        "ae_anomaly": 1,
    },
    {
        "timestamp": "2025-01-01 01:00:00",
        "city": "Delhi",
        "temperature_c": 11.8,
        "humidity_percent": 88.0,
        "rainfall_mm": 0.0,
        "wind_speed_ms": 1.9,
        "wind_direction_degrees": 265.0,
        "surface_pressure_hpa": 992.8,
        "if_score": -0.0810,
        "if_anomaly": 0,
        "lof_score": -0.1950,
        "lof_anomaly": 0,
        "ae_score": 0.0042,
        "ae_anomaly": 0,
    },
]


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    """Create a temporary SQLite database populated via the real import/alert pipeline."""
    db_path = tmp_path / "test_weather_anomaly.db"
    csv_path = tmp_path / "sample_predictions.csv"

    sample_df = pd.DataFrame(SAMPLE_PREDICTIONS)
    sample_df.to_csv(csv_path, index=False)

    monkeypatch.setattr(db_manager, "DB_PATH", db_path)
    monkeypatch.setattr(generate_alerts_module, "DB_PATH", db_path)
    monkeypatch.setattr(import_predictions_module, "INPUT_FILE", csv_path)

    import_predictions_module.import_predictions()
    generate_alerts_module.generate_alerts()

    expected_observations = len(sample_df.drop_duplicates(subset=["city", "timestamp"]))
    expected_alerts = int(
        sample_df[["if_anomaly", "lof_anomaly", "ae_anomaly"]].to_numpy().sum()
    )

    return {
        "db_path": db_path,
        "expected_observations": expected_observations,
        "expected_alerts": expected_alerts,
    }


def get_connection(db_path):
    return sqlite3.connect(db_path)


def test_database_exists(isolated_db):
    assert isolated_db["db_path"].exists()


def test_required_tables_exist(isolated_db):
    with get_connection(isolated_db["db_path"]) as conn:
        cursor = conn.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
        """)
        tables = {row[0] for row in cursor.fetchall()}

    assert {
        "weather_observations",
        "anomaly_predictions",
        "alert_history",
    }.issubset(tables)


def test_weather_observation_count(isolated_db):
    with get_connection(isolated_db["db_path"]) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM weather_observations"
        ).fetchone()[0]

    assert count == isolated_db["expected_observations"]


def test_prediction_count(isolated_db):
    with get_connection(isolated_db["db_path"]) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM anomaly_predictions"
        ).fetchone()[0]

    assert count == 3 * isolated_db["expected_observations"]


def test_model_prediction_counts(isolated_db):
    with get_connection(isolated_db["db_path"]) as conn:
        rows = conn.execute("""
            SELECT model_name, COUNT(*)
            FROM anomaly_predictions
            GROUP BY model_name
        """).fetchall()

    counts = dict(rows)
    expected = isolated_db["expected_observations"]

    assert counts == {
        "Isolation Forest": expected,
        "Local Outlier Factor": expected,
        "Autoencoder": expected,
    }


def test_alert_count(isolated_db):
    with get_connection(isolated_db["db_path"]) as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM alert_history"
        ).fetchone()[0]

    assert count == isolated_db["expected_alerts"]


def test_no_duplicate_weather_records(isolated_db):
    with get_connection(isolated_db["db_path"]) as conn:
        count = conn.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT city, timestamp
                FROM weather_observations
                GROUP BY city, timestamp
                HAVING COUNT(*) > 1
            )
        """).fetchone()[0]

    assert count == 0


def test_no_orphan_predictions(isolated_db):
    with get_connection(isolated_db["db_path"]) as conn:
        count = conn.execute("""
            SELECT COUNT(*)
            FROM anomaly_predictions p
            LEFT JOIN weather_observations w
            ON p.observation_id = w.id
            WHERE w.id IS NULL
        """).fetchone()[0]

    assert count == 0


def test_idempotent_import_and_alert_generation(isolated_db):
    import_predictions_module.import_predictions()
    generate_alerts_module.generate_alerts()

    with get_connection(isolated_db["db_path"]) as conn:
        obs_count = conn.execute(
            "SELECT COUNT(*) FROM weather_observations"
        ).fetchone()[0]
        pred_count = conn.execute(
            "SELECT COUNT(*) FROM anomaly_predictions"
        ).fetchone()[0]
        alert_count = conn.execute(
            "SELECT COUNT(*) FROM alert_history"
        ).fetchone()[0]

    assert obs_count == isolated_db["expected_observations"]
    assert pred_count == 3 * isolated_db["expected_observations"]
    assert alert_count == isolated_db["expected_alerts"]
