
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "database" / "weather_anomaly.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def test_database_exists():
    assert DB_PATH.exists()


def test_required_tables_exist():

    with get_connection() as conn:

        cursor = conn.execute("""
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
        """)

        tables = {row[0] for row in cursor.fetchall()}

    assert {
        "weather_observations",
        "anomaly_predictions",
        "alert_history"
    }.issubset(tables)


def test_weather_observation_count():

    with get_connection() as conn:

        count = conn.execute(
            "SELECT COUNT(*) FROM weather_observations"
        ).fetchone()[0]

    assert count == 26280


def test_prediction_count():

    with get_connection() as conn:

        count = conn.execute(
            "SELECT COUNT(*) FROM anomaly_predictions"
        ).fetchone()[0]

    assert count == 78840


def test_model_prediction_counts():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT model_name, COUNT(*)
            FROM anomaly_predictions
            GROUP BY model_name
        """).fetchall()

    counts = dict(rows)

    assert counts == {
        "Isolation Forest": 26280,
        "Local Outlier Factor": 26280,
        "Autoencoder": 26280
    }


def test_alert_count():

    with get_connection() as conn:

        count = conn.execute(
            "SELECT COUNT(*) FROM alert_history"
        ).fetchone()[0]

    assert count == 1315


def test_no_duplicate_weather_records():

    with get_connection() as conn:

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


def test_no_orphan_predictions():

    with get_connection() as conn:

        count = conn.execute("""
            SELECT COUNT(*)
            FROM anomaly_predictions p
            LEFT JOIN weather_observations w
            ON p.observation_id = w.id
            WHERE w.id IS NULL
        """).fetchone()[0]

    assert count == 0
