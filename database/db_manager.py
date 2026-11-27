
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DB_PATH = PROJECT_ROOT / "database" / "weather_anomaly.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database():

    with get_connection() as conn:

        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS weather_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                city TEXT NOT NULL,
                temperature_c REAL,
                humidity_percent REAL,
                rainfall_mm REAL,
                wind_speed_ms REAL,
                wind_direction_degrees REAL,
                surface_pressure_hpa REAL,
                UNIQUE(city, timestamp)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS anomaly_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observation_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                anomaly_score REAL,
                is_anomaly INTEGER NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (observation_id)
                    REFERENCES weather_observations(id),
                UNIQUE(observation_id, model_name)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alert_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observation_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                alert_message TEXT NOT NULL,
                severity TEXT DEFAULT 'Medium',
                status TEXT DEFAULT 'New',
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (observation_id)
                    REFERENCES weather_observations(id)
            )
        """)

        conn.commit()

    print("Database initialized successfully!")
    print("Database location:", DB_PATH)


def get_table_counts():

    with get_connection() as conn:

        cursor = conn.cursor()

        tables = [
            "weather_observations",
            "anomaly_predictions",
            "alert_history"
        ]

        for table in tables:

            cursor.execute(
                f"SELECT COUNT(*) FROM {table}"
            )

            print(f"{table}: {cursor.fetchone()[0]} records")


if __name__ == "__main__":

    initialize_database()

    print("\nDatabase table counts:")
    get_table_counts()
