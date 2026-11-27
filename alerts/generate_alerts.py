
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "database" / "weather_anomaly.db"


def generate_alerts():

    conn = sqlite3.connect(DB_PATH)

    query = """
        SELECT
            w.id,
            w.city,
            w.timestamp,
            p.model_name,
            p.anomaly_score
        FROM anomaly_predictions p
        JOIN weather_observations w
        ON p.observation_id = w.id
        WHERE p.is_anomaly = 1
    """

    rows = conn.execute(query).fetchall()

    alerts = []

    for row in rows:

        observation_id, city, timestamp, model, score = row

        message = (
            f"Unusual weather observation detected "
            f"in {city} at {timestamp}. "
            f"Model: {model}. Score: {score:.4f}"
        )

        alerts.append((
            observation_id,
            model,
            message,
            "Medium"
        ))

    conn.executemany(
        """
        INSERT INTO alert_history
        (observation_id, model_name, alert_message, severity)
        SELECT ?, ?, ?, ?
        WHERE NOT EXISTS (
            SELECT 1 FROM alert_history
            WHERE observation_id = ?
            AND model_name = ?
        )
        """,
        [
            (a[0], a[1], a[2], a[3], a[0], a[1])
            for a in alerts
        ]
    )

    conn.commit()

    count = conn.execute(
        "SELECT COUNT(*) FROM alert_history"
    ).fetchone()[0]

    print("Alert generation completed!")
    print("Total alerts stored:", count)

    conn.close()


if __name__ == "__main__":
    generate_alerts()
