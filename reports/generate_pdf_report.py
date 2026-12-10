import sqlite3
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "database" / "weather_anomaly.db"
OUTPUT_DIR = ROOT / "reports" / "generated"
PDF_PATH = OUTPUT_DIR / "weather_anomaly_report.pdf"

SHAP_FILE = ROOT / "reports" / "evaluation" / "global_shap_importance.csv"
SHAP_IMAGE = ROOT / "reports" / "evaluation" / "global_shap_feature_importance.png"


def _make_table(data, col_widths, padding=7):
    """Create a consistently styled ReportLab table."""
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("PADDING", (0, 0), (-1, -1), padding),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return table


def generate_report():
    """Generate the weather anomaly PDF report from the existing database."""
    if not DB_PATH.is_file():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}. "
            "Run the project database setup/import steps before generating the report."
        )

    # Read-only mode prevents SQLite from silently creating a new empty database.
    db_uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)

    try:
        styles = getSampleStyleSheet()
        story = []

        # Read the actual data period and city list from the database.
        period = conn.execute(
            """
            SELECT MIN(timestamp), MAX(timestamp)
            FROM weather_observations
            """
        ).fetchone()

        if not period or not period[0] or not period[1]:
            raise ValueError(
                "weather_observations contains no timestamps; "
                "the report cannot determine the dataset period."
            )

        start_date = pd.to_datetime(period[0]).strftime("%d %b %Y")
        end_date = pd.to_datetime(period[1]).strftime("%d %b %Y")
        data_period = (
            start_date if start_date == end_date else f"{start_date} - {end_date}"
        )

        cities = [
            row[0]
            for row in conn.execute(
                """
                SELECT DISTINCT city
                FROM weather_observations
                WHERE city IS NOT NULL
                ORDER BY city
                """
            ).fetchall()
        ]
        city_summary = ", ".join(cities) if cities else "Not available"

        weather_count = conn.execute(
            "SELECT COUNT(*) FROM weather_observations"
        ).fetchone()[0]

        prediction_count = conn.execute(
            "SELECT COUNT(*) FROM anomaly_predictions"
        ).fetchone()[0]

        alert_count = conn.execute(
            "SELECT COUNT(*) FROM alert_history"
        ).fetchone()[0]

        story.append(
            Paragraph(
                "AI/ML-Based Intelligent Weather Anomaly Detection System",
                styles["Title"],
            )
        )
        story.append(Spacer(1, 12))
        story.append(
            Paragraph("Weather Anomaly Analysis Report", styles["Heading2"])
        )
        story.append(Spacer(1, 20))

        story.append(Paragraph("1. Dataset Overview", styles["Heading1"]))
        summary_data = [
            ["Metric", "Value"],
            ["Weather Observations", f"{weather_count:,}"],
            ["ML Predictions", f"{prediction_count:,}"],
            ["Generated Alerts", f"{alert_count:,}"],
            ["Cities", city_summary],
            ["Data Period", data_period],
        ]
        story.append(_make_table(summary_data, [3 * inch, 3 * inch], padding=8))
        story.append(Spacer(1, 20))

        # Model-wise anomaly summary. Empty prediction tables are handled explicitly.
        story.append(
            Paragraph("2. Model-wise Anomaly Detection", styles["Heading1"])
        )
        model_df = pd.read_sql_query(
            """
            SELECT
                model_name,
                COUNT(*) AS total_records,
                SUM(is_anomaly) AS anomalies
            FROM anomaly_predictions
            GROUP BY model_name
            ORDER BY model_name
            """,
            conn,
        )

        model_data = [["Model", "Records", "Anomalies", "Rate (%)"]]
        if model_df.empty:
            model_data.append(["No prediction records available", "-", "-", "-"])
        else:
            for _, row in model_df.iterrows():
                total_records = int(row["total_records"])
                anomalies = int(row["anomalies"] or 0)
                rate = (anomalies / total_records * 100) if total_records else 0.0
                model_data.append(
                    [
                        str(row["model_name"]),
                        f"{total_records:,}",
                        f"{anomalies:,}",
                        f"{rate:.2f}%",
                    ]
                )

        story.append(
            _make_table(
                model_data,
                [2.4 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch],
            )
        )
        story.append(Spacer(1, 20))

        # City-wise anomaly summary.
        story.append(
            Paragraph("3. City-wise Anomaly Distribution", styles["Heading1"])
        )
        city_df = pd.read_sql_query(
            """
            SELECT
                w.city,
                p.model_name,
                SUM(p.is_anomaly) AS anomalies
            FROM anomaly_predictions p
            JOIN weather_observations w
                ON p.observation_id = w.id
            GROUP BY w.city, p.model_name
            ORDER BY w.city, p.model_name
            """,
            conn,
        )

        city_data = [["City", "Model", "Anomalies"]]
        if city_df.empty:
            city_data.append(["No city-wise prediction records available", "-", "-"])
        else:
            for _, row in city_df.iterrows():
                city_data.append(
                    [
                        str(row["city"]),
                        str(row["model_name"]),
                        f"{int(row['anomalies'] or 0):,}",
                    ]
                )

        story.append(
            _make_table(city_data, [1.5 * inch, 3 * inch, 1.5 * inch], padding=6)
        )
        story.append(Spacer(1, 20))

        # SHAP explainability section (Isolation Forest explanation in this project).
        story.append(PageBreak())
        story.append(
            Paragraph("4. Explainable AI - SHAP Analysis", styles["Heading1"])
        )

        if SHAP_FILE.is_file():
            shap_df = pd.read_csv(SHAP_FILE)
            required_columns = {"Feature", "Mean_Absolute_SHAP"}
            if required_columns.issubset(shap_df.columns) and not shap_df.empty:
                shap_df = shap_df.head(10)
                shap_data = [["Feature", "Mean Absolute SHAP"]]
                for _, row in shap_df.iterrows():
                    shap_data.append(
                        [
                            str(row["Feature"]),
                            f"{float(row['Mean_Absolute_SHAP']):.6f}",
                        ]
                    )
                story.append(
                    _make_table(shap_data, [4 * inch, 2 * inch], padding=6)
                )
            else:
                story.append(
                    Paragraph(
                        "SHAP importance data is empty or does not contain the "
                        "expected columns.",
                        styles["BodyText"],
                    )
                )
        else:
            story.append(
                Paragraph("SHAP importance CSV is not available.", styles["BodyText"])
            )

        if SHAP_IMAGE.is_file():
            story.append(Spacer(1, 15))
            story.append(
                Image(
                    str(SHAP_IMAGE),
                    width=6.5 * inch,
                    height=4.2 * inch,
                )
            )

        story.append(Spacer(1, 20))
        story.append(
            Paragraph("5. Methodology and Limitations", styles["Heading1"])
        )
        story.append(
            Paragraph(
                "The system uses Isolation Forest, Local Outlier Factor and an "
                "Autoencoder to identify unusual weather observations. SHAP is used "
                "to explain Isolation Forest anomaly scores. The historical dataset "
                "is Open-Meteo ERA5 reanalysis, not direct physical AWS sensor "
                "measurements. Model-generated anomalies are candidates for "
                "investigation and do not confirm sensor faults.",
                styles["BodyText"],
            )
        )

        # Create the output directory only when report generation is requested.
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(
            str(PDF_PATH),
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40,
        )
        doc.build(story)

        print("PDF report generated successfully!")
        print("Saved at:", PDF_PATH)

    finally:
        conn.close()


if __name__ == "__main__":
    generate_report()
