
import sqlite3
import pandas as pd

from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak
)

ROOT = Path(__file__).resolve().parents[1]

DB_PATH = ROOT / "database" / "weather_anomaly.db"
OUTPUT_DIR = ROOT / "reports" / "generated"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PDF_PATH = OUTPUT_DIR / "weather_anomaly_report.pdf"

SHAP_FILE = (
    ROOT / "reports" / "evaluation"
    / "global_shap_importance.csv"
)

SHAP_IMAGE = (
    ROOT / "reports" / "evaluation"
    / "global_shap_feature_importance.png"
)


def generate_report():

    conn = sqlite3.connect(DB_PATH)

    styles = getSampleStyleSheet()

    story = []

    title = Paragraph(
        "AI/ML-Based Intelligent Weather "
        "Anomaly Detection System",
        styles["Title"]
    )

    story.append(title)
    story.append(Spacer(1, 12))

    story.append(Paragraph(
        "Weather Anomaly Analysis Report | 2025",
        styles["Heading2"]
    ))

    story.append(Spacer(1, 20))

    # Dataset summary
    weather_count = pd.read_sql_query(
        "SELECT COUNT(*) AS total FROM weather_observations",
        conn
    ).iloc[0]["total"]

    prediction_count = pd.read_sql_query(
        "SELECT COUNT(*) AS total FROM anomaly_predictions",
        conn
    ).iloc[0]["total"]

    alert_count = pd.read_sql_query(
        "SELECT COUNT(*) AS total FROM alert_history",
        conn
    ).iloc[0]["total"]

    story.append(Paragraph(
        "1. Dataset Overview",
        styles["Heading1"]
    ))

    summary_data = [
        ["Metric", "Value"],
        ["Weather Observations", f"{weather_count:,}"],
        ["ML Predictions", f"{prediction_count:,}"],
        ["Generated Alerts", f"{alert_count:,}"],
        ["Cities", "Delhi, Bhopal, Mumbai"],
        ["Data Period", "January 2025 - December 2025"]
    ]

    table = Table(summary_data, colWidths=[3 * inch, 3 * inch])

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    # Model comparison
    story.append(Paragraph(
        "2. Model-wise Anomaly Detection",
        styles["Heading1"]
    ))

    model_df = pd.read_sql_query("""
        SELECT
            model_name,
            COUNT(*) AS total_records,
            SUM(is_anomaly) AS anomalies
        FROM anomaly_predictions
        GROUP BY model_name
    """, conn)

    model_data = [
        ["Model", "Records", "Anomalies", "Rate (%)"]
    ]

    for _, row in model_df.iterrows():

        rate = row["anomalies"] / row["total_records"] * 100

        model_data.append([
            row["model_name"],
            f"{row['total_records']:,}",
            f"{row['anomalies']:,}",
            f"{rate:.2f}%"
        ])

    model_table = Table(model_data, colWidths=[
        2.4 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch
    ])

    model_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))

    story.append(model_table)
    story.append(Spacer(1, 20))

    # City-wise summary
    story.append(Paragraph(
        "3. City-wise Anomaly Distribution",
        styles["Heading1"]
    ))

    city_df = pd.read_sql_query("""
        SELECT
            w.city,
            p.model_name,
            SUM(p.is_anomaly) AS anomalies
        FROM anomaly_predictions p
        JOIN weather_observations w
        ON p.observation_id = w.id
        GROUP BY w.city, p.model_name
        ORDER BY w.city, p.model_name
    """, conn)

    city_data = [
        ["City", "Model", "Anomalies"]
    ]

    for _, row in city_df.iterrows():

        city_data.append([
            row["city"],
            row["model_name"],
            str(row["anomalies"])
        ])

    city_table = Table(
        city_data,
        colWidths=[1.5 * inch, 3 * inch, 1.5 * inch]
    )

    city_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))

    story.append(city_table)
    story.append(Spacer(1, 20))

    # SHAP
    story.append(PageBreak())

    story.append(Paragraph(
        "4. Explainable AI - SHAP Analysis",
        styles["Heading1"]
    ))

    if SHAP_FILE.exists():

        shap_df = pd.read_csv(SHAP_FILE).head(10)

        shap_data = [
            ["Feature", "Mean Absolute SHAP"]
        ]

        for _, row in shap_df.iterrows():

            shap_data.append([
                row["Feature"],
                f"{row['Mean_Absolute_SHAP']:.6f}"
            ])

        shap_table = Table(
            shap_data,
            colWidths=[4 * inch, 2 * inch]
        )

        shap_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243B53")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 6),
        ]))

        story.append(shap_table)

    if SHAP_IMAGE.exists():

        story.append(Spacer(1, 15))

        story.append(Image(
            str(SHAP_IMAGE),
            width=6.5 * inch,
            height=4.2 * inch
        ))

    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "5. Methodology and Limitations",
        styles["Heading1"]
    ))

    story.append(Paragraph(
        "The system uses Isolation Forest, Local Outlier Factor "
        "and an Autoencoder to identify unusual weather observations. "
        "SHAP is used to explain Isolation Forest anomaly scores. "
        "The historical dataset is Open-Meteo ERA5 reanalysis, "
        "not direct physical AWS sensor measurements. "
        "Model-generated anomalies are candidates for investigation "
        "and do not confirm sensor faults.",
        styles["BodyText"]
    ))

    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    doc.build(story)

    conn.close()

    print("PDF report generated successfully!")
    print("Saved at:", PDF_PATH)


if __name__ == "__main__":
    generate_report()
