
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "splits" / "test.csv"
)
DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "model_outputs"
    / "dashboard_test_predictions.csv"
)

PREDICTION_SCORE_COLUMNS = [
    "if_score",
    "lof_score",
    "ae_score",
]

PREDICTION_FLAG_COLUMNS = [
    "if_anomaly",
    "lof_anomaly",
    "ae_anomaly",
]

PREDICTION_COLUMNS = [
    "if_score",
    "if_anomaly",
    "lof_score",
    "lof_anomaly",
    "ae_score",
    "ae_anomaly",
]

# Union of columns required by database/import_predictions.py and
# dashboard/pages/2_Anomaly_Detection.py.
REQUIRED_DASHBOARD_COLUMNS = [
    "timestamp",
    "city",
    "temperature_c",
    "humidity_percent",
    "rainfall_mm",
    "wind_speed_ms",
    "wind_direction_degrees",
    "surface_pressure_hpa",
    *PREDICTION_COLUMNS,
]


class WeatherAutoencoder(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 12),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(12, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def load_models():

    if_bundle = joblib.load(
        MODEL_DIR / "isolation_forest.joblib"
    )

    lof_bundle = joblib.load(
        MODEL_DIR / "lof_model.joblib"
    )

    ae_scaler = joblib.load(
        MODEL_DIR / "autoencoder_scaler.joblib"
    )

    ae_threshold = joblib.load(
        MODEL_DIR / "autoencoder_threshold.joblib"
    )

    checkpoint = torch.load(
        MODEL_DIR / "weather_autoencoder.pth",
        map_location="cpu",
        weights_only=False
    )

    ae_features = checkpoint["features"]

    autoencoder = WeatherAutoencoder(
        checkpoint["input_dim"]
    )

    autoencoder.load_state_dict(
        checkpoint["model_state_dict"]
    )

    autoencoder.eval()

    return (
        if_bundle,
        lof_bundle,
        ae_scaler,
        float(ae_threshold),
        autoencoder,
        ae_features
    )


def predict_anomalies(df):

    (
        if_bundle,
        lof_bundle,
        ae_scaler,
        ae_threshold,
        autoencoder,
        ae_features
    ) = load_models()

    result = df.copy()

    # Isolation Forest
    if_features = if_bundle["features"]
    X_if = result[if_features]

    if_scaled = if_bundle["scaler"].transform(X_if)

    result["if_score"] = (
        -if_bundle["model"].decision_function(if_scaled)
    )

    result["if_anomaly"] = (
        if_bundle["model"].predict(if_scaled) == -1
    ).astype(int)

    # Local Outlier Factor
    lof_features = lof_bundle["features"]
    X_lof = result[lof_features]

    lof_scaled = lof_bundle["scaler"].transform(X_lof)

    result["lof_score"] = (
        -lof_bundle["model"].decision_function(lof_scaled)
    )

    result["lof_anomaly"] = (
        lof_bundle["model"].predict(lof_scaled) == -1
    ).astype(int)

    # Autoencoder
    X_ae = result[ae_features]

    ae_scaled = ae_scaler.transform(X_ae)

    ae_tensor = torch.tensor(
        ae_scaled,
        dtype=torch.float32
    )

    with torch.no_grad():
        reconstructed = autoencoder(ae_tensor)

    errors = torch.mean(
        (ae_tensor - reconstructed) ** 2,
        dim=1
    ).numpy()

    result["ae_score"] = errors

    result["ae_anomaly"] = (
        errors > ae_threshold
    ).astype(int)

    return result


def validate_predictions(input_df, output_df):
    """Validate combined prediction schema, key alignment, scores, and flags."""
    if input_df.empty or output_df.empty:
        raise ValueError("Input and output prediction datasets must be non-empty.")

    if len(output_df) != len(input_df):
        raise ValueError(
            f"Row count mismatch: expected {len(input_df)}, got {len(output_df)}."
        )

    expected_columns = list(input_df.columns) + PREDICTION_COLUMNS
    if list(output_df.columns) != expected_columns:
        raise ValueError(
            "Output columns do not match input schema + prediction columns."
        )

    missing_required = [
        col for col in REQUIRED_DASHBOARD_COLUMNS
        if col not in output_df.columns
    ]
    if missing_required:
        raise ValueError(f"Missing required dashboard columns: {missing_required}")

    if output_df[["timestamp", "city"]].isna().any().any():
        raise ValueError("Key columns ('timestamp', 'city') contain missing values.")

    if not (
        output_df["timestamp"].astype(str).to_numpy()
        == input_df["timestamp"].astype(str).to_numpy()
    ).all():
        raise ValueError("Timestamp alignment mismatch between input and output.")

    if not (
        output_df["city"].astype(str).to_numpy()
        == input_df["city"].astype(str).to_numpy()
    ).all():
        raise ValueError("City alignment mismatch between input and output.")

    if output_df[PREDICTION_COLUMNS].isna().any().any():
        raise ValueError("Prediction columns contain missing values.")

    for score_col in PREDICTION_SCORE_COLUMNS:
        if not np.isfinite(output_df[score_col].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values detected in '{score_col}'.")

    for flag_col in PREDICTION_FLAG_COLUMNS:
        unique_flags = set(output_df[flag_col].unique())
        if not unique_flags.issubset({0, 1}):
            raise ValueError(
                f"Invalid flag values in '{flag_col}': {sorted(unique_flags)}"
            )


def generate_dashboard_predictions(
    input_path=DEFAULT_INPUT_PATH,
    output_path=DEFAULT_OUTPUT_PATH,
    overwrite=False,
):
    """Run all three trained models on input CSV and export validated predictions."""
    input_path = Path(input_path)
    output_path = Path(output_path)

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output file already exists: {output_path}. "
            "Pass --overwrite to replace it."
        )

    if not input_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    df = pd.read_csv(input_path)
    missing_keys = [col for col in ("timestamp", "city") if col not in df.columns]
    if missing_keys:
        raise ValueError(f"Input dataset missing key columns: {missing_keys}")

    result = predict_anomalies(df)
    validate_predictions(df, result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    total_records = len(result)
    print(f"Combined predictions saved to: {output_path}")
    print(f"Total records: {total_records:,}")
    print(f"Total columns: {len(result.columns)}")
    for model_label, flag_col in [
        ("Isolation Forest", "if_anomaly"),
        ("Local Outlier Factor", "lof_anomaly"),
        ("Autoencoder", "ae_anomaly"),
    ]:
        flagged = int(result[flag_col].sum())
        rate = (flagged / total_records) * 100 if total_records else 0.0
        print(f"{model_label}: {flagged:,} anomalies ({rate:.2f}%)")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Generate combined dashboard predictions using all three trained models."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Path to processed split CSV (default: data/processed/splits/test.csv).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to output CSV (default: reports/model_outputs/dashboard_test_predictions.csv).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing output CSV file.",
    )
    args = parser.parse_args()
    generate_dashboard_predictions(
        input_path=args.input,
        output_path=args.output,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
