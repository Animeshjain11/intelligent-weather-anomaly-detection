
"""
Isolation Forest baseline for weather anomaly detection.

Training: 2021-2023
Validation: 2024
Testing: 2025

No labeled anomaly metrics are claimed here.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "reports" / "model_outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "temperature_c",
    "humidity_percent",
    "rainfall_mm",
    "wind_speed_ms",
    "surface_pressure_hpa",
    "wind_direction_sin",
    "wind_direction_cos",
    "hour_sin",
    "hour_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "temperature_c_lag_1",
    "temperature_c_rolling_mean_24h",
    "temperature_c_rolling_std_24h",
    "humidity_percent_rolling_mean_24h",
    "rainfall_mm_rolling_mean_24h",
    "wind_speed_ms_rolling_mean_24h",
    "surface_pressure_hpa_rolling_mean_24h",
]

# Provisional anomaly rate, not a measured true rate
CONTAMINATION = 0.01


def load_split(name):
    path = SPLIT_DIR / f"{name}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    missing = set(FEATURES) - set(df.columns)

    if missing:
        raise ValueError(f"Missing features: {missing}")

    if not np.isfinite(
        df[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Non-finite feature values in {name}"
        )

    return df


def main():
    print("=" * 60)
    print("ISOLATION FOREST MODEL TRAINING")
    print("=" * 60)

    train = load_split("train")
    validation = load_split("validation")
    test = load_split("test")

    print(f"\nTraining records: {len(train):,}")
    print(f"Validation records: {len(validation):,}")
    print(f"Testing records: {len(test):,}")
    print(f"Features selected: {len(FEATURES)}")

    # Fit preprocessing ONLY on training data
    scaler = StandardScaler()

    X_train = scaler.fit_transform(train[FEATURES])

    model = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination=CONTAMINATION,
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining Isolation Forest...")
    model.fit(X_train)

    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": FEATURES,
            "contamination": CONTAMINATION,
        },
        MODEL_DIR / "isolation_forest.joblib",
    )

    print("\nModel saved successfully.")

    # Use the same fitted scaler for all splits
    for name, df in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        X = scaler.transform(df[FEATURES])

        predictions = model.predict(X)

        # Larger anomaly_score = more anomalous
        anomaly_scores = -model.decision_function(X)

        output = df[
            ["timestamp", "city"]
        ].copy()

        output["anomaly_score"] = anomaly_scores

        output["is_anomaly"] = (
            predictions == -1
        ).astype(int)

        output_path = (
            RESULT_DIR
            / f"isolation_forest_{name}.csv"
        )

        output.to_csv(
            output_path,
            index=False,
        )

        count = int(output["is_anomaly"].sum())
        percentage = 100 * count / len(output)

        print(f"\n{name.upper()}")
        print(f"Records: {len(output):,}")
        print(f"Flagged anomalies: {count:,}")
        print(f"Flagged percentage: {percentage:.2f}%")
        print(f"Saved: {output_path}")

    print("\nTRAINING AND SCORING COMPLETED")


if __name__ == "__main__":
    main()
