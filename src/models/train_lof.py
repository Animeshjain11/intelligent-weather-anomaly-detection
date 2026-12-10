
"""
Local Outlier Factor (LOF) for Weather Anomaly Detection.

Training: 2021-2023
Validation: 2024
Testing: 2025

Novelty detection mode is used so the model
can score unseen validation and test records.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.neighbors import LocalOutlierFactor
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

CONTAMINATION = 0.01
N_NEIGHBORS = 35


def load_split(name):

    file_path = SPLIT_DIR / f"{name}.csv"

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    df = pd.read_csv(file_path)

    missing = set(FEATURES) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    if not np.isfinite(
        df[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"Non-finite values found in {name}"
        )

    return df


def main():

    print("=" * 60)
    print("LOCAL OUTLIER FACTOR TRAINING")
    print("=" * 60)

    train = load_split("train")
    validation = load_split("validation")
    test = load_split("test")

    print("\nTraining records:", len(train))
    print("Validation records:", len(validation))
    print("Testing records:", len(test))

    # Fit scaler only on training data
    scaler = StandardScaler()

    X_train = scaler.fit_transform(
        train[FEATURES]
    )

    X_validation = scaler.transform(
        validation[FEATURES]
    )

    X_test = scaler.transform(
        test[FEATURES]
    )

    # Novelty detection allows prediction
    # on previously unseen observations.
    model = LocalOutlierFactor(
        n_neighbors=N_NEIGHBORS,
        contamination=CONTAMINATION,
        novelty=True,
        n_jobs=-1,
    )

    print("\nTraining LOF model...")

    model.fit(X_train)

    # Save model and preprocessing configuration
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "features": FEATURES,
            "contamination": CONTAMINATION,
            "n_neighbors": N_NEIGHBORS,
        },
        MODEL_DIR / "lof_model.joblib",
    )

    print("\nLOF model saved successfully.")

    datasets = {
        "train": (train, X_train),
        "validation": (validation, X_validation),
        "test": (test, X_test),
    }

    for name, (df, X) in datasets.items():

        predictions = model.predict(X)

        # Negate decision_function so higher score means more anomalous
        # and score > 0 corresponds to predict() == -1.
        anomaly_scores = -model.decision_function(X)

        output = df[
            ["timestamp", "city"]
        ].copy()

        output["anomaly_score"] = anomaly_scores

        output["is_anomaly"] = (
            predictions == -1
        ).astype(int)

        output_file = (
            RESULT_DIR / f"lof_{name}.csv"
        )

        output.to_csv(
            output_file,
            index=False,
        )

        count = int(
            output["is_anomaly"].sum()
        )

        percentage = (
            count / len(output)
        ) * 100

        print(f"\n{name.upper()} RESULTS")

        print("Records:", len(output))

        print("Flagged anomalies:", count)

        print(
            f"Flagged percentage: {percentage:.2f}%"
        )

        print("Saved:", output_file)

    print("\nLOF TRAINING COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
