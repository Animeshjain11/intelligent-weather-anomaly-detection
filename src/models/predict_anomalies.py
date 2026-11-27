
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"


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
