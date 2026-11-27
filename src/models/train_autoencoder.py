
"""
PyTorch Autoencoder for Weather Anomaly Detection.

Training: 2021-2023
Validation: 2024
Testing: 2025

Threshold is selected using the 99th percentile
of validation reconstruction errors.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. CONFIGURATION
# ==========================================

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

BATCH_SIZE = 512
EPOCHS = 30
LEARNING_RATE = 0.001

THRESHOLD_PERCENTILE = 99

RANDOM_SEED = 42


# ==========================================
# 2. DEVICE CONFIGURATION
# ==========================================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Selected device:", DEVICE)


# ==========================================
# 3. AUTOENCODER ARCHITECTURE
# ==========================================

class WeatherAutoencoder(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Linear(input_dim, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 12),
            nn.ReLU(),

        )

        self.decoder = nn.Sequential(

            nn.Linear(12, 32),
            nn.ReLU(),

            nn.Linear(32, 64),
            nn.ReLU(),

            nn.Linear(64, input_dim),

        )

    def forward(self, x):

        encoded = self.encoder(x)

        reconstructed = self.decoder(encoded)

        return reconstructed


# ==========================================
# 4. LOAD DATA
# ==========================================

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

    values = df[FEATURES].to_numpy(dtype=np.float32)

    if not np.isfinite(values).all():
        raise ValueError(
            f"Non-finite values found in {name}"
        )

    return df


# ==========================================
# 5. PREPARE DATA
# ==========================================

def prepare_data(train, validation, test):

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

    X_train = X_train.astype(np.float32)
    X_validation = X_validation.astype(np.float32)
    X_test = X_test.astype(np.float32)

    train_tensor = torch.tensor(
        X_train,
        dtype=torch.float32,
    )

    train_dataset = TensorDataset(train_tensor)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    return (
        scaler,
        X_train,
        X_validation,
        X_test,
        train_loader,
    )


# ==========================================
# 6. TRAIN MODEL
# ==========================================

def train_model(model, train_loader):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    model.train()

    for epoch in range(EPOCHS):

        total_loss = 0.0

        for (batch,) in train_loader:

            batch = batch.to(DEVICE)

            optimizer.zero_grad()

            reconstructed = model(batch)

            loss = criterion(
                reconstructed,
                batch,
            )

            loss.backward()

            optimizer.step()

            total_loss += (
                loss.item() * len(batch)
            )

        average_loss = (
            total_loss / len(train_loader.dataset)
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.6f}"
        )

    return model


# ==========================================
# 7. CALCULATE RECONSTRUCTION ERROR
# ==========================================

def calculate_errors(model, values):

    model.eval()

    errors = []

    with torch.no_grad():

        for start in range(0, len(values), BATCH_SIZE):

            batch = torch.tensor(
                values[start:start + BATCH_SIZE],
                dtype=torch.float32,
                device=DEVICE,
            )

            reconstructed = model(batch)

            batch_errors = torch.mean(
                (batch - reconstructed) ** 2,
                dim=1,
            )

            errors.extend(
                batch_errors.cpu().numpy()
            )

    return np.asarray(errors)


# ==========================================
# 8. SAVE SCORES
# ==========================================

def save_scores(name, df, errors, threshold):

    output = df[
        ["timestamp", "city"]
    ].copy()

    output["anomaly_score"] = errors

    output["is_anomaly"] = (
        errors > threshold
    ).astype(int)

    output_file = (
        RESULT_DIR / f"autoencoder_{name}.csv"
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


# ==========================================
# 9. MAIN
# ==========================================

def main():

    print("=" * 60)
    print("PYTORCH WEATHER AUTOENCODER")
    print("=" * 60)

    train = load_split("train")
    validation = load_split("validation")
    test = load_split("test")

    print("\nTraining records:", len(train))
    print("Validation records:", len(validation))
    print("Testing records:", len(test))

    (
        scaler,
        X_train,
        X_validation,
        X_test,
        train_loader,
    ) = prepare_data(
        train,
        validation,
        test,
    )

    model = WeatherAutoencoder(
        input_dim=len(FEATURES)
    ).to(DEVICE)

    print("\nTraining Autoencoder...")

    model = train_model(
        model,
        train_loader,
    )

    # Calculate validation errors first
    validation_errors = calculate_errors(
        model,
        X_validation,
    )

    # Select threshold from validation only
    threshold = float(
        np.percentile(
            validation_errors,
            THRESHOLD_PERCENTILE,
        )
    )

    print("\nValidation threshold:", threshold)

    # Calculate all dataset errors
    train_errors = calculate_errors(
        model,
        X_train,
    )

    test_errors = calculate_errors(
        model,
        X_test,
    )

    # Save complete model package
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_dim": len(FEATURES),
        "features": FEATURES,
        "threshold": threshold,
        "threshold_percentile": THRESHOLD_PERCENTILE,
    }

    torch.save(
        checkpoint,
        MODEL_DIR / "weather_autoencoder.pth",
    )

    joblib.dump(
        scaler,
        MODEL_DIR / "autoencoder_scaler.joblib",
    )

    # Save threshold separately for easy reuse
    joblib.dump(
        threshold,
        MODEL_DIR / "autoencoder_threshold.joblib",
    )

    print("\nAutoencoder saved successfully.")

    save_scores(
        "train",
        train,
        train_errors,
        threshold,
    )

    save_scores(
        "validation",
        validation,
        validation_errors,
        threshold,
    )

    save_scores(
        "test",
        test,
        test_errors,
        threshold,
    )

    print("\n" + "=" * 60)
    print("AUTOENCODER TRAINING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":

    main()
