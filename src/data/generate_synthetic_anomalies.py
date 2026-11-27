from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "splits" / "test.csv"

OUTPUT_DIR = ROOT / "data" / "synthetic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "synthetic_anomaly_test.csv"


# ==========================================
# 2. CONFIGURATION
# ==========================================

RANDOM_SEED = 42
ANOMALY_RATE = 0.05

rng = np.random.default_rng(RANDOM_SEED)


# ==========================================
# 3. LOAD TEST DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("Original dataset loaded:", df.shape)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df["synthetic_anomaly"] = 0
df["anomaly_type"] = "normal"


# ==========================================
# 4. SELECT ANOMALY RECORDS
# ==========================================

total_anomalies = int(len(df) * ANOMALY_RATE)

selected_indices = rng.choice(
    df.index.to_numpy(),
    size=total_anomalies,
    replace=False
)

anomaly_types = [
    "temperature_spike",
    "temperature_drop",
    "humidity_abnormal",
    "extreme_rainfall",
    "wind_speed_spike",
    "pressure_abnormal"
]

selected_types = rng.choice(
    anomaly_types,
    size=total_anomalies
)


# ==========================================
# 5. INJECT SYNTHETIC ANOMALIES
# ==========================================

for idx, anomaly_type in zip(selected_indices, selected_types):

    df.loc[idx, "synthetic_anomaly"] = 1
    df.loc[idx, "anomaly_type"] = anomaly_type

    if anomaly_type == "temperature_spike":

        df.loc[idx, "temperature_c"] += rng.uniform(15, 25)

    elif anomaly_type == "temperature_drop":

        df.loc[idx, "temperature_c"] -= rng.uniform(15, 25)

    elif anomaly_type == "humidity_abnormal":

        df.loc[idx, "humidity_percent"] = rng.choice([0, 100])

    elif anomaly_type == "extreme_rainfall":

        df.loc[idx, "rainfall_mm"] += rng.uniform(30, 60)

    elif anomaly_type == "wind_speed_spike":

        df.loc[idx, "wind_speed_ms"] += rng.uniform(20, 35)

    elif anomaly_type == "pressure_abnormal":

        df.loc[idx, "surface_pressure_hpa"] += rng.choice([-1, 1]) * rng.uniform(20, 35)


# ==========================================
# 6. SAVE SYNTHETIC DATASET
# ==========================================

df.to_csv(OUTPUT_FILE, index=False)

print("\n===================================")
print("SYNTHETIC ANOMALY GENERATION DONE")
print("===================================")

print("Total records:", len(df))
print("Synthetic anomalies:", int(df["synthetic_anomaly"].sum()))
print("Normal records:", int((df["synthetic_anomaly"] == 0).sum()))

print("\nAnomaly type distribution:")
print(df["anomaly_type"].value_counts())

print("\nSaved file:", OUTPUT_FILE)