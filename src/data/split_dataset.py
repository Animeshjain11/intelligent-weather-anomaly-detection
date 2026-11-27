
"""
Chronological Dataset Split

Train:      2021-2023
Validation: 2024
Test:       2025

Splitting is performed separately by timestamp,
not randomly, to prevent future-data leakage.
"""

from pathlib import Path
import json

import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed" / "weather_features.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "splits"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SPLIT_CONFIG = {
    "train": {
        "start": "2021-01-01",
        "end": "2023-12-31 23:00:00",
    },
    "validation": {
        "start": "2024-01-01",
        "end": "2024-12-31 23:00:00",
    },
    "test": {
        "start": "2025-01-01",
        "end": "2025-12-31 23:00:00",
    },
}


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="raise",
    )

    df = df.sort_values(
        ["city", "timestamp"]
    ).reset_index(drop=True)

    return df


# ==========================================
# 3. REMOVE INITIAL WARM-UP RECORDS
# ==========================================

def remove_warmup_records(df):

    # Lag-24 and rolling-24h features need
    # 24 previous hourly observations.
    feature_columns = [
        column
        for column in df.columns
        if "_lag_" in column or "_rolling_" in column
    ]

    before = len(df)

    df = df.dropna(
        subset=feature_columns
    ).copy()

    removed = before - len(df)

    print(
        f"Initial warm-up records removed: {removed}"
    )

    return df


# ==========================================
# 4. CHRONOLOGICAL SPLITTING
# ==========================================

def create_splits(df):

    splits = {}

    for split_name, dates in SPLIT_CONFIG.items():

        start = pd.Timestamp(dates["start"])
        end = pd.Timestamp(dates["end"])

        split_df = df[
            (df["timestamp"] >= start)
            & (df["timestamp"] <= end)
        ].copy()

        if split_df.empty:
            raise ValueError(
                f"{split_name} dataset is empty."
            )

        splits[split_name] = split_df

    return splits


# ==========================================
# 5. SAVE DATASETS
# ==========================================

def save_splits(splits):

    summary = {}

    for split_name, split_df in splits.items():

        output_file = (
            OUTPUT_DIR / f"{split_name}.csv"
        )

        split_df.to_csv(
            output_file,
            index=False,
        )

        summary[split_name] = {
            "records": int(len(split_df)),
            "start_date": str(
                split_df["timestamp"].min()
            ),
            "end_date": str(
                split_df["timestamp"].max()
            ),
            "cities": sorted(
                split_df["city"].unique().tolist()
            ),
            "city_counts": {
                city: int(count)
                for city, count in (
                    split_df["city"].value_counts().items()
                )
            },
            "file": str(output_file),
        }

        print(
            f"\n{split_name.upper()}: "
            f"{len(split_df):,} records"
        )

        print(
            f"Saved: {output_file}"
        )

    return summary


# ==========================================
# 6. CHECK SPLIT INTEGRITY
# ==========================================

def validate_splits(splits):

    train_end = splits["train"]["timestamp"].max()
    val_start = splits["validation"]["timestamp"].min()
    val_end = splits["validation"]["timestamp"].max()
    test_start = splits["test"]["timestamp"].min()

    assert train_end < val_start, (
        "Training and validation dates overlap."
    )

    assert val_end < test_start, (
        "Validation and test dates overlap."
    )

    for name, df in splits.items():

        assert df["timestamp"].notna().all()

        assert df["city"].nunique() == 3

    print("\nSplit integrity checks passed.")


# ==========================================
# 7. MAIN
# ==========================================

def main():

    print("=" * 60)
    print("CHRONOLOGICAL DATASET SPLITTING")
    print("=" * 60)

    df = load_data()

    print("\nOriginal records:", len(df))

    df = remove_warmup_records(df)

    splits = create_splits(df)

    validate_splits(splits)

    summary = save_splits(splits)

    report_file = (
        OUTPUT_DIR / "split_summary.json"
    )

    with open(
        report_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 60)
    print("DATA SPLITTING COMPLETED")
    print("=" * 60)

    print("\nTotal records:", len(df))

    print(
        "Training:",
        len(splits["train"]),
    )

    print(
        "Validation:",
        len(splits["validation"]),
    )

    print(
        "Testing:",
        len(splits["test"]),
    )

    print("\nSummary:", report_file)


if __name__ == "__main__":
    main()
