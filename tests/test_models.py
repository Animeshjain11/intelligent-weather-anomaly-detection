
import numpy as np
import pandas as pd
from pathlib import Path

from src.models.predict_anomalies import predict_anomalies

ROOT = Path(__file__).resolve().parents[1]

TEST_DATA = ROOT / "data" / "processed" / "splits" / "test.csv"


def get_predictions():

    df = pd.read_csv(TEST_DATA).head(100).copy()

    return predict_anomalies(df)


def test_all_models_generate_predictions():

    result = get_predictions()

    required_columns = [
        "if_anomaly",
        "lof_anomaly",
        "ae_anomaly"
    ]

    for column in required_columns:
        assert column in result.columns


def test_prediction_count():

    result = get_predictions()

    assert len(result) == 100


def test_predictions_are_binary():

    result = get_predictions()

    for column in [
        "if_anomaly",
        "lof_anomaly",
        "ae_anomaly"
    ]:
        assert set(result[column].unique()).issubset({0, 1})


def test_anomaly_scores_are_finite():

    result = get_predictions()

    for column in [
        "if_score",
        "lof_score",
        "ae_score"
    ]:
        assert np.isfinite(result[column]).all()


def test_no_missing_predictions():

    result = get_predictions()

    prediction_columns = [
        "if_anomaly",
        "lof_anomaly",
        "ae_anomaly",
        "if_score",
        "lof_score",
        "ae_score"
    ]

    assert not result[prediction_columns].isnull().any().any()


def test_autoencoder_threshold():

    result = get_predictions()

    assert (
        (result["ae_anomaly"] == 1)
        ==
        (result["ae_score"] > 0.05035555735230446)
    ).all()
