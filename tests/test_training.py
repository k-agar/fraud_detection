import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.monitor import monitor, psi, reference_bins
from fraud.model import load_model, raw_score, shap_values
from fraud.features import FEATURES, vector
from fraud.train import choose_threshold


def test_threshold_matches_brute_force_including_ties():
    p = np.array([.1, .2, .2, .4, .7, .8])
    y = np.array([0, 0, 1, 0, 1, 0])
    threshold, cost = choose_threshold(y, p, 1, 5)
    def loss(t):
        return (np.sum((p >= t) & (y == 0)) + 5 * np.sum((p < t) & (y == 1)))
    assert cost == min(loss(t) for t in [*p, 1])
    assert loss(threshold) == cost


def test_drift_detects_constant_shift():
    frame = pd.DataFrame({name: np.zeros(100) for name in FEATURES})
    ref = reference_bins(frame)
    assert psi([.3, .7], [.3, .7]) == 0
    assert monitor(frame, ref)["status"] == "stable"
    frame["amount"] = 100
    result = monitor(frame, ref)
    assert result["status"] == "high" and result["features"][0]["feature"] == "amount"
    assert monitor(frame.head(1), ref)["status"] == "insufficient_data"


def test_bundled_model_and_shap_additivity():
    model = load_model(Path("models/paysim"))
    x = vector({"event_time": 1735693200, "amount": 1000, "balance_before": 2000, "kind": "TRANSFER"}, {})
    p = model.predict(x)[0]
    assert 0 <= p <= 1
    values, base = shap_values(model.estimator, model.name, x)
    np.testing.assert_allclose(values.sum(axis=1) + base, raw_score(model.estimator, model.name, x), atol=1e-4)
    assert len(model.explain(x)["contributions"]) == 5


def test_recorded_training_splits():
    report = json.loads(Path("models/paysim/report.json").read_text())
    assert report["dataset"]["feature_rows"] == 6362620
    assert report["dataset"]["source"] == "paysim"
    assert report["split_rows"]["test_total"] == report["split_rows"]["test_evaluated"]
    end = report["time_boundaries"]["train_end_exclusive"]
    for f in report["folds"]:
        assert f["train_end_exclusive"] == f["validation_start"] < f["validation_end_exclusive"] <= end
    assert report["split_rows"]["train_fit"] <= report["split_rows"]["train_total"]


def test_smoke_training(tmp_path):
    from fraud.data import generate, build_features
    from fraud.train import train
    csv = tmp_path / "small.csv"
    parquet = tmp_path / "features.parquet"
    generate(csv, 22000, 7)
    result = build_features(csv, parquet)
    assert result["feature_rows"] == 22000
    report = train(parquet, tmp_path / "model", 8000, 2, 7, 1, 25, "synthetic")
    assert report["test"]["rows"] > 4000
    assert report["selected_model"] in ("logistic_weighted","logistic_smote","xgboost_weighted")
