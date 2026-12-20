"""Model scoring, calibration and local SHAP explanations."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd

from fraud.features import FEATURES


def raw_score(model, name, frame):
    if name == "xgboost_weighted":
        return np.asarray(model.predict(frame, output_margin=True))
    if name == "isolation_forest":
        return -model.score_samples(frame)
    return np.asarray(model.decision_function(frame))


@dataclass
class FraudModel:
    name: str
    estimator: object
    calibrator: object
    threshold: float
    version: str
    baseline: dict

    def predict(self, frame):
        margin = raw_score(self.estimator, self.name, frame.loc[:, list(FEATURES)])
        return self.calibrator.predict_proba(margin.reshape(-1, 1))[:, 1]

    def explain(self, frame, limit=5):
        # Explain the underlying decision function, not the calibrated probability.
        values, base = shap_values(self.estimator, self.name, frame)
        values = np.asarray(values)[0]
        order = np.argsort(-np.abs(values))[:limit]
        return {
            "scale": "raw_model_margin",
            "base_value": float(np.asarray(base).reshape(-1)[0]),
            "contributions": [{"feature": FEATURES[i], "value": float(frame.iloc[0][FEATURES[i]]),
                               "contribution": float(values[i])} for i in order],
        }


def shap_values(model, name, frame):
    if name == "xgboost_weighted":
        # XGBoost's native TreeSHAP pred_contribs is efficient and exact in margin space.
        import xgboost as xgb
        values = model.get_booster().predict(xgb.DMatrix(frame, nthread=1), pred_contribs=True)
        return values[:, :-1], values[:, -1]
    import shap
    scaled = model.named_steps["scale"].transform(frame)
    linear = model.named_steps["model"]
    # StandardScaler centers the training set; a zero vector is its mean baseline.
    explainer = shap.LinearExplainer(linear, np.zeros((1, len(FEATURES))))
    explanation = explainer(scaled)
    return explanation.values, explanation.base_values


@dataclass
class SigmoidCalibrator:
    coefficient: float
    intercept: float

    def predict_proba(self, margins):
        from scipy.special import expit
        probabilities = expit(np.asarray(margins).reshape(-1) * self.coefficient + self.intercept)
        return np.column_stack((1 - probabilities, probabilities))


def export_xgboost(model: FraudModel, directory: Path):
    """Save a portable, non-pickle artifact for the bundled XGBoost model."""
    if model.name != "xgboost_weighted":
        raise ValueError("Portable export requires a fitted XGBoost classifier")
    directory.mkdir(parents=True, exist_ok=True)
    model.estimator.save_model(directory / "xgboost.json")
    metadata = {"name": model.name, "threshold": model.threshold, "version": model.version,
                "baseline": model.baseline, "feature_order": list(FEATURES),
                "calibration": {"coefficient": float(model.calibrator.coef_[0, 0]),
                                "intercept": float(model.calibrator.intercept_[0])}}
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def load_model(path: Path):
    if path.is_dir():
        from xgboost import XGBClassifier
        metadata = json.loads((path / "metadata.json").read_text())
        if metadata["name"] != "xgboost_weighted" or metadata["feature_order"] != list(FEATURES):
            raise ValueError("Model metadata does not match the serving feature contract")
        estimator = XGBClassifier(n_jobs=1)
        estimator.load_model(path / "xgboost.json")
        estimator.set_params(n_jobs=1)
        return FraudModel(metadata["name"], estimator, SigmoidCalibrator(**metadata["calibration"]),
                          metadata["threshold"], metadata["version"], metadata["baseline"])
    import joblib
    # Only load a joblib artifact trained locally from this project's trusted code.
    model = joblib.load(path)
    if model.name == "xgboost_weighted":
        model.estimator.set_params(n_jobs=1)
    return model
