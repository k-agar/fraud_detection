"""Features (SQL windows) -> time-series CV benchmark -> SMOTE+weighted XGBoost -> calibration -> cost-based threshold."""
import json
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import IsolationForest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from xgboost import XGBClassifier

from backend.app.config import ART_DIR, REVIEW_COST
from backend.app.db import engine
from backend.app.drift import make_baseline
from backend.app.features import FEATURES, FEATURE_SQL, add_derived


def xgb():
    return XGBClassifier(n_estimators=200, max_depth=5, learning_rate=.1, subsample=.8, colsample_bytree=.8,
                         scale_pos_weight=3, tree_method="hist", n_jobs=-1, random_state=7)


def models():
    return {
        "Logistic Regression": Pipeline([("q", QuantileTransformer(n_quantiles=200, output_distribution="normal")),
                                         ("m", LogisticRegression(class_weight="balanced", max_iter=500))]),
        "XGBoost (SMOTE + weighting)": ImbPipeline([("smote", SMOTE(sampling_strategy=.1, random_state=7)), ("m", xgb())]),
        "Isolation Forest": IsolationForest(n_estimators=150, random_state=7, n_jobs=-1),
    }


def predict(name, m, X):
    return -m.score_samples(X) if name == "Isolation Forest" else m.predict_proba(X)[:, 1]


def run():
    df = add_derived(pd.read_sql(FEATURE_SQL, engine))
    X, y = df[FEATURES], df.is_fraud.astype(int)
    print(f"{len(df):,} rows, {y.sum():,} fraud")

    cv = {}
    for k, (tr, te) in enumerate(TimeSeriesSplit(3).split(X)):
        for name, m in models().items():
            m.fit(X.iloc[tr]) if name == "Isolation Forest" else m.fit(X.iloc[tr], y.iloc[tr])
            s = predict(name, m, X.iloc[te])
            cv.setdefault(name, []).append((ap(y.iloc[te], s), auc(y.iloc[te], s)))
        print("fold", k + 1, "done")
    cv = {n: {"pr_auc": round(float(np.mean([a for a, _ in v])), 4), "roc_auc": round(float(np.mean([b for _, b in v])), 4)}
          for n, v in cv.items()}

    n = len(df); a, b = int(.7 * n), int(.85 * n)
    pipe = models()["XGBoost (SMOTE + weighting)"].fit(X[:a], y[:a])
    model = pipe.named_steps["m"]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(model.predict_proba(X[a:b])[:, 1], y[a:b])
    cal_val = iso.predict(model.predict_proba(X[a:b])[:, 1])

    def cost(yy, amt, pred):
        return float((amt[(yy == 1) & (~pred)].sum()) + ((yy == 0) & pred).sum() * REVIEW_COST)

    yv, av = y[a:b].values, df.amount[a:b].values
    thr = min(np.linspace(.02, .98, 97), key=lambda t: cost(yv, av, cal_val >= t))

    yt, at = y[b:].values, df.amount[b:].values
    pt = iso.predict(model.predict_proba(X[b:])[:, 1]); pred = pt >= thr
    tp = int(((yt == 1) & pred).sum())
    test = {"pr_auc": round(float(ap(yt, pt)), 4), "roc_auc": round(float(auc(yt, pt)), 4),
            "precision": round(tp / max(pred.sum(), 1), 4), "recall": round(tp / max(yt.sum(), 1), 4),
            "cost_with_model": round(cost(yt, at, pred), 2), "cost_without_model": round(float(at[yt == 1].sum()), 2)}

    joblib.dump({"model": model, "iso": iso, "threshold": float(thr)}, ART_DIR / "model.joblib")
    (ART_DIR / "baseline.json").write_text(json.dumps(make_baseline(
        {"amount": X.amount[:a], "old_bal": X.old_bal[:a], "score": cal_val})))
    (ART_DIR / "metrics.json").write_text(json.dumps({
        "rows": n, "fraud_rate": round(float(y.mean()), 5), "cv": cv, "test": test,
        "threshold": round(float(thr), 3), "review_cost": REVIEW_COST}, indent=2))
    print(json.dumps(test, indent=2), "threshold", thr)


if __name__ == "__main__":
    run()
