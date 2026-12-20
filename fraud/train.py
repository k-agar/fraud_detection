"""Expanding-window validation, calibration, threshold selection and final evaluation."""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_score, recall_score, roc_auc_score, f1_score)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from fraud.features import FEATURES
from fraud.model import FraudModel, raw_score, shap_values, export_xgboost
from fraud.monitor import reference_bins, monitor

SUPERVISED = ("logistic_weighted", "logistic_smote", "xgboost_weighted")
CANDIDATES = (*SUPERVISED, "isolation_forest")


def fit_model(name, x, y, seed):
    ratio = float((y == 0).sum() / max((y == 1).sum(), 1))
    if name == "isolation_forest":
        model = IsolationForest(n_estimators=80, max_samples=1024, random_state=seed, n_jobs=4)
        # Fit the anomaly detector on known normal training events, never validation data.
        return model.fit(x.loc[y == 0])
    if name == "xgboost_weighted":
        return XGBClassifier(n_estimators=140, max_depth=4, learning_rate=.08,
                             subsample=.9, colsample_bytree=.9, tree_method="hist",
                             scale_pos_weight=ratio, eval_metric="logloss", n_jobs=4,
                             random_state=seed).fit(x, y)
    if name == "logistic_smote":
        count = int((y == 1).sum())
        if count < 2:
            raise ValueError("SMOTE requires at least two positives in the training fold")
        steps = [("scale", StandardScaler()),
                 ("smote", SMOTE(sampling_strategy=max(.20, 1 / ratio), random_state=seed,
                                 k_neighbors=min(5, count - 1))),
                 ("model", LogisticRegression(max_iter=600, random_state=seed))]
    else:
        steps = [("scale", StandardScaler()),
                 ("model", LogisticRegression(max_iter=600, class_weight="balanced", random_state=seed))]
    return Pipeline(steps).fit(x, y)


def choose_threshold(y, probabilities, false_positive_cost=1.0, false_negative_cost=25.0):
    """Minimize empirical monetary cost; evaluate tied scores as one group."""
    y, probabilities = np.asarray(y), np.asarray(probabilities)
    order = np.argsort(-probabilities, kind="stable")
    scores, labels = probabilities[order], y[order]
    ends = np.r_[np.where(scores[:-1] != scores[1:])[0], len(scores) - 1]
    tp = np.cumsum(labels)[ends]
    fp = ends + 1 - tp
    costs = false_positive_cost * fp + false_negative_cost * (y.sum() - tp)
    # Include the no-alert policy (threshold above the largest observed probability).
    costs = np.r_[false_negative_cost * y.sum(), costs]
    thresholds = np.r_[np.nextafter(scores[0], np.inf), scores[ends]]
    i = int(np.argmin(costs))
    return float(thresholds[i]), float(costs[i])


def evaluate(y, p, threshold, fp_cost, fn_cost):
    decisions = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, decisions, labels=[0, 1]).ravel()
    return {
        "rows": int(len(y)), "positive_rows": int(np.sum(y)),
        "prevalence": float(np.mean(y)), "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)), "brier_score": float(brier_score_loss(y, p)),
        "precision": float(precision_score(y, decisions, zero_division=0)),
        "recall": float(recall_score(y, decisions, zero_division=0)),
        "f1": float(f1_score(y, decisions, zero_division=0)), "threshold": threshold,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "illustrative_cost": float(fp * fp_cost + fn * fn_cost),
    }


def train(path, output, cap, cv_folds, seed, fp_cost, fn_cost, data_source, test_cap=0):
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET memory_limit='3GB'")
    con.read_parquet(str(path)).create_view("features")
    n, positives = con.execute("SELECT count(*), sum(label) FROM features").fetchone()
    bounds = con.execute("SELECT min(event_time), quantile_disc(event_time, 0.6), quantile_disc(event_time, 0.7), quantile_disc(event_time, 0.8), max(event_time) FROM features").fetchone()
    first, train_end, cal_end, tune_end, last = map(int, bounds)
    if not first < train_end < cal_end < tune_end <= last:
        raise ValueError("Insufficient distinct timestamps for chronological evaluation")

    def get(lo, hi, limit):
        # Hash sampling is deterministic and uniform within the given time partition.
        query = "SELECT label, " + ", ".join(FEATURES) + " FROM features WHERE event_time >= ? AND event_time < ?"
        if limit:
            query += f" ORDER BY hash(transaction_id, {int(seed)}) LIMIT {int(limit)}"
        frame = con.execute(query, [lo, hi]).fetchdf()
        x = frame.loc[:, list(FEATURES)].astype(np.float32)
        y = frame["label"].to_numpy(dtype=np.int32)
        if len(np.unique(y)) != 2:
            raise ValueError(f"Both classes required in {lo}..{hi}; generate more data")
        return x, y

    def split_count(lo, hi):
        return int(con.execute("SELECT count(*) FROM features WHERE event_time >= ? AND event_time < ?", [lo, hi]).fetchone()[0])

    splits = []
    # Walk forward over the first 60%; validation windows never cross calibration.
    edges = np.linspace(first, train_end, cv_folds + 2).astype("int64")
    cv = {name: [] for name in CANDIDATES}
    with threadpool_limits(limits=4):
        for fold in range(cv_folds):
            a, b = int(edges[fold + 1]), int(edges[fold + 2])
            x, y = get(first, a, cap)
            xv, yv = get(a, b, cap)
            splits.append({"train_start": first, "train_end_exclusive": a,
                           "validation_start": a, "validation_end_exclusive": b,
                           "train_rows": len(y), "validation_rows": len(yv)})
            for name in CANDIDATES:
                estimator = fit_model(name, x, y, seed)
                p = raw_score(estimator, name, xv)
                cv[name].append(float(average_precision_score(yv, p)))
                print(f"fold {fold+1}/{cv_folds} {name}: AP={cv[name][-1]:.5f}", flush=True)
        summary = {name: {"fold_average_precision": scores, "mean_average_precision": float(np.mean(scores))}
                   for name, scores in cv.items()}
        winner = max(SUPERVISED, key=lambda name: summary[name]["mean_average_precision"])
        x, y = get(first, train_end, cap)
        estimator = fit_model(winner, x, y, seed)
        xc, yc = get(train_end, cal_end, cap)
        margins = raw_score(estimator, winner, xc)
        calibrator = LogisticRegression(max_iter=400, random_state=seed).fit(margins.reshape(-1, 1), yc)
        version = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        model = FraudModel(winner, estimator, calibrator, .5, version, reference_bins(x))
        xt, yt = get(cal_end, tune_end, cap)
        model.threshold, cost = choose_threshold(yt, model.predict(xt), fp_cost, fn_cost)
        xe, ye = get(tune_end, last + 1, test_cap)
        test_probabilities = model.predict(xe)
        result = evaluate(ye, test_probabilities, model.threshold, fp_cost, fn_cost)
        example = x.iloc[:min(256, len(x))]
        values, _ = shap_values(estimator, winner, example)
        importance = sorted([{"feature": name, "mean_abs_shap": float(v)}
                             for name, v in zip(FEATURES, np.mean(np.abs(values), axis=0))],
                            key=lambda row: -row["mean_abs_shap"])
        report = {
            "dataset": {"source": data_source, "feature_rows": int(n), "fraud_rows": int(positives)},
            "selected_model": winner, "model_version": version, "features": list(FEATURES),
            "cross_validation": summary, "folds": splits, "sampling_cap_per_train_validation_slice": cap,
            "split_rows": {"train_total": split_count(first, train_end), "train_fit": len(y),
                           "calibration_total": split_count(train_end, cal_end), "calibration_fit": len(yc),
                           "threshold_total": split_count(cal_end, tune_end), "threshold_fit": len(yt),
                           "test_total": split_count(tune_end, last + 1), "test_evaluated": len(ye)},
            "time_boundaries": {"train_end_exclusive": train_end, "calibration_end_exclusive": cal_end,
                                "threshold_end_exclusive": tune_end},
            "cost_assumptions": {"false_positive": fp_cost, "false_negative": fn_cost},
            "threshold_tuning": {"threshold": model.threshold, "calibration": "sigmoid_on_disjoint_period",
                                 "observed_tuning_cost": cost},
            "test": result, "shap_importance": importance,
            "test_feature_drift": monitor(xe, model.baseline),
            "training_seconds": round(time.perf_counter() - start, 2),
        }
        joblib.dump(model, output / "model.joblib", compress=3)
        if winner == "xgboost_weighted":
            export_xgboost(model, output / "portable")
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"selected": winner, "rows": n, "test": result,
                          "training_seconds": report["training_seconds"]}, indent=2), flush=True)
    con.close()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", type=Path, default=Path("data/features.parquet"))
    p.add_argument("--output", type=Path, default=Path("artifacts"))
    p.add_argument("--cap", type=int, default=200_000, help="Maximum sample size per train/calibration/tuning/validation slice; 0 uses all rows")
    p.add_argument("--test-cap", type=int, default=0)
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp-cost", type=float, default=1)
    p.add_argument("--fn-cost", type=float, default=25)
    p.add_argument("--source", default="synthetic", choices=["synthetic", "paysim", "custom"])
    args = p.parse_args()
    if args.cap < 0 or args.test_cap < 0 or args.folds < 2 or args.fp_cost <= 0 or args.fn_cost <= 0:
        p.error("Caps must be nonnegative, folds >= 2, and costs positive")
    train(args.features, args.output, args.cap, args.folds, args.seed, args.fp_cost, args.fn_cost, args.source, args.test_cap)


if __name__ == "__main__":
    main()
