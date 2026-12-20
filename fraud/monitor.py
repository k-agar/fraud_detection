"""Population stability index with frozen reference bins."""
import numpy as np

from fraud.features import FEATURES


def reference_bins(frame, bins=10):
    result = {}
    for name in FEATURES:
        values = np.asarray(frame[name], dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1))[1:-1])
        # A cut at a constant value would make common zero-valued features misleading.
        unique = np.unique(values)
        if len(unique) <= bins:
            edges = (unique[:-1] + unique[1:]) / 2 if len(unique) > 1 else np.array([unique[0] - max(abs(unique[0]) * 1e-6, 1e-6), unique[0] + max(abs(unique[0]) * 1e-6, 1e-6)])
        counts = np.histogram(values, np.r_[-np.inf, edges, np.inf])[0]
        result[name] = {"edges": edges.tolist(), "proportions": (counts / len(values)).tolist()}
    return result


def psi(expected, actual, floor=1e-6):
    e, a = np.maximum(expected, floor), np.maximum(actual, floor)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def monitor(frame, baseline, min_samples=30):
    if len(frame) < min_samples:
        return {"status": "insufficient_data", "samples": len(frame), "features": []}
    features = []
    for name, ref in baseline.items():
        counts = np.histogram(frame[name], np.r_[-np.inf, ref["edges"], np.inf])[0]
        score = psi(ref["proportions"], counts / len(frame))
        features.append({"feature": name, "psi": round(score, 5),
                         "status": "high" if score >= .25 else "watch" if score >= .1 else "stable"})
    return {"status": "high" if any(f["status"] == "high" for f in features)
            else "watch" if any(f["status"] == "watch" for f in features) else "stable",
            "samples": len(frame), "features": sorted(features, key=lambda x: -x["psi"])}
