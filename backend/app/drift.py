import numpy as np


def make_baseline(cols, bins=10):
    out = {}
    for k, v in cols.items():
        v = np.asarray(v, float)
        inner = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)))[1:-1]
        edges = np.concatenate([[-np.inf], inner, [np.inf]])
        out[k] = {"inner": inner.tolist(), "p": (np.histogram(v, edges)[0] / len(v)).tolist()}
    return out


def psi(base, values):
    edges = np.concatenate([[-np.inf], base["inner"], [np.inf]])
    a = np.clip(np.histogram(np.asarray(values, float), edges)[0] / max(len(values), 1), 1e-4, None)
    e = np.clip(np.array(base["p"]), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def label(v):
    return "stable" if v < 0.1 else "moderate shift" if v < 0.25 else "significant shift"
