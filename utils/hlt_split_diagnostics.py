"""Small physics-weighted diagnostics for the split-input ablation."""

import numpy as np


def fit_probe(x, y, w):
    """Fit a weighted linear probe with an intercept on model-training events."""
    x, y, w = (np.asarray(z, dtype=np.float64) for z in (x, y, w))
    w = w / w.sum()
    xm, ym = w @ x, float(w @ y)
    root = np.sqrt(w)
    coeff = np.linalg.lstsq((x - xm) * root[:, None], (y - ym) * root, rcond=1e-8)[0]
    return {"coef": coeff.tolist(), "intercept": float(ym - xm @ coeff), "training_target_mean": ym}


def probe_report(fit, x, y, w):
    """Checking R² and skill relative to predicting the frozen training mean."""
    x, y, w = (np.asarray(z, dtype=np.float64) for z in (x, y, w))
    if w.sum() <= 0:
        return {"effective_events": 0., "r2": None, "skill_vs_training_mean": None}
    w = w / w.sum()
    prediction = x @ np.asarray(fit["coef"]) + fit["intercept"]
    mse = float(w @ np.square(y - prediction))
    variance = float(w @ np.square(y - w @ y))
    constant_mse = float(w @ np.square(y - fit["training_target_mean"]))
    return {"effective_events": float(1 / (w @ w)), "r2": 1 - mse / variance if variance > 0 else None,
            "skill_vs_training_mean": 1 - mse / constant_mse if constant_mse > 0 else None}


def weighted_log_correlation(left, right, weights):
    """Weighted Pearson r on log1p-transformed nonnegative physics scores."""
    x, y = (np.log1p(np.asarray(value, dtype=np.float64)) for value in (left, right))
    w = np.asarray(weights, dtype=np.float64)
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    x, y = x - w @ x, y - w @ y
    norm = np.sqrt((w @ x**2) * (w @ y**2))
    return float((w @ (x * y)) / norm) if norm > 0 else None
