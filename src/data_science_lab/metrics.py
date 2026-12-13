"""Competition metric plus complementary error measures."""

import numpy as np


def _arrays(y_true, y_pred):
    truth, pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if truth.ndim != 1 or pred.ndim != 1 or truth.shape != pred.shape or not len(truth):
        raise ValueError("Metrics require nonempty, equally sized one-dimensional arrays")
    if not np.isfinite(truth).all() or not np.isfinite(pred).all():
        raise ValueError("Metrics require finite values")
    if (truth < 0).any() or (pred < 0).any():
        raise ValueError("Sales and predictions must be nonnegative")
    return truth, pred


def rmspe(y_true, y_pred):
    """Root mean squared relative error, excluding zero actual sales entirely."""
    truth, pred = _arrays(y_true, y_pred)
    positive = truth > 0
    if not positive.any():
        return float("nan")  # Undefined, not a perfect score.
    return float(np.sqrt(np.mean(((truth[positive] - pred[positive]) / truth[positive]) ** 2)))


def score_predictions(y_true, y_pred):
    truth, pred = _arrays(y_true, y_pred)
    error = pred - truth
    return {
        "rmspe": rmspe(truth, pred),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
        "wape": float(np.abs(error).sum() / truth.sum()) if truth.sum() > 0 else float("nan"),
        "n_rows": len(truth),
        "n_positive": int((truth > 0).sum()),
    }
