"""Empirical rolling-error bands; no IID or temporal coverage guarantee."""

import numpy as np

from .metrics import _arrays


class ResidualBands:
    def __init__(self, alpha=0.1, scale_floor=100.0):
        if not 0 < alpha < 1 or not np.isfinite(scale_floor) or scale_floor <= 0:
            raise ValueError("Use alpha in (0, 1) and a positive finite scale_floor")
        self.alpha = alpha
        self.scale_floor = scale_floor

    def fit(self, actual, predicted):
        y, pred = _arrays(actual, predicted)
        mask = y > 0
        if not mask.any():
            raise ValueError("Residual bands require positive-sales calibration observations")
        residual = np.abs(y[mask] - pred[mask]) / np.maximum(pred[mask], self.scale_floor)
        self.relative_width_ = float(np.quantile(residual, 1 - self.alpha, method="higher"))
        self.calibration_rows_ = int(mask.sum())
        return self

    def predict(self, predicted, closed=None):
        if not hasattr(self, "relative_width_"):
            raise ValueError("Fit the residual bands first")
        pred = np.asarray(predicted, dtype=float)
        _arrays(pred, pred)
        half_width = self.relative_width_ * np.maximum(pred, self.scale_floor)
        lower, upper = np.maximum(0, pred - half_width), pred + half_width
        if closed is not None:
            closed = np.asarray(closed, dtype=bool)
            if closed.shape != pred.shape:
                raise ValueError("closed mask must align with predictions")
            lower[closed], upper[closed] = 0, 0
        return lower, upper
