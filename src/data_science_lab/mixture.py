"""One atom at zero and a lognormal conditional on observed activity."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .models import make_pipeline


def _parameters(p, mu, sigma):
    params = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (p, mu, sigma)))
    p, _, sigma = params
    if not np.isfinite(params).all() or ((p < 0) | (p > 1) | (sigma < 0)).any():
        raise ValueError("Require finite parameters, probability in [0,1] and nonnegative scale")
    return params


def mixture_mean(p, mu, sigma):
    """Expected observed value, including inactive days."""
    p, mu, sigma = _parameters(p, mu, sigma)
    return p * np.exp(np.where(p == 0, 0, mu + sigma**2 / 2))


def mixture_cdf(y, p, mu, sigma):
    """Inclusive probability, including a possible positive point mass at exp(mu)."""
    y, p, mu, sigma = np.broadcast_arrays(np.asarray(y, float), *_parameters(p, mu, sigma))
    if np.isnan(y).any():
        raise ValueError("Undefined outcome")
    with np.errstate(divide="ignore"):
        log_y = np.log(np.maximum(y, 0))
    z = (log_y - mu) / np.where(sigma == 0, 1, sigma)
    conditional = np.where(sigma == 0, (y >= np.exp(mu)) | (log_y == mu), ndtr(z))
    return np.where(y < 0, 0.0, (1 - p) + p * conditional)


def mixture_quantile(q, p, mu, sigma):
    """Generalized inverse on [0,1]. The lognormal upper endpoint is infinite."""
    q, p, mu, sigma = np.broadcast_arrays(np.asarray(q, float), *_parameters(p, mu, sigma))
    if not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
        raise ValueError("Quantile level must be in [0,1]")
    positive = ((p > 0) & (q > 1 - p) & (p > 1 - q)) | ((p == 1) & (q > 0)) | ((q == 1) & (p > 0))
    # Evaluate the conditional level through its survival probability to avoid
    # subtracting from one in the upper tail. No division by zero for p=0.
    tail = (1 - q) / np.where(p == 0, 1, p)
    z = np.where(q <= 0.5, ndtri((q - (1 - p)) / np.where(p == 0, 1, p)), -ndtri(tail))
    z = np.where(positive & (sigma > 0), z, 0)
    return np.where(positive, np.exp(mu + sigma * z), 0.0)


@dataclass
class TwoPart:
    classifier: Pipeline | None
    regressor: Pipeline | None
    frequency: float
    location: float
    scale: float
    n_jobs: int

    def parameters(self, x):
        """Predict both components without conditioning on realized activity."""
        with threadpool_limits(limits=self.n_jobs):
            p = (
                self.classifier.predict_proba(x)[:, 1]
                if self.classifier is not None
                else np.full(len(x), self.frequency)
            )
            mu = (
                self.regressor.predict(x)
                if self.regressor is not None
                else np.full(len(x), self.location)
            )
        _parameters(p, mu, self.scale)
        return pd.DataFrame(
            dict(
                p_active=p,
                log_location=mu,
                log_scale=self.scale,
                positive_median=np.exp(mu) if self.frequency else np.nan,
                mixture_mean=mixture_mean(p, mu, self.scale),
            )
        )

    def predict(self, x, alpha=0.1):
        if not 0 < alpha < 1:
            raise ValueError("Expected miscoverage in (0,1)")
        out = self.parameters(x)
        for name, level in (("q_low", alpha / 2), ("q_median", 0.5), ("q_high", 1 - alpha / 2)):
            out[name] = mixture_quantile(level, out.p_active, out.log_location, out.log_scale)
        return out


def fit_two_part(x, y, *, params, seed=42, n_jobs=1, min_positive_keys=20, records=None):
    """Fit log loss on all keys and log-value least squares on the positive subset.

    A one-class activity sample needs no classifier. With little support use the
    empirical log mean and population standard deviation, degenerating to a point
    for one observation. No positives means a zero distribution, with no G estimate.
    """
    y = np.asarray(y, float)
    if (
        not len(x)
        or y.shape != (len(x),)
        or not np.isfinite(y).all()
        or (y < 0).any()
        or type(min_positive_keys) is not int
        or min_positive_keys < 1
    ):
        raise ValueError("Require aligned nonnegative training data and a positive minimum")
    active = y > 0
    frequency = float(active.mean())
    logs = np.log(y[active])
    location = float(logs.mean()) if len(logs) else 0.0
    scale = 0.0
    classifier = regressor = None
    if records is None:
        records = []
    for name in ("activity", "positive_value"):
        binary = name == "activity"
        record = dict(
            recipe=name,
            population="nonnegative" if binary else "positive",
            train_rows=len(x) if binary else len(logs),
            train_zeros=int((~active).sum()) if binary else 0,
            objective="log_loss" if binary else "squared_error_on_log",
            status="failed",
            fit_attempted=False,
            fitted=False,
            fallback="none",
        )
        records.append(record)
        start = perf_counter()
        try:
            with threadpool_limits(limits=n_jobs):
                if binary and frequency in (0.0, 1.0):
                    record["fallback"] = "one_class"
                elif not binary and len(logs) < min_positive_keys:
                    record["fallback"] = "constant_log" if len(logs) else "no_positive_support"
                    scale = float(logs.std()) if len(logs) else 0.0
                else:
                    model = make_pipeline(x, "hist_boosting", params, seed, activity=binary)
                    record["fit_attempted"] = True
                    if binary:
                        classifier = model.fit(x, active.astype(int))
                    else:
                        xp = x.loc[active]
                        regressor = model.fit(xp, logs)
                        scale = float(np.sqrt(np.mean((logs - regressor.predict(xp)) ** 2)))
                    record["fitted"] = True
                record["status"] = "ok"
        except Exception as error:
            record["reason"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            record["fit_seconds"] = perf_counter() - start
    return TwoPart(classifier, regressor, frequency, location, scale, n_jobs)
