"""Chronological interval diagnostics for forecasts from frozen models."""

from decimal import Decimal

import numpy as np
import pandas as pd

from .metrics import _arrays

QUANTILES = ["q_low", "q_median", "q_high"]
METHODS = ("residual", "raw", "calibrated")
SCALE_FLOOR = 100.0


def finite_quantile(scores, alpha):
    """Return (value, one-based rank) or fail if no finite order statistic exists."""
    if not 0 < alpha < 1:
        raise ValueError("Use alpha in (0, 1)")
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Calibration scores must be a finite vector")
    n = len(values)
    # ceil((n + 1) * (1 - alpha)), without a spurious extra rank at decimal ties.
    rank = n + 1 - int((n + 1) * Decimal(str(alpha)))
    if rank > n:
        raise ValueError(
            f"Insufficient calibration data: rank {rank} exceeds {n} possibly-open rows. "
            "Reserve more calibration observations or pre-specify a lower nominal level."
        )
    return float(np.partition(values, rank - 1)[rank - 1]), rank


def _pinball(y, q, level):
    error = y - q
    return float(np.maximum(level * error, (level - 1) * error).mean())


def interval_metrics(actual, lower, upper, alpha, median=None):
    """Mean inclusive coverage, width, interval score and pinball losses in sales units."""
    if not 0 < alpha < 1:
        raise ValueError("Use alpha in (0, 1)")
    y, lo = _arrays(actual, lower)
    _, hi = _arrays(y, upper)
    if (lo > hi).any():
        raise ValueError("Interval endpoints are reversed")
    width = hi - lo
    penalty = (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return {
        "coverage": float(((lo <= y) & (y <= hi)).mean()),
        "width": float(width.mean()),
        "interval_score": float((width + penalty).mean()),
        "pinball_low": _pinball(y, lo, alpha / 2),
        "pinball_median": _pinball(y, _arrays(y, median)[1], 0.5) if median is not None else np.nan,
        "pinball_high": _pinball(y, hi, 1 - alpha / 2),
    }


def _prepare(frame, horizon_days):
    """Validate timing and repair crossings in both calibration and evaluation."""
    keys = ["Store", "forecast_origin", "horizon_day"]
    required = {*keys, "target_date", "Sales", "Open", "StoreType", "prediction", *QUANTILES}
    missing = required - set(frame)
    if missing or frame.empty:
        raise ValueError(
            f"Need nonempty interval forecasts with all fields. Missing {sorted(missing)}"
        )
    f = frame.reset_index(drop=True).copy()
    f["forecast_origin"] = pd.to_datetime(f.forecast_origin)
    f["target_date"] = pd.to_datetime(f.target_date)
    days = f.horizon_day
    if f[keys].isna().any().any() or f.duplicated(keys).any():
        raise ValueError("Missing or duplicate forecast keys")
    origins = f.forecast_origin.drop_duplicates().sort_values()
    if origins.diff().lt(pd.Timedelta(days=horizon_days)).any():
        raise ValueError("Overlapping forecast horizons are unsupported")
    if (
        not (days.between(1, horizon_days) & days.mod(1).eq(0)).all()
        or not (f.forecast_origin + pd.to_timedelta(days, unit="D")).eq(f.target_date).all()
    ):
        raise ValueError("Target date must equal forecast origin plus an in-range horizon day")
    if not f.Open.dropna().isin([0, 1]).all():
        raise ValueError("Open must be 0, 1 or unknown")
    _arrays(f.Sales, f.prediction)
    values = f[QUANTILES].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Quantiles must be finite and nonnegative")
    f.loc[f.Open.eq(0), ["prediction", *QUANTILES]] = 0.0
    values = f[QUANTILES].to_numpy(dtype=float)
    f["crossed"] = (np.diff(values, axis=1) < 0).any(axis=1)
    f[["raw_lower", "repaired_median", "raw_upper"]] = np.sort(values, axis=1)
    return f


def _groups(f):
    possible = f.Open.fillna(1).ne(0)
    yield "population", "possibly_open", f.index[possible]
    yield "population", "all", f.index
    yield "population", "closed", f.index[~possible]
    yield "population", "open_zero", f.index[possible & f.Sales.eq(0)]
    yield "population", "positive", f.index[possible & f.Sales.gt(0)]
    for dimension, series in (
        ("horizon_week", (f.horizon_day.astype(int) - 1) // 7 + 1),
        ("StoreType", f.StoreType),
    ):
        # Keep a denominator even when an entire group is closed.
        for group, block in f.groupby(series, dropna=False, observed=True):
            yield dimension, str(group), block.index[possible.loc[block.index]]


def _diagnostics(f, alpha, min_group_size):
    records = []
    for dimension, group, indices in _groups(f):
        rows = f.loc[indices]
        sparse = len(rows) < (1 if dimension == "population" else min_group_size)
        for scenario, factor in (("observed", 1.0), ("synthetic_shift_1.5x", 1.5)):
            for method in METHODS:
                result = {
                    "scenario": scenario,
                    "method": method,
                    "dimension": dimension,
                    "group": group,
                    "n_rows": len(rows),
                    "status": "sparse" if sparse else "ok",
                    "nominal": 1 - alpha,
                }
                if not sparse:
                    result.update(
                        interval_metrics(
                            rows.Sales * factor,
                            rows[f"{method}_lower"],
                            rows[f"{method}_upper"],
                            alpha,
                            None if method == "residual" else rows.repaired_median,
                        )
                    )
                records.append(result)
    return pd.DataFrame(records)


def evaluate_intervals(calibration, evaluation, *, alpha, min_group_size, horizon_days):
    """Compare frozen point and quantile forecasts at a strictly later origin.

    Calibrate once, pooling all possibly-open rows including zeros. Evaluation
    labels enter diagnostics only. Both inputs must use the same pre-calibration
    model fits, with histories refreshed only at issuance. See docs/INTERVALS.md.
    """
    for value in (min_group_size, horizon_days):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("min_group_size and horizon_days must be positive integers")
    cal = _prepare(calibration, horizon_days)
    out = _prepare(evaluation, horizon_days)
    if (
        cal.target_date.max() > out.forecast_origin.min()
        or cal.forecast_origin.max() + pd.Timedelta(days=horizon_days) > out.forecast_origin.min()
    ):
        raise ValueError("Calibration labels must be observed by the first evaluation origin")
    for column in ("model_id", "fit_cutoff"):
        if column in cal or column in out:
            if column not in cal or column not in out:
                raise ValueError(f"Missing frozen model metadata: {column}")
            values = pd.concat([cal[column], out[column]])
            if values.isna().any() or values.nunique() != 1:
                raise ValueError(f"Calibration and evaluation require identical {column}")
    if "fit_cutoff" in cal and pd.Timestamp(cal.fit_cutoff.iloc[0]) > cal.forecast_origin.min():
        raise ValueError("Frozen fit must precede calibration targets")
    possible = cal[cal.Open.fillna(1).ne(0)]
    # Widen-only variant of conformalized quantile regression.
    misses = np.maximum(possible.raw_lower - possible.Sales, possible.Sales - possible.raw_upper)
    adjustment, rank = finite_quantile(np.maximum(0, misses), alpha)
    scale = np.maximum(possible.prediction, SCALE_FLOOR)
    relative_width, _ = finite_quantile(abs(possible.Sales - possible.prediction) / scale, alpha)
    half_width = relative_width * np.maximum(out.prediction, SCALE_FLOOR)
    out["residual_lower"] = (out.prediction - half_width).clip(lower=0)
    out["residual_upper"] = out.prediction + half_width
    out["calibrated_lower"] = (out.raw_lower - adjustment).clip(lower=0)
    out["calibrated_upper"] = out.raw_upper + adjustment
    endpoints = [f"{method}_{side}" for method in METHODS for side in ("lower", "upper")]
    out.loc[out.Open.eq(0), endpoints] = 0.0
    if not np.isfinite(out[endpoints].to_numpy()).all():
        raise ValueError("Nonfinite interval predictions")
    info = {
        "population": "Possibly open including unknown Open and zero sales",
        "policy": "Frozen models, pooled scaled residual and widen-only repaired quantile bands",
        "nominal": 1 - alpha,
        "calibration_rows": len(possible),
        "calibration_closed": len(cal) - len(possible),
        "calibration_open_zero": int(possible.Sales.eq(0).sum()),
        "rank": rank,
        "adjustment": adjustment,
        "relative_width": relative_width,
        "scale_floor": SCALE_FLOOR,
        "calibration_crossings": int(cal.crossed.sum()),
        "evaluation_crossings": int(out.crossed.sum()),
        "min_group_size": min_group_size,
        "sparse_policy": "Suppress small week/type scores and consult pooled possibly_open instead",
    }
    return out, _diagnostics(out, alpha, min_group_size), info
