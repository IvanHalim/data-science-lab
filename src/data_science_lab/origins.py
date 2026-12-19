"""Pooled direct forecasts. Dates govern both history lookup and label eligibility."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .features import FORBIDDEN, calendar_features, make_features, safe_lag_days
from .models import make_pipeline

KEY = ["Store", "forecast_origin", "horizon_day"]
_WINDOWS = (7, 14, 28)
_COLUMNS = {
    "calendar": (
        "DayOfWeek",
        "Month",
        "DayOfMonth",
        "WeekOfYear",
        "TimeYears",
        "YearSin",
        "YearCos",
        "WeekSin",
        "WeekCos",
        "MonthEnd",
        "StateHoliday",
        "SchoolHoliday",
        "horizon_day",
    ),
    "plans": ("Open", "OpenMissing", "Promo", "Promo2", "Promo2AgeWeeks", "Promo2ActiveMonth"),
    "store": (
        "Store",
        "StoreType",
        "Assortment",
        "LogCompetitionDistance",
        "CompetitionAgeMonths",
        "CompetitionHasOpened",
        "CompetitionDateMissing",
    ),
    "history": (
        "sales_lag",
        "sales_lag_plus_7",
        "sales_lag_plus_14",
        "sales_missing",
        "sales_age",
        *(f"sales_{stat}_{w}" for w in _WINDOWS for stat in ("mean", "std", "count")),
    ),
}
_INTERACTIONS = {
    "horizon_weekend": {"calendar"},
    "horizon_promo": {"calendar", "plans"},
    "horizon_level": {"calendar", "history"},
    "promo_level": {"plans", "history"},
}
GROUPS = (*_COLUMNS, "interactions")


def _check_examples(examples, horizon_days):
    safe_lag_days(horizon_days)  # Validate H independently of the chosen strategy.
    if examples.empty or examples[KEY].isna().any().any() or examples.duplicated(KEY).any():
        raise ValueError("Require nonempty, unique, complete forecast keys")
    target = examples.target_date
    if (
        not examples.horizon_day.between(1, horizon_days).all()
        or not target.equals(examples.Date)
        or not target.eq(target.dt.normalize()).all()
        or not examples.forecast_origin.eq(examples.forecast_origin.dt.normalize()).all()
        or not (target - examples.forecast_origin).dt.days.eq(examples.horizon_day).all()
    ):
        raise ValueError("Require Date = target_date = forecast_origin + horizon_day in 1..H")


def make_future(rows, origin, horizon_days):
    """Attach one issue date to every supplied target. Keep input order and evaluation labels."""
    examples = rows.reset_index(drop=True).copy()
    examples["Date"] = pd.to_datetime(examples.Date)
    examples["target_date"] = examples.Date
    examples["forecast_origin"] = pd.Timestamp(origin)
    examples["horizon_day"] = (examples.Date - examples.forecast_origin).dt.days
    _check_examples(examples, horizon_days)
    return examples


def make_training(
    frame,
    cutoff,
    *,
    horizon_days,
    stride,
    max_origins,
    max_training_rows,
    seed,
    population="positive",
):
    """Sample *positions* in a virtual concatenation of label windows before expanding rows."""
    for name, value in (
        ("horizon_days", horizon_days),
        ("stride", stride),
        ("max_origins", max_origins),
        ("max_training_rows", max_training_rows),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    cutoff = pd.Timestamp(cutoff)
    if pd.isna(cutoff) or cutoff != cutoff.normalize() or cutoff.tz is not None:
        raise ValueError("cutoff must be a timezone-naive calendar date")

    # A historical origin can be earlier than c yet have some labels after c.
    # Truncate the label table itself, before filtering, sampling or preprocessing.
    eligible_dates = frame.Date <= cutoff
    observed = frame.loc[eligible_dates, ["Date", "Store", "Sales", "Open"]]
    observed.index = np.flatnonzero(eligible_dates)
    if observed.empty or (cutoff - observed.Date.min()).days < horizon_days:
        raise ValueError("Insufficient history for a training origin and horizon")
    if observed.duplicated(["Date", "Store"]).any():
        raise ValueError("Duplicate Store/Date in training history")
    if population not in ("positive", "nonnegative"):
        raise ValueError("population must be positive or nonnegative")
    valid = observed.Sales.gt(0) if population == "positive" else observed.Sales.ge(0)
    eligible = valid & observed.Open.fillna(1).ne(0)
    labels = observed.loc[eligible].sort_values(["Date", "Store"])
    # Anchor at c - H. Take the last grid point strictly before c, including
    # partial windows when stride < H, and work backwards from there.
    latest = cutoff - pd.Timedelta(days=1 + (horizon_days - 1) % stride)
    count = min(max_origins, 1 + (latest - observed.Date.min()).days // stride)
    origins = pd.date_range(end=latest, periods=count, freq=f"{stride}D")
    dates = pd.DatetimeIndex(labels.Date)
    left = dates.searchsorted(origins, side="right")
    right = dates.searchsorted(origins + pd.Timedelta(days=horizon_days), side="right")
    ends = (right - left).cumsum()
    total = int(ends[-1])
    if not total:
        raise ValueError(f"No eligible {population} labels in selected training windows")
    # Windows are sorted by start and end. Count overlapping labels only once.
    distinct = int((right - np.maximum(left, np.r_[0, right[:-1]])).sum())
    if total > max_training_rows:
        rng = np.random.default_rng(seed)
        positions = np.sort(rng.choice(total, size=max_training_rows, replace=False))
    else:
        positions = np.arange(total)
    block = np.searchsorted(ends, positions, side="right")
    label_indices = right[block] - (ends[block] - positions)
    # Positional indexing also handles an input with a nonunique pandas row index.
    examples = frame.iloc[labels.index.take(label_indices)].reset_index(drop=True)
    examples["forecast_origin"] = origins.take(block)
    examples["target_date"] = examples.Date
    examples["horizon_day"] = (examples.Date - examples.forecast_origin).dt.days
    _check_examples(examples, horizon_days)

    horizon_counts = examples.horizon_day.value_counts()
    stats = {
        "origins": [str(o.date()) for o in origins],
        "fitted_origins": [str(o.date()) for o in examples.forecast_origin.unique()],
        "population": population,
        "fitted_zeros": int(examples.Sales.eq(0).sum()),
        "eligible_labels": distinct,
        "generated_examples": total,
        "fitted_examples": len(examples),
        "fitted_labels": int(np.unique(label_indices).size),
        "store_count": int(examples.Store.nunique()),
        "horizon_distribution": {
            str(h): int(horizon_counts.get(h, 0)) for h in range(1, horizon_days + 1)
        },
        "sampling_policy": (
            "Uniform without replacement over eligible forecast keys when capped. "
            "Each key gets unit base weight, including repeated target labels."
        ),
    }
    return examples, stats


def _history(rows, history, endpoint):
    """Gather exactly [endpoint - 27, endpoint] on a store × calendar-day panel."""
    days = pd.date_range(endpoint.min() - pd.Timedelta(days=27), endpoint.max())
    stores = pd.Index(rows.Store.unique())
    source = history.loc[
        history.Date.between(days[0], days[-1]) & history.Store.isin(stores),
        ["Store", "Date", "Sales"],
    ]
    panel = source.pivot(index="Date", columns="Store", values="Sales")
    panel = panel.reindex(index=days, columns=stores).to_numpy(dtype=float)
    # The strided array is a view. Only requested endpoints materialize 28 values per key.
    windows = np.lib.stride_tricks.sliding_window_view(panel, 28, axis=0)
    values = windows[days.get_indexer(endpoint) - 27, stores.get_indexer(rows.Store)]
    present = ~np.isnan(values)
    features = {
        "sales_lag": values[:, -1],
        "sales_lag_plus_7": values[:, -8],
        "sales_lag_plus_14": values[:, -15],
        "sales_missing": (~present[:, -1]).astype(float),
        "sales_age": np.where(present.any(axis=1), present[:, ::-1].argmax(axis=1), np.nan),
    }
    for width in _WINDOWS:
        trailing = pd.DataFrame(values[:, -width:])
        features[f"sales_mean_{width}"] = trailing.mean(axis=1)
        features[f"sales_std_{width}"] = trailing.std(axis=1)
        features[f"sales_count_{width}"] = trailing.count(axis=1)
    return pd.DataFrame(features, dtype=float)


def select_groups(X, groups):
    """An interaction disappears with any of its parents, even in drop-one ablations."""
    groups = tuple(groups)
    if not groups or len(set(groups)) != len(groups) or set(groups) - set(GROUPS):
        raise ValueError(f"Use distinct feature groups from {GROUPS}")
    columns = [col for group, cols in _COLUMNS.items() if group in groups for col in cols]
    if "interactions" in groups:
        columns.extend(k for k, parents in _INTERACTIONS.items() if parents.issubset(groups))
    if not columns or set(columns) - set(X):
        raise ValueError("Requested groups have no available columns or missing dependencies")
    return X.loc[:, columns]


def design(examples, history, horizon_days, strategy="direct", groups=GROUPS):
    """Construct an explicit allowlist of forecast-time inputs. Ignore Sales, Id and Customers."""
    rows = examples.reset_index(drop=True)
    _check_examples(rows, horizon_days)
    if strategy == "direct":
        endpoint = rows.forecast_origin
    elif strategy == "fixed":
        endpoint = rows.target_date - pd.Timedelta(days=safe_lag_days(horizon_days))
    else:
        raise ValueError("strategy must be direct or fixed")
    x = make_features(rows, history, horizon_days, include_history=False)
    x["horizon_day"] = rows.horizon_day.astype(float)
    x = pd.concat([x, _history(rows, history, endpoint)], axis=1)
    x["horizon_weekend"] = x.horizon_day * x.DayOfWeek.ge(6)
    x["horizon_promo"] = x.horizon_day * x.Promo
    x["horizon_level"] = x.horizon_day * x.sales_mean_28
    x["promo_level"] = x.Promo * x.sales_mean_28
    return select_groups(x, groups)


def retail_design(examples, history, horizon_days, *, include_history=True):
    """UCI has a calendar and a country ID. Ignore every operational or invoice field."""
    rows = examples.reset_index(drop=True)
    _check_examples(rows, horizon_days)
    if rows.Country.isna().any() or not rows.Country.eq(rows.Store).all():
        raise ValueError("Country must match the internal series key")
    x = calendar_features(rows.target_date)
    x["Country"] = rows.Country.astype(str)
    x["horizon_day"] = rows.horizon_day.astype(float)
    if include_history:
        x = pd.concat([x, _history(rows, history, rows.forecast_origin)], axis=1)
    return x


def _positive_values(y):
    values = np.asarray(y, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Require a nonempty vector of finite positive sales")
    return values


def relative_weights(y):
    """Inverse squared sales, divided by their sample mean. No caps or target floors."""
    values = _positive_values(y)
    # Scaling first by the minimum avoids overflow for small positive targets.
    weights = (values.min() / values) ** 2
    if (weights == 0).any():
        raise ValueError("Target range too large for finite-precision relative weights")
    return weights / weights.mean()


@dataclass
class FittedModel:
    pipeline: Pipeline
    objective: str
    n_jobs: int

    def predict(self, X, open_status):
        closed = pd.Series(open_status).fillna(1).eq(0).to_numpy(dtype=bool)
        if len(closed) != len(X):
            raise ValueError("Opening status must align with forecast rows")
        with threadpool_limits(limits=self.n_jobs):
            result = self.pipeline.predict(X)
        if self.objective == "log":
            with np.errstate(over="raise", invalid="raise"):
                result = np.expm1(result)
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite prediction")
        return np.where(closed, 0.0, np.maximum(result, 0.0))


def fit_model(
    X,
    y,
    *,
    family="ridge",
    params=None,
    objective="log",
    seed=42,
    n_jobs=1,
    quantile=None,
    population="positive",
):
    """Positive-only by default. Relative weights require a strictly positive population."""
    if population == "positive":
        values = _positive_values(y)
    elif population == "nonnegative":
        if objective == "relative":
            raise ValueError("Relative weighting requires the positive population")
        values = np.asarray(y, dtype=float)
        if (
            values.ndim != 1
            or not values.size
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError("Require a nonempty vector of finite nonnegative sales")
    else:
        raise ValueError("population must be positive or nonnegative")
    if len(X) != len(values) or set(X) & (FORBIDDEN | {"target_date", "forecast_origin"}):
        raise ValueError("Misaligned fitting rows or forbidden feature")
    if type(n_jobs) is not int or n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer")
    if objective not in ("log", "sales", "relative"):
        raise ValueError("objective must be log, sales or relative")
    if quantile is not None and (objective != "sales" or not 0 < quantile < 1):
        raise ValueError("Quantiles require 0 < quantile < 1 and the sales scale")
    if family not in ("ridge", "hist_boosting"):
        raise ValueError("Study family must be ridge or hist_boosting")
    pipeline = make_pipeline(X, family, params or {}, seed, quantile=quantile)
    response = np.log1p(values) if objective == "log" else values
    fit_args = {"model__sample_weight": relative_weights(values)} if objective == "relative" else {}
    with threadpool_limits(limits=n_jobs):
        pipeline.fit(X, response, **fit_args)
    return FittedModel(pipeline, objective, n_jobs)
