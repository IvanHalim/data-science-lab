"""Calendar-aligned history features that remain available for the whole horizon."""

import math

import numpy as np
import pandas as pd

CATEGORICAL = ["Store", "StoreType", "Assortment", "StateHoliday"]
HISTORY_COLUMNS = [
    "sales_lag",
    "sales_lag_plus_7",
    "sales_lag_plus_14",
    "sales_mean_7",
    "sales_mean_28",
    "sales_std_28",
    "sales_count_28",
]
FORBIDDEN = {"Sales", "Customers", "Id", "Date"}


def safe_lag_days(horizon_days):
    if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer")
    return int(math.ceil(horizon_days / 7) * 7)


def calendar_features(date):
    """Shared calendar features computed solely from target dates."""
    x = pd.DataFrame(index=date.index)
    x["DayOfWeek"] = date.dt.dayofweek + 1
    x["Month"] = date.dt.month
    x["DayOfMonth"] = date.dt.day
    x["WeekOfYear"] = date.dt.isocalendar().week.astype(float)
    x["TimeYears"] = (date - pd.Timestamp("2013-01-01")).dt.days / 365.25
    x["YearSin"] = np.sin(2 * np.pi * date.dt.dayofyear / 365.25)
    x["YearCos"] = np.cos(2 * np.pi * date.dt.dayofyear / 365.25)
    x["WeekSin"] = np.sin(2 * np.pi * date.dt.dayofweek / 7)
    x["WeekCos"] = np.cos(2 * np.pi * date.dt.dayofweek / 7)
    x["MonthEnd"] = date.dt.is_month_end.astype(float)
    return x.astype(float)


def make_features(rows, history, horizon_days=42, include_history=True):
    """Return features in input row order, with a fresh RangeIndex.

    For date t, every target-derived source is <= t - safe_lag_days(horizon).
    History may include training labels after t; those labels are never used for t.
    Missing calendar dates remain NaN, rather than becoming zero or row-based lags.
    Sales/Customers columns in rows are deliberately ignored.
    """
    lag = safe_lag_days(horizon_days)
    r = rows.reset_index(drop=True)
    if r.empty:
        raise ValueError("Cannot build features for empty rows")
    date = pd.to_datetime(r.Date)
    x = pd.DataFrame(index=r.index)
    for col in CATEGORICAL:
        x[col] = r[col].astype("string").fillna("unknown").astype(str)
    for col in ["Promo", "SchoolHoliday", "Promo2"]:
        x[col] = pd.to_numeric(r[col], errors="raise").astype(float)
    x["Open"] = r.Open.fillna(1).astype(float)
    x["OpenMissing"] = r.Open.isna().astype(float)
    x = pd.concat([x, calendar_features(date)], axis=1)
    x["LogCompetitionDistance"] = np.log1p(r.CompetitionDistance)
    comp_date = pd.to_datetime(
        {"year": r.CompetitionOpenSinceYear, "month": r.CompetitionOpenSinceMonth, "day": 1},
        errors="coerce",
    )
    comp_age = (date - comp_date).dt.days / 30.4375
    x["CompetitionAgeMonths"] = comp_age.clip(lower=0)
    x["CompetitionHasOpened"] = (comp_age >= 0).astype(float)
    x["CompetitionDateMissing"] = comp_date.isna().astype(float)
    promo_start = pd.to_datetime(
        r.Promo2SinceYear.astype("Int64").astype(str)
        + "-W"
        + r.Promo2SinceWeek.astype("Int64").astype(str).str.zfill(2)
        + "-1",
        format="%G-W%V-%u",
        errors="coerce",
    )
    promo_age = (date - promo_start).dt.days / 7
    x["Promo2AgeWeeks"] = promo_age.clip(lower=0)
    month = date.dt.strftime("%b").replace({"Sep": "Sept"})
    intervals = r.PromoInterval.fillna("").astype(str)
    month_active = np.array(
        [
            m in value.split(",") or (m == "Sept" and "Sep" in value.split(","))
            for m, value in zip(month, intervals)
        ],
        dtype=float,
    )
    x["Promo2ActiveMonth"] = month_active * (promo_age >= 0).astype(float) * r.Promo2
    if include_history:
        if history.empty or "Sales" not in history:
            raise ValueError("Historical features require nonempty labeled history")
        if history.duplicated(["Store", "Date"]).any():
            raise ValueError("History has duplicate Store/Date keys")
        days = pd.date_range(
            min(history.Date.min(), date.min()), max(history.Date.max(), date.max())
        )
        stores = pd.Index(sorted(set(history.Store) | set(r.Store)))
        sales = history.pivot(index="Date", columns="Store", values="Sales").reindex(
            index=days, columns=stores
        )
        row_idx, col_idx = days.get_indexer(date), stores.get_indexer(r.Store)
        shifted = sales.shift(lag)
        matrices = {
            "sales_lag": shifted,
            "sales_lag_plus_7": sales.shift(lag + 7),
            "sales_lag_plus_14": sales.shift(lag + 14),
            "sales_mean_7": shifted.rolling(7, min_periods=1).mean(),
            "sales_mean_28": shifted.rolling(28, min_periods=1).mean(),
            "sales_std_28": shifted.rolling(28, min_periods=2).std(),
            "sales_count_28": shifted.rolling(28, min_periods=1).count(),
        }
        for name, matrix in matrices.items():
            x[name] = matrix.to_numpy()[row_idx, col_idx]
    if FORBIDDEN & set(x):
        raise AssertionError("An unavailable-at-forecast-time feature entered the design matrix")
    numeric = x.columns.difference(CATEGORICAL)
    x[numeric] = x[numeric].astype(float)
    if np.isinf(x[numeric].to_numpy()).any():
        raise ValueError("Features contain infinity")
    return x
