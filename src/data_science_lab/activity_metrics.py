"""Replay the two-part forecast and compare frozen pooled and country corrections."""

import numpy as np
import pandas as pd

from .assessment import fingerprint
from .intervals import QUANTILES, finite_quantile, interval_metrics
from .metrics import score_predictions
from .mixture import mixture_quantile
from .protocol import DAY
from .retail_metrics import KEY, _counts, _panel, _slices
from .retail_study import _id

PARAMETERS = ["p_active", "log_location", "log_scale", "positive_median"]
METHODS = ("raw", "pooled", "country")


def country_corrections(calibration, countries, alpha, min_dates=30):
    """Widen repaired intervals from one fit. Select the route using only country.

    Calibration requires Country, target_date, Sales, raw_lower and raw_upper.
    The pooled rank must exist. A local rank also needs enough distinct dates.
    The support columns describe the source of the *applied* correction.
    """
    if type(min_dates) is not int or min_dates < 1:
        raise ValueError("min_dates must be a positive integer")
    cal = calibration.copy()
    dates = pd.to_datetime(cal.target_date)
    if dates.dt.tz is not None or dates.isna().any() or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Require complete calendar dates")
    cal["target_date"] = dates
    if cal.Country.isna().any() or cal.duplicated(["Country", "target_date"]).any():
        raise ValueError("Missing country or duplicate country-date calibration keys")
    y, lo, hi = cal[["Sales", "raw_lower", "raw_upper"]].to_numpy(dtype=float).T
    if not np.isfinite([y, lo, hi]).all() or (y < 0).any() or (lo < 0).any() or (hi < lo).any():
        raise ValueError("Expected nonnegative observations and ordered finite bounds")
    cal["miss"] = np.maximum(0, np.maximum(lo - y, y - hi))
    pooled = finite_quantile(cal.miss, alpha)

    def record(country, group, method):
        count = group.target_date.nunique()
        reason, result = "ok", pooled
        if method == "country" and count < min_dates:
            reason = "missing_country" if group.empty else "min_dates"
        elif method == "country":
            # Values and alpha have already passed the pooled check. The local
            # order statistic can still be unavailable, e.g. n=8 at 90%.
            try:
                result = finite_quantile(group.miss, alpha)
            except ValueError:
                reason = "finite_rank"
        fallback = reason != "ok"
        support = cal if fallback else group
        adjustment, rank = result
        dates = support.target_date.drop_duplicates().sort_values().dt.strftime("%Y-%m-%d")
        return dict(
            method=method,
            Country=country,
            nominal=1 - alpha,
            min_dates=min_dates,
            group_rows=len(group),
            group_dates=count,
            calibration_rows=len(support),
            calibration_dates=len(dates),
            dates="|".join(dates),
            rank=rank,
            adjustment=adjustment,
            fallback=fallback,
            reason=reason,
            calibration_crossings=support.crossed.sum() if "crossed" in support else np.nan,
        )

    rows = [record("all", cal, "pooled")]
    for country in sorted(set(countries)):
        rows.append(record(country, cal[cal.Country == country], "country"))
    return pd.DataFrame(rows)


def _check_mixture(frame, alpha):
    """Verify every stored mixture quantile from the probability and positive law."""
    p, mu, sigma, median = frame[PARAMETERS].to_numpy(dtype=float).T
    if not np.isfinite([p, mu, sigma]).all() or (p < 0).any() or (p > 1).any() or (sigma < 0).any():
        raise ValueError("Invalid activity probability or positive distribution parameters")
    missing = np.isnan(median)
    if missing.any() and not ((p == 0) & (mu == 0) & (sigma == 0))[missing].all():
        raise ValueError("Missing positive median outside all-zero training fallback")
    observed = median[~missing]
    if (
        not np.isfinite(observed).all()
        or (observed <= 0).any()
        or not np.allclose(observed, np.exp(mu[~missing]), rtol=1e-10, atol=0)
    ):
        raise ValueError("Inconsistent conditional positive median")
    for name, level in zip(QUANTILES, [alpha / 2, 0.5, 1 - alpha / 2], strict=True):
        expected = mixture_quantile(level, p, mu, sigma)
        if not np.allclose(frame[name], expected, rtol=1e-10, atol=0):
            raise ValueError(f"Mixture parameters do not reproduce {name}")


def _validate(distributions, cfg):
    data = _panel(distributions, "distribution", QUANTILES, cfg.horizon_days)
    if set(data.distribution) != {"positive", "nonnegative", "mixture"}:
        raise ValueError("Require both quantile controls and the mixture")
    if set(data.phase) not in (
        {"calibration", "development"},
        {"calibration", "exposed"},
        {"calibration", "external"},
    ):
        raise ValueError("Require one calibration and one evaluation block")
    cal = data[data.phase == "calibration"]
    test = data[data.phase != "calibration"]
    origin = cal.forecast_origin.iloc[0]
    if (
        not cal.forecast_origin.eq(origin).all()
        or not test.forecast_origin.eq(origin + cfg.horizon_days * DAY).all()
        or not data.fit_cutoff.eq(origin).all()
        or data.groupby("distribution").model_id.nunique().ne(1).any()
        or data.model_id.nunique() != 3
    ):
        raise ValueError(
            "Require distinct frozen fits and consecutive calibration and evaluation blocks"
        )
    # All distributions use identical keys in each block. Sparse calibration history
    # can trigger fallback. The evaluation grid must be complete for each country.
    by_key = data.groupby(KEY)
    if (
        not by_key.size().eq(3).all()
        or not by_key.Sales.nunique().eq(1).all()
        or len(test) != 3 * test.Country.nunique() * cfg.horizon_days
    ):
        raise ValueError("Mismatched distribution keys, outcomes or incomplete evaluation grid")
    if set(PARAMETERS) - set(distributions):
        raise ValueError("Missing mixture component parameters")
    keys = ["distribution", *KEY]
    components = distributions[[*keys, *PARAMETERS]].copy()
    components["forecast_origin"] = pd.to_datetime(components.forecast_origin)
    components[PARAMETERS] = components[PARAMETERS].astype(float)
    data = data.merge(components, on=keys, validate="one_to_one")
    _check_mixture(data[data.distribution == "mixture"], cfg.alpha)
    q = data[QUANTILES].to_numpy(dtype=float)
    data["crossed"] = (np.diff(q, axis=1) < 0).any(axis=1)
    data[["raw_lower", "repaired_median", "raw_upper"]] = np.sort(q, axis=1)
    return data


def _bounds(rows, cfg, min_dates):
    cal = rows[rows.phase == "calibration"]
    test = rows[rows.phase != "calibration"].copy()
    adjustments = country_corrections(cal, test.Country.unique(), cfg.alpha, min_dates).assign(
        distribution=cal.distribution.iloc[0],
        model_id=cal.model_id.iloc[0],
        fit_cutoff=cal.fit_cutoff.iloc[0],
        calibration_origin=cal.forecast_origin.iloc[0],
        evaluation_origin=test.forecast_origin.iloc[0],
    )
    identity = fingerprint(cal[[*KEY, "Sales", "raw_lower", "raw_upper"]])
    adjustments["calibration_id"] = [
        _id(r.model_id, identity, cfg.alpha, min_dates, r.method, r.Country)[:24]
        for r in adjustments.itertuples()
    ]
    local = adjustments[adjustments.method == "country"].set_index("Country")
    test["country_calibration_id"] = test.Country.map(local.calibration_id)
    test["pooled_calibration_id"] = adjustments.loc[
        adjustments.method == "pooled", "calibration_id"
    ].item()
    test["pooled_adjustment"] = adjustments.loc[adjustments.method == "pooled", "adjustment"].item()
    test["country_adjustment"] = test.Country.map(local.adjustment)
    test["fallback"] = test.Country.map(local.fallback)
    for method in ("pooled", "country"):
        delta = test[f"{method}_adjustment"]
        test[f"{method}_lower"] = (test.raw_lower - delta).clip(lower=0)
        test[f"{method}_upper"] = test.raw_upper + delta
    return test, adjustments


def _intervals(rows, cfg):
    for dimension, group, subset in [("population", "all", rows), *_slices(rows)]:
        sparse = len(subset) < cfg.min_group_size
        for method in METHODS:
            lower, upper = subset[f"{method}_lower"], subset[f"{method}_upper"]
            result = dict(
                distribution=rows.distribution.iloc[0],
                method=method,
                dimension=dimension,
                group=group,
                **_counts(subset),
                status="sparse" if sparse else "ok",
                nominal=1 - cfg.alpha,
                crossings=subset.crossed.sum(),
                repairs=subset.crossed.sum(),
                fallback_rows=subset.fallback.sum() if method == "country" else 0,
                lower_misses=subset.Sales.lt(lower).sum(),
                upper_misses=subset.Sales.gt(upper).sum(),
            )
            if not sparse:
                result.update(
                    interval_metrics(subset.Sales, lower, upper, cfg.alpha, subset.repaired_median)
                )
            else:
                result.update(
                    coverage=np.nan,
                    width=np.nan,
                    interval_score=np.nan,
                    pinball_low=np.nan,
                    pinball_median=np.nan,
                    pinball_high=np.nan,
                )
            yield result


def _activity(rows, minimum):
    result = dict(
        **_counts(rows), status="sparse", observed_rate=np.nan, mean_p_active=np.nan, brier=np.nan
    )
    if len(rows) >= minimum:
        active = rows.Sales.gt(0).astype(float)
        result.update(
            status="ok",
            observed_rate=active.mean(),
            mean_p_active=rows.p_active.mean(),
            brier=((rows.p_active - active) ** 2).mean(),
        )
    return result


def _components(rows, minimum):
    components, reliability = [], []
    for dimension, group, subset in [("population", "all", rows), *_slices(rows)]:
        if dimension == "outcome":
            continue
        key = dict(dimension=dimension, group=group)
        positive = subset[subset.Sales > 0]
        result = dict(**key, **_activity(subset, minimum), positive_status="sparse")
        values = {}
        if len(positive) >= minimum:
            if positive.positive_median.isna().any():
                result["positive_status"] = "unavailable"
            else:
                result["positive_status"] = "ok"
                values = score_predictions(positive.Sales, positive.positive_median)
        for metric in ("mae", "bias", "rmse", "wape"):
            result[f"positive_{metric}"] = values.get(metric, np.nan)
        components.append(result)
        # Left-closed bins, with p = 1 assigned to the last bin. Preserve empty bins.
        bins = np.searchsorted([0.2, 0.4, 0.6, 0.8], subset.p_active, side="right")
        for i in range(5):
            reliability.append(
                dict(
                    **key,
                    bin_lower=i / 5,
                    bin_upper=(i + 1) / 5,
                    **_activity(subset[bins == i], minimum),
                )
            )
    return pd.DataFrame(components), pd.DataFrame(reliability)


def activity_scores(distributions, cfg, min_dates=30):
    """Score one frozen calibration and evaluation pair, with no refitting."""
    data = _validate(distributions, cfg)
    bounds, corrections, metrics = [], [], []
    for _, rows in data.groupby("distribution"):
        test, adjustments = _bounds(rows, cfg, min_dates)
        bounds.append(test)
        corrections.append(adjustments)
        metrics.extend(_intervals(test, cfg))
    forecast = pd.concat(bounds, ignore_index=True)
    components, reliability = _components(
        forecast[forecast.distribution == "mixture"], cfg.min_group_size
    )
    return dict(
        bounds=forecast,
        corrections=pd.concat(corrections, ignore_index=True),
        interval_metrics=pd.DataFrame(metrics),
        components=components,
        reliability=reliability,
    )
