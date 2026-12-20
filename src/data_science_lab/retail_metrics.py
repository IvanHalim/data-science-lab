"""Rescore issued country-day forecasts without access to transactions or estimators."""

import numpy as np
import pandas as pd

from .intervals import QUANTILES, finite_quantile, interval_metrics
from .metrics import score_predictions
from .protocol import DAY

KEY = ["forecast_origin", "Country", "horizon_day"]
REFERENCE = "seasonal_naive"
POPULATIONS = {"positive", "nonnegative"}


def _panel(rows, variant, outputs, horizon):
    identifiers = ["phase", *KEY, "target_date", "fit_cutoff", "model_id", variant]
    required = [*identifiers, "Sales", *outputs]
    if rows.empty or set(required) - set(rows):
        raise ValueError(
            f"Missing {variant} forecasts or columns: {sorted(set(required) - set(rows))}"
        )
    data = rows[required].copy()
    for column in ("forecast_origin", "target_date", "fit_cutoff"):
        dates = pd.to_datetime(data[column])
        if dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
            raise ValueError("Require naive calendar dates")
        data[column] = dates
    if data.isna().any().any() or data.duplicated([variant, *KEY]).any():
        raise ValueError(f"Missing values or duplicate {variant} forecast keys")
    for column in ("Country", "model_id", variant):
        if data[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Empty {column}")
    data[["Sales", *outputs]] = data[["Sales", *outputs]].astype(float)
    values = data[["Sales", *outputs]].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Require finite nonnegative outcomes and forecasts")
    leads = data.horizon_day
    if (
        not (leads.between(1, horizon) & leads.mod(1).eq(0)).all()
        or not (data.target_date - data.forecast_origin).dt.days.eq(leads).all()
        or data.fit_cutoff.gt(data.forecast_origin).any()
    ):
        raise ValueError("Inconsistent lead, target date or fit cutoff")
    if (
        data.groupby([variant, "forecast_origin"])[["model_id", "fit_cutoff"]]
        .nunique()
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Require one model identity and fit cutoff per issuance")
    return data.sort_values([variant, *KEY]).reset_index(drop=True)


def _check_alignment(points, bands, cfg):
    # Non-overlap plus uniqueness and a rectangular size check preclude a shared
    # omission (e.g. every recipe skipping the same difficult day).
    h = cfg.horizon_days
    countries = set(points.Country)
    recipes = set(points.recipe)
    if REFERENCE not in recipes or set(bands.population) != POPULATIONS:
        raise ValueError("Require seasonal_naive and both quantile fitting populations")
    last = points.forecast_origin.max()
    calibration = last - h * DAY
    development = {calibration - i * h * DAY for i in range(1, cfg.outer_folds + 1)}
    for frame, count, roles in (
        (points, len(recipes), {"development": development, "final": {last}}),
        (bands, len(POPULATIONS), {"calibration": {calibration}, "final": {last}}),
    ):
        if set(frame.phase) != set(roles) or set(frame.Country) != countries:
            raise ValueError("Mismatched phases or country cohort")
        for phase, origins in roles.items():
            block = frame[frame.phase == phase]
            expected = len(origins) * len(countries) * h * count
            if set(block.forecast_origin) != origins or len(block) != expected:
                raise ValueError(f"Expected complete matched {phase} forecast keys")
    actuals = pd.concat([f[[*KEY, "Sales"]] for f in (points, bands)])
    if actuals.groupby(KEY).Sales.nunique().ne(1).any():
        raise ValueError("Mismatched outcomes on paired forecast keys")
    if (
        not bands.fit_cutoff.eq(calibration).all()
        or bands.groupby("population").model_id.nunique().ne(1).any()
        or bands.model_id.nunique() != len(POPULATIONS)
    ):
        raise ValueError(
            "Require a distinct frozen fit per population across calibration and final"
        )


def _slices(rows):
    for dimension, key in (
        ("Country", rows.Country),
        ("horizon_week", (rows.horizon_day.astype(int) - 1) // 7 + 1),
    ):
        for group, subset in rows.groupby(key):
            yield dimension, str(group), subset
    yield "outcome", "zero", rows[rows.Sales == 0]
    yield "outcome", "positive", rows[rows.Sales > 0]


def _counts(rows):
    n_zero = int(rows.Sales.eq(0).sum())
    return dict(n_rows=len(rows), n_positive=len(rows) - n_zero, n_zero=n_zero)


def _point_score(rows, sparse=False):
    record = dict(**_counts(rows), actual_sum=rows.Sales.sum())
    if sparse:
        scores = ("rmspe", "mae", "rmse", "bias", "wape", "absolute_error_sum", "delta_mae")
        return {**record, **dict.fromkeys(scores, np.nan)}
    record.update(score_predictions(rows.Sales, rows.prediction))
    record.update(
        absolute_error_sum=rows.absolute_error.sum(),
        delta_mae=record["mae"] - rows.reference_error.mean(),
    )
    return record


def _concentration(rows, column, suffix):
    totals = rows.groupby("Country")[column].sum()
    total = totals.sum()
    largest = totals.idxmax() if total else None
    metric = "mae_without_largest_value" if suffix == "value" else "mae_without_largest"
    return {
        f"largest_{suffix}_country": largest,
        f"largest_{suffix}_share": totals.max() / total if total else np.nan,
        metric: rows.loc[rows.Country != largest, "absolute_error"].mean() if total else np.nan,
    }


def _point_tables(points, minimum):
    reference = points[points.recipe == REFERENCE].set_index(KEY).absolute_error
    points = points.join(reference.rename("reference_error"), on=KEY, validate="many_to_one")
    pooled, scores, slices = [], [], []
    for (phase, recipe), rows in points.groupby(["phase", "recipe"]):
        identity = dict(phase=phase, recipe=recipe)
        by_origin = rows.groupby("forecast_origin")
        pooled.append(
            dict(
                **identity,
                **_point_score(rows),
                origins=by_origin.ngroups,
                **_concentration(rows, "absolute_error", "error"),
                **_concentration(rows, "Sales", "value"),
            )
        )
        for origin, block in by_origin:
            scores.append(
                dict(
                    **identity,
                    forecast_origin=origin,
                    fit_cutoff=block.fit_cutoff.iloc[0],
                    model_id=block.model_id.iloc[0],
                    **_point_score(block),
                )
            )
        total = rows.absolute_error.sum()
        for dimension, group, subset in _slices(rows):
            sparse = len(subset) < minimum
            slices.append(
                dict(
                    **identity,
                    dimension=dimension,
                    group=group,
                    status="sparse" if sparse else "ok",
                    **_point_score(subset, sparse),
                    error_share=subset.absolute_error.sum() / total
                    if total and not sparse
                    else np.nan,
                )
            )
    return dict(
        pooled=pd.DataFrame(pooled), scores=pd.DataFrame(scores), slices=pd.DataFrame(slices)
    )


def _draw_blocks(days, length, seed, replicates=500):
    """Sample complete, non-wrapping blocks of adjacent dates. Trim the last block."""
    starts = np.random.default_rng(seed).integers(
        0, days - length + 1, size=(replicates, (days + length - 1) // length)
    )
    return (starts[:, :, None] + np.arange(length)).reshape(replicates, -1)[:, :days]


def _paired(dev, seed, extra=()):
    # A complete panel with equal row weights lets us average over all countries
    # *before* sampling dates. One draw then applies to every recipe and country.
    daily = dev.groupby(["target_date", "recipe"]).absolute_error.mean().unstack()
    origins = dev.forecast_origin.nunique()
    comparisons = [(recipe, REFERENCE) for recipe in daily if recipe != REFERENCE]
    if {"ridge_nonnegative", "ridge_positive"}.issubset(daily):
        comparisons.append(("ridge_nonnegative", "ridge_positive"))
    records = []
    comparisons.extend(extra)
    for length in (7, 14, 28):
        sparse = origins < 2 or len(daily) < 2 * length
        draws = None if sparse else _draw_blocks(len(daily), length, seed)
        for recipe, reference in comparisons:
            delta = (daily[recipe] - daily[reference]).to_numpy()
            quantiles = (
                (np.nan,) * 3
                if sparse
                else np.quantile(delta[draws].mean(axis=1), [0.05, 0.5, 0.95])
            )
            records.append(
                dict(
                    recipe=recipe,
                    reference=reference,
                    block_days=length,
                    origins=origins,
                    dates=len(daily),
                    replicates=0 if sparse else len(draws),
                    status="sparse" if sparse else "ok",
                    delta_mae=delta.mean(),
                    p05=quantiles[0],
                    p50=quantiles[1],
                    p95=quantiles[2],
                )
            )
    return pd.DataFrame(records)


def _interval_tables(bands, cfg):
    values = bands[QUANTILES].to_numpy(dtype=float)
    bands["crossed"] = (np.diff(values, axis=1) < 0).any(axis=1)
    bands[["raw_lower", "repaired_median", "raw_upper"]] = np.sort(values, axis=1)
    bounds, diagnostics, corrections = [], [], []
    for population, rows in bands.groupby("population"):
        cal = rows[rows.phase == "calibration"]
        final = rows[rows.phase == "final"].copy()
        misses = np.maximum(cal.raw_lower - cal.Sales, cal.Sales - cal.raw_upper)
        adjustment, rank = finite_quantile(np.maximum(misses, 0), cfg.alpha)
        final["calibrated_lower"] = (final.raw_lower - adjustment).clip(lower=0)
        final["calibrated_upper"] = final.raw_upper + adjustment
        bounds.append(final)
        corrections.append(
            dict(
                population=population,
                model_id=cal.model_id.iloc[0],
                fit_cutoff=cal.fit_cutoff.iloc[0],
                calibration_origin=cal.forecast_origin.iloc[0],
                final_origin=final.forecast_origin.iloc[0],
                nominal=1 - cfg.alpha,
                calibration_rows=len(cal),
                calibration_zero=cal.Sales.eq(0).sum(),
                rank=rank,
                adjustment=adjustment,
                calibration_crossings=cal.crossed.sum(),
                evaluation_crossings=final.crossed.sum(),
            )
        )
        for dimension, group, subset in [("population", "all", final), *_slices(final)]:
            sparse = dimension != "population" and len(subset) < cfg.min_group_size
            for method in ("raw", "calibrated"):
                row = dict(
                    population=population,
                    method=method,
                    dimension=dimension,
                    group=group,
                    **_counts(subset),
                    status="sparse" if sparse else "ok",
                    nominal=1 - cfg.alpha,
                    crossings=subset.crossed.sum(),
                )
                if not sparse:
                    row.update(
                        interval_metrics(
                            subset.Sales,
                            subset[f"{method}_lower"],
                            subset[f"{method}_upper"],
                            cfg.alpha,
                            subset.repaired_median,
                        )
                    )
                diagnostics.append(row)
    return dict(
        bounds=pd.concat(bounds, ignore_index=True),
        interval_metrics=pd.DataFrame(diagnostics),
        corrections=pd.DataFrame(corrections),
    )


def retail_scores(predictions, quantiles, cfg):
    """Validate the complete paired calendar, then score issued and calibrated forecasts."""
    points = _panel(predictions, "recipe", ["prediction"], cfg.horizon_days)
    bands = _panel(quantiles, "population", QUANTILES, cfg.horizon_days)
    _check_alignment(points, bands, cfg)
    points["absolute_error"] = (points.prediction - points.Sales).abs()
    tables = _point_tables(points, cfg.min_group_size)
    tables["paired"] = _paired(points[points.phase == "development"], cfg.seed)
    tables.update(_interval_tables(bands, cfg))
    return tables
