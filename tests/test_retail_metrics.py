"""Hand-computable country forecasts. These fixtures are not empirical evidence."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from data_science_lab.protocol import DAY, StudyConfig
from data_science_lab.retail_metrics import _draw_blocks, retail_scores

CFG = StudyConfig(horizon_days=7, outer_folds=2, min_group_size=8)


def _fixture(cfg=CFG):
    origins = pd.date_range("2024-01-01", periods=cfg.outer_folds + 2, freq=cfg.horizon_days * DAY)
    cal, final = origins[-2:]
    points, bands = [], []
    for origin in origins:
        for horizon in range(1, cfg.horizon_days + 1):
            for country, sales in [("A", 0), ("B", 10)]:
                common = dict(
                    Country=country,
                    Sales=sales,
                    horizon_day=horizon,
                    forecast_origin=origin,
                    target_date=origin + horizon * DAY,
                )
                if origin != cal:
                    for recipe, pred in [
                        ("seasonal_naive", 0),
                        ("ridge_positive", 8),
                        ("ridge_nonnegative", max(2, sales)),
                    ]:
                        points.append(
                            dict(
                                **common,
                                phase="final" if origin == final else "development",
                                fit_cutoff=origin
                                if recipe == "seasonal_naive"
                                else min(origin, cal),
                                model_id=recipe,
                                recipe=recipe,
                                prediction=pred,
                            )
                        )
                if origin >= cal:
                    for pop, (low, mid, high) in [
                        ("positive", (8, 2, 5)),
                        ("nonnegative", (0, 4, 10)),
                    ]:
                        bands.append(
                            dict(
                                **common,
                                phase="final" if origin == final else "calibration",
                                fit_cutoff=cal,
                                model_id=pop,
                                population=pop,
                                q_low=low,
                                q_median=mid,
                                q_high=high,
                            )
                        )
    return pd.DataFrame(points), pd.DataFrame(bands)


def test_pooled_matches_issued_country_days_including_zeros_and_dominant_country():
    points, bands = _fixture()
    result = retail_scores(points, bands, CFG)
    pooled = result["pooled"].query("phase == 'development'").set_index("recipe")
    assert pooled.n_rows.eq(28).all() and pooled.n_zero.eq(14).all()
    assert pooled.actual_sum.eq(140).all()
    assert pooled.loc["ridge_nonnegative", "mae"] == 1
    assert pooled.loc["ridge_nonnegative", "delta_mae"] == -4
    assert pooled.loc["ridge_nonnegative", "wape"] == 0.2
    assert pooled.loc["ridge_positive", "largest_error_country"] == "A"
    assert pooled.loc["ridge_positive", "largest_error_share"] == 0.8
    assert pooled.loc["ridge_positive", "mae_without_largest"] == 2
    assert pooled.loc["ridge_positive", "mae_without_largest_value"] == 8
    assert pooled.largest_value_country.eq("B").all()
    assert result["scores"].n_rows.eq(14).all()
    slices = result["slices"]
    assert slices.loc[slices.group == "zero", "wape"].isna().all()
    assert slices.loc[slices.status == "sparse", "mae"].isna().all()
    replay = retail_scores(points.sample(frac=1, random_state=1), bands.iloc[::-1], CFG)
    for table in result:
        pd.testing.assert_frame_equal(result[table], replay[table])
    assert "absolute_error" not in points and "crossed" not in bands


def test_calibration_repair_counts_and_sparse_slices():
    points, bands = _fixture()
    result = retail_scores(points, bands, CFG)
    corrections = result["corrections"].set_index("population")
    # All 14 cases miss [2,8] by £2. The other population covers each outcome exactly.
    assert corrections["rank"].eq(14).all()
    assert corrections.calibration_zero.eq(7).all()
    assert corrections.adjustment.to_dict() == {"positive": 2, "nonnegative": 0}
    assert corrections.loc["positive", "calibration_crossings"] == 14
    raw = result["bounds"].query("population == 'positive'")
    assert raw.crossed.all() and raw.repaired_median.eq(5).all()
    assert raw.calibrated_lower.eq(0).all() and raw.calibrated_upper.eq(10).all()
    metrics = result["interval_metrics"].query("population == 'positive'")
    pooled = metrics.query("group == 'all'").set_index("method")
    assert pooled.loc["raw", "coverage"] == 0
    assert pooled.loc["raw", "interval_score"] == 46
    assert pooled.loc["calibrated", "interval_score"] == 10
    assert pooled.loc["calibrated", "coverage"] == 1
    sparse = metrics[metrics.dimension.isin(["outcome", "Country"])]
    assert sparse.n_rows.eq(7).all() and sparse.status.eq("sparse").all()
    assert sparse.coverage.isna().all()
    with pytest.raises(ValueError, match="Insufficient calibration"):
        retail_scores(points, bands, replace(CFG, alpha=0.01))


def test_calendar_block_sampling_pairs_simultaneous_errors_and_preserves_order():
    # Uniform draws of block starts [0,3,2] and [1,1,3], trimming the final day.
    np.testing.assert_array_equal(
        _draw_blocks(5, 2, seed=42, replicates=2), [[0, 1, 3, 4, 2], [1, 2, 1, 2, 3]]
    )
    cfg = replace(CFG, horizon_days=8)
    points, bands = _fixture(cfg)
    mask = (points.recipe == "ridge_positive") & (points.phase == "development")
    dev = points[mask]
    day = (dev.target_date - dev.target_date.min()).dt.days
    # Country errors offset exactly in every draw *only* when dates stay paired.
    points.loc[mask, "prediction"] = np.where(dev.Country == "A", day, 10 + 15 - day)
    paired = retail_scores(points, bands, cfg)["paired"]
    weekly = paired[paired.block_days == 7]
    assert weekly.replicates.eq(500).all()
    assert weekly[weekly.recipe == "ridge_positive"][["p05", "p50", "p95"]].eq(2.5).all().all()
    assert weekly.loc[weekly.reference == "ridge_positive", "delta_mae"].item() == -6.5
    longer = paired[paired.block_days > 7]
    assert longer.p05.isna().all() and longer.status.eq("sparse").all()


def test_fixed_inputs_final_labels_change_diagnostics_only_and_calibration_moves_bounds():
    points, bands = _fixture()
    original = retail_scores(points, bands, CFG)
    edited = retail_scores(
        points.assign(Sales=points.Sales.mask(points.phase == "final", 20)),
        bands.assign(Sales=bands.Sales.mask(bands.phase == "final", 20)),
        CFG,
    )
    pd.testing.assert_frame_equal(original["corrections"], edited["corrections"])
    pd.testing.assert_frame_equal(
        original["bounds"].drop(columns="Sales"), edited["bounds"].drop(columns="Sales")
    )
    assert not original["interval_metrics"].equals(edited["interval_metrics"])
    recalibrated = retail_scores(
        points, bands.assign(Sales=bands.Sales.mask(bands.phase == "calibration", 20)), CFG
    )
    assert recalibrated["bounds"].calibrated_upper.eq(20).all()
    assert original["bounds"].calibrated_upper.eq(10).all()


def test_all_zero_actuals_and_zero_errors_do_not_imply_defined_ratios():
    points, bands = _fixture()
    result = retail_scores(points.assign(Sales=0, prediction=0), bands.assign(Sales=0), CFG)
    pooled = result["pooled"]
    assert (
        pooled[["wape", "rmspe", "largest_error_share", "largest_value_share"]].isna().all().all()
    )
    assert pooled.mae.eq(0).all() and result["paired"].delta_mae.eq(0).all()
    empty = result["interval_metrics"].query("group == 'positive'")
    assert empty.n_rows.eq(0).all() and empty.interval_score.isna().all()


def test_reject_missing_keys_changed_actuals_and_unfrozen_models():
    points, bands = _fixture()
    with pytest.raises(ValueError, match="complete matched"):
        retail_scores(points.iloc[1:], bands, CFG)
    with pytest.raises(ValueError, match="complete matched"):
        retail_scores(points, bands[bands.horizon_day != 2], CFG)
    with pytest.raises(ValueError, match="duplicate"):
        retail_scores(points, pd.concat([bands, bands.head(1)]), CFG)
    with pytest.raises(ValueError, match="fit cutoff"):
        retail_scores(points.assign(fit_cutoff=points.forecast_origin + DAY), bands, CFG)
    with pytest.raises(ValueError, match="frozen fit"):
        retail_scores(
            points,
            bands.assign(model_id=np.where(bands.phase == "final", "refit", bands.model_id)),
            CFG,
        )
    with pytest.raises(ValueError, match="Mismatched outcomes"):
        retail_scores(points, bands.assign(Sales=bands.Sales + 1), CFG)
    with pytest.raises(ValueError, match="finite nonnegative"):
        retail_scores(points, bands.assign(q_low=np.inf), CFG)
