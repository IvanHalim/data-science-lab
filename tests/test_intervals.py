import json

import numpy as np
import pandas as pd
import pytest

from data_science_lab.intervals import evaluate_intervals, finite_quantile, interval_metrics


def _block(origin):
    return pd.DataFrame(
        {
            "Store": [1, 1, 2, 2, 2],
            "StoreType": ["a", "a", "b", "b", "b"],
            "forecast_origin": origin,
            "horizon_day": [1, 2, 1, 8, 9],
            "target_date": origin + pd.to_timedelta([1, 2, 1, 8, 9], unit="D"),
            "Open": [1, 1, 0, np.nan, 1],
            "Sales": [100, 130, 0, 120, 0],
            "prediction": 100.0,
            "q_low": [110, 90, 90, 90, 90],
            "q_median": [90, 100, 100, 100, 100],
            "q_high": [100, 110, 110, 110, 110],
        }
    )


def _evaluate(cal, test):
    return evaluate_intervals(cal, test, alpha=0.4, min_group_size=3, horizon_days=9)


def test_order_statistic_uses_one_based_rank_and_handles_boundaries():
    assert finite_quantile([8, 1, 6, 2], 0.4) == (6, 3)
    assert finite_quantile([1], 0.5) == (1, 1)
    assert finite_quantile(np.arange(9), 0.1) == (8, 9)
    assert finite_quantile(np.arange(99), 0.43) == (56, 57)
    for n in (0, 8):
        with pytest.raises(ValueError, match="Insufficient calibration"):
            finite_quantile(np.arange(n), 0.1)
    with pytest.raises(ValueError, match="finite"):
        finite_quantile([1, np.nan], 0.5)


def test_scoring_on_hand_calculated_misses_and_endpoints():
    result = interval_metrics([1, 8], [1, 2], [3, 6], 0.2, [2, 4])
    assert result == pytest.approx(
        {
            "coverage": 0.5,
            "width": 3,
            "interval_score": 13,
            "pinball_low": 0.3,
            "pinball_median": 1.25,
            "pinball_high": 1.0,
        }
    )
    assert interval_metrics([8], [0], [1000], 0.2)["interval_score"] == 1000
    with pytest.raises(ValueError, match="reversed"):
        interval_metrics([8], [5], [4], 0.2)


def test_repair_before_calibration_open_zero_unknown_closures_and_sparse_groups():
    cal, test = _block(pd.Timestamp("2025-01-01")), _block(pd.Timestamp("2025-01-10"))
    out, metrics, info = _evaluate(cal, test)
    json.dumps(info, allow_nan=False)
    # Sorted miss scores 0, 10, 20, 90. The known closure is outside calibration.
    assert info["calibration_rows"] == 4
    assert info["calibration_open_zero"] == 1
    assert info["rank"] == 3
    assert info["adjustment"] == 20
    assert info["relative_width"] == pytest.approx(0.3)
    assert info["calibration_crossings"] == info["evaluation_crossings"] == 1
    assert out.crossed.tolist() == [True, False, False, False, False]
    assert out.loc[0, ["raw_lower", "repaired_median", "raw_upper"]].tolist() == [90, 100, 110]
    assert out.loc[3, ["calibrated_lower", "calibrated_upper"]].tolist() == [70, 130]
    endpoints = out.filter(regex=r"_(lower|upper)$")
    assert endpoints.loc[2].eq(0).all()
    assert np.isfinite(endpoints).all().all() and endpoints.ge(0).all().all()
    assert test.loc[2, "prediction"] == 100  # Caller data are untouched.
    by_group = metrics.query("scenario == 'observed' and method == 'calibrated'")
    pooled = by_group.query("dimension == 'population'").set_index("group")
    assert pooled.loc["possibly_open", "coverage"] == 0.75
    assert pooled.loc["all", "coverage"] == 0.8
    assert pooled.loc["open_zero", "n_rows"] == 1
    assert pooled.loc["possibly_open", "width"] == 60
    sparse = by_group.query("dimension != 'population'")
    assert set(sparse.dimension) == {"StoreType", "horizon_week"}
    assert sparse.n_rows.eq(2).all() and sparse.status.eq("sparse").all()
    assert sparse.coverage.isna().all() and sparse.width.isna().all()
    shifted = metrics.query(
        "scenario == 'synthetic_shift_1.5x' and method == 'calibrated' and group == 'possibly_open'"
    )
    assert shifted.coverage.item() == 0.0
    assert shifted.width.item() == 60


def test_only_calibration_labels_may_change_bounds_for_fixed_predictions():
    cal, test = _block(pd.Timestamp("2025-01-01")), _block(pd.Timestamp("2025-01-10"))
    original, before, _ = _evaluate(cal, test)
    changed, after, _ = _evaluate(cal, test.assign(Sales=test.Sales * 5))
    pd.testing.assert_frame_equal(original.drop(columns="Sales"), changed.drop(columns="Sales"))
    assert not before.equals(after)
    recalibrated, _, _ = _evaluate(cal.assign(Sales=cal.Sales * 5), test)
    assert recalibrated.calibrated_upper.iloc[0] > original.calibrated_upper.iloc[0]
    assert recalibrated.calibrated_lower.iloc[0] == 0


def test_fails_on_overlapping_dates_invalid_keys_inputs_and_no_calibration_population():
    cal, test = _block(pd.Timestamp("2025-01-01")), _block(pd.Timestamp("2025-01-10"))
    with pytest.raises(ValueError, match="observed"):
        _evaluate(cal, _block(pd.Timestamp("2025-01-09")))
    with pytest.raises(ValueError, match="Overlapping forecast"):
        _evaluate(cal, pd.concat([test, _block(pd.Timestamp("2025-01-11"))]))
    with pytest.raises(ValueError, match="duplicate"):
        _evaluate(cal, pd.concat([test, test]))
    with pytest.raises(ValueError, match="Insufficient calibration"):
        _evaluate(cal.assign(Open=0, Sales=0), test)
    with pytest.raises(ValueError, match="Target date"):
        _evaluate(cal, test.assign(horizon_day=test.horizon_day + 1))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        _evaluate(cal, test.assign(q_low=np.inf))


def test_zero_denominator_for_a_closed_store_type_survives_grouping():
    cal, test = _block(pd.Timestamp("2025-01-01")), _block(pd.Timestamp("2025-01-10"))
    test.loc[test.StoreType.eq("a"), ["Open", "Sales"]] = 0
    _, metrics, _ = _evaluate(cal, test)
    closed_type = metrics.query("dimension == 'StoreType' and group == 'a'")
    assert len(closed_type) == 6 and closed_type.n_rows.eq(0).all()
    assert closed_type.coverage.isna().all()


def test_optional_fit_metadata_prevents_accidental_transfer_across_models():
    cal = _block(pd.Timestamp("2025-01-01")).assign(model_id="one")
    later = _block(pd.Timestamp("2025-01-10")).assign(model_id="two")
    with pytest.raises(ValueError, match="identical model_id"):
        _evaluate(cal, later)
    with pytest.raises(ValueError, match="precede calibration"):
        _evaluate(
            cal.assign(fit_cutoff="2025-01-02"),
            later.assign(model_id="one", fit_cutoff="2025-01-02"),
        )
