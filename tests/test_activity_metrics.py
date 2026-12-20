"""Hand-checkable frozen forecasts for the activity and country calibration study."""

from dataclasses import replace
from io import StringIO

import numpy as np
import pandas as pd
import pytest

from data_science_lab.activity_metrics import activity_scores, country_corrections
from data_science_lab.protocol import DAY, StudyConfig

CFG = StudyConfig(horizon_days=10, min_group_size=10)


def _issued():
    first = pd.Timestamp("2024-01-01")
    second = first + CFG.horizon_days * DAY
    rows = []
    for phase, origin in [("calibration", first), ("exposed", second)]:
        for h in range(1, CFG.horizon_days + 1):
            for country, y, p in [("A", 0, 0.2), ("B", 40, 1.0)]:
                for model, (low, median, high) in [
                    ("positive", (15, 5, 10)),  # crossed
                    ("nonnegative", (0, 0, 10)),
                    ("mixture", (0, 0, 10) if p == 0.2 else (10, 10, 10)),
                ]:
                    record = dict(
                        Country=country,
                        phase=phase,
                        distribution=model,
                        Sales=y,
                        fit_cutoff=first,
                        forecast_origin=origin,
                        target_date=origin + h * DAY,
                        horizon_day=h,
                        model_id=model + "-id",
                        q_low=low,
                        q_median=median,
                        q_high=high,
                    )
                    if model == "mixture":
                        record.update(
                            p_active=p,
                            log_location=np.log(10.0),
                            log_scale=0.0,
                            positive_median=10.0,
                        )
                    rows.append(record)
    return pd.DataFrame(rows)


def test_country_minimum_dates_feasible_rank_and_missing_series_are_distinct():
    # Nine dates for A, only eight for B. Rows share the same calendar dates.
    cal = pd.DataFrame(
        {
            "Country": ["A"] * 9 + ["B"] * 8,
            "target_date": list(pd.date_range("2024-01-01", periods=9))
            + list(pd.date_range("2024-01-01", periods=8)),
            "Sales": [1] * 9 + [10] * 8,
            "raw_lower": 0,
            "raw_upper": 1,
        }
    )
    groups = ["A", "B", "unseen"]
    ranked = country_corrections(cal, groups, 0.10, min_dates=8).set_index("Country")
    assert ranked.loc["all", "calibration_rows"] == 17
    assert ranked.loc["all", "calibration_dates"] == 9
    assert ranked.loc["all", "rank"] == 17 and ranked.loc["all", "adjustment"] == 9
    assert ranked.loc["A", "rank"] == 9 and ranked.loc["A", "adjustment"] == 0
    assert ranked.loc["B", "group_rows"] == 8 and ranked.loc["B", "reason"] == "finite_rank"
    assert (
        ranked.loc["unseen", "group_dates"] == 0
        and ranked.loc["unseen", "reason"] == "missing_country"
    )
    assert ranked.loc[["B", "unseen"], "fallback"].all()
    assert ranked.loc[["B", "unseen"], "adjustment"].eq(9).all()
    assert ranked.loc["B", "dates"] == ranked.loc["all", "dates"]
    assert ranked.loc["B", "dates"].split("|")[-1] == "2024-01-09"
    limited = country_corrections(cal, groups, 0.10, min_dates=10)
    assert limited.loc[limited.Country == "A", "reason"].item() == "min_dates"
    with pytest.raises(ValueError, match="Insufficient calibration"):
        country_corrections(cal.iloc[:8], groups, 0.10)
    with pytest.raises(ValueError, match="duplicate"):
        country_corrections(pd.concat([cal, cal.iloc[:1]]), groups, 0.10)


def test_crossing_repair_direction_inclusive_endpoints_and_score_tradeoff():
    results = activity_scores(_issued(), CFG, min_dates=10)
    table = results["interval_metrics"]
    assert table.groupby(["dimension", "group"]).n_rows.nunique().eq(1).all()
    summary = table.query("dimension == 'population' and distribution == 'positive'").set_index(
        "method"
    )
    assert summary.repairs.eq(20).all() and summary.crossings.eq(20).all()
    assert summary.loc["raw", "lower_misses"] == summary.loc["raw", "upper_misses"] == 10
    # [5,15] misses 0 by 5 and 40 by 25. The two countries need different corrections.
    assert summary.loc["raw", "interval_score"] == 10 + 20 * 15
    assert summary.loc["pooled", "width"] == 40
    assert summary.loc["country", "width"] == 30
    assert summary.loc["country", "interval_score"] == 30
    assert summary.loc["country", "coverage"] == 1
    assert summary.loc["country", "pinball_median"] == 10
    assert summary.loc["country", "upper_misses"] == 0
    corrected = results["bounds"].query("distribution == 'positive'")
    assert corrected.repaired_median.eq(10).all()
    assert corrected.loc[corrected.Country == "A", "country_upper"].eq(20).all()
    assert corrected.loc[corrected.Country == "B", "country_upper"].eq(40).all()
    assert not corrected.fallback.any()
    assert table[table.group == "2"].coverage.isna().all()  # six observations in week two


def test_country_routing_does_not_see_evaluation_labels_and_sparse_uses_pool():
    rows = _issued()
    before = activity_scores(rows, CFG, min_dates=10)
    changed = rows.copy()
    changed.loc[rows.phase == "exposed", "Sales"] = 40 - rows.Sales
    after = activity_scores(changed, CFG, min_dates=10)
    pd.testing.assert_frame_equal(before["corrections"], after["corrections"])
    pd.testing.assert_frame_equal(
        before["bounds"].drop(columns="Sales"), after["bounds"].drop(columns="Sales")
    )
    assert not before["interval_metrics"].equals(after["interval_metrics"])
    changed.loc[rows.phase == "calibration", "Sales"] = 100
    reset = activity_scores(changed, CFG, min_dates=10)
    assert reset["bounds"].country_upper.eq(100).all()
    sparse = rows[~((rows.phase == "calibration") & (rows.Country == "B"))]
    result = activity_scores(sparse, CFG, min_dates=10)
    b = result["bounds"].query("Country == 'B'")
    assert b.fallback.all() and b.country_adjustment.equals(b.pooled_adjustment)
    summary = result["interval_metrics"].query("dimension == 'population' and method == 'country'")
    assert summary.fallback_rows.eq(10).all()


def test_component_denominators_reliability_edges_brier_and_no_positive_model():
    rows = _issued()
    result = activity_scores(rows, CFG)
    components = result["components"].set_index("group")
    assert components.loc["all", "brier"] == pytest.approx(0.02)
    assert components.loc["all", "mean_p_active"] == pytest.approx(0.6)
    assert components.loc["all", "observed_rate"] == 0.5
    assert components.loc["all", "n_positive"] == 10
    assert components.loc["all", "positive_mae"] == 30
    assert components.loc["all", "positive_bias"] == -30
    assert components.loc["all", "positive_wape"] == 0.75
    assert pd.isna(components.loc["A", "positive_mae"])
    reliability = result["reliability"].query("dimension == 'population'")
    assert reliability.n_rows.tolist() == [0, 10, 0, 0, 10]
    assert reliability.loc[reliability.n_rows == 0, "brier"].isna().all()
    # A single training class (zero) gives p=0 and no positive forecast.
    rows.loc[
        rows.distribution == "mixture",
        ["p_active", "log_scale", "log_location", "positive_median", "q_low", "q_median", "q_high"],
    ] = [0.0, 0.0, 0.0, np.nan, 0.0, 0.0, 0.0]
    pooled = activity_scores(rows, CFG)["components"].iloc[0]
    assert pooled.brier == 0.5 and pooled.positive_status == "unavailable"
    assert pd.isna(pooled.positive_mae)


def test_saved_forecasts_replay_and_fail_closed_on_inconsistent_or_unmatched_keys():
    rows = _issued()
    expected = activity_scores(rows, CFG)
    csv = StringIO(rows.sample(frac=1, random_state=2).to_csv(index=False))
    replay = activity_scores(pd.read_csv(csv, float_precision="round_trip"), CFG)
    for key, table in expected.items():
        pd.testing.assert_frame_equal(table, replay[key])
    with pytest.raises(ValueError, match="Mismatched"):
        activity_scores(rows.drop(index=1), CFG)
    with pytest.raises(ValueError, match="duplicate"):
        activity_scores(pd.concat([rows, rows.iloc[:1]]), CFG)
    with pytest.raises(ValueError, match="frozen"):
        activity_scores(rows.assign(model_id=rows.model_id + rows.phase), CFG)
    with pytest.raises(ValueError, match="fit cutoff"):
        activity_scores(rows.assign(fit_cutoff=rows.fit_cutoff + DAY), CFG)
    with pytest.raises(ValueError, match="Mismatched"):
        activity_scores(rows.assign(Sales=rows.Sales + rows.distribution.eq("mixture")), CFG)
    with pytest.raises(ValueError, match="reproduce"):
        activity_scores(rows.assign(q_median=rows.q_median + 1), CFG)
    with pytest.raises(ValueError, match="probability"):
        activity_scores(rows.assign(p_active=-0.01), CFG)
    with pytest.raises(ValueError, match="consecutive"):
        activity_scores(rows, replace(CFG, horizon_days=11))
