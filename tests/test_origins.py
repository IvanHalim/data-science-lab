"""Local contract tests, independent of run fingerprints and aggregate scores."""

import joblib
import numpy as np
import pandas as pd
import pytest

from data_science_lab.features import FORBIDDEN, HISTORY_COLUMNS, make_features
from data_science_lab.origins import (
    GROUPS,
    KEY,
    design,
    fit_model,
    make_future,
    make_training,
    relative_weights,
    select_groups,
)


def _panel():
    return pd.DataFrame(
        {
            "Store": 1,
            "Date": pd.date_range("2020-02-21", periods=20),
            "Sales": range(1, 21),
            "Open": 1,
        }
    )


def _sample(panel, **options):
    args = dict(horizon_days=5, stride=2, max_origins=4, max_training_rows=20, seed=42)
    return make_training(panel, pd.Timestamp("2020-03-03"), **(args | options))


def test_training_partial_windows_truncate_by_target_date():
    panel = _panel()
    examples, stats = _sample(panel)
    assert stats["origins"] == ["2020-02-25", "2020-02-27", "2020-02-29", "2020-03-02"]
    assert stats["generated_examples"] == stats["fitted_examples"] == 14
    assert stats["eligible_labels"] == stats["fitted_labels"] == 7
    assert stats["horizon_distribution"] == {"1": 4, "2": 3, "3": 3, "4": 2, "5": 2}
    assert not examples.duplicated(KEY).any()
    assert examples.target_date.eq(examples.Date).all()
    assert examples.target_date.eq(
        examples.forecast_origin + pd.to_timedelta(examples.horizon_day, unit="D")
    ).all()
    last = examples[examples.forecast_origin == "2020-03-02"]
    assert last.horizon_day.tolist() == [1]  # h=2..5 have rows in panel, but lie beyond fit time.
    panel.loc[panel.Date > "2020-03-03", "Sales"] = 0
    pd.testing.assert_frame_equal(examples, _sample(panel)[0])


def test_sampling_uses_forecast_keys_and_handles_noncontiguous_windows():
    panel = _panel()
    panel.index = [0] * len(panel)
    sampled, stats = _sample(panel, max_training_rows=7)
    assert stats["fitted_examples"] == 7 and stats["generated_examples"] == 14
    shuffled, _ = _sample(panel.sample(frac=1, random_state=11), max_training_rows=7)
    pd.testing.assert_frame_equal(sampled, shuffled)
    changed, _ = _sample(panel, max_training_rows=7, seed=9)
    assert not sampled[KEY].equals(changed[KEY])
    sparse, sparse_stats = _sample(panel, stride=6)
    assert sparse_stats["origins"] == ["2020-02-21", "2020-02-27"]
    assert sparse_stats["eligible_labels"] == len(sparse) == 10
    panel.loc[panel.Date <= "2020-03-03", "Sales"] = 0
    with pytest.raises(ValueError, match="No eligible"):
        _sample(panel)
    with pytest.raises(ValueError, match="stride"):
        _sample(panel, stride=0)


def test_forecast_requires_exact_dates_and_unique_keys():
    panel = _panel()
    origin = panel.Date.iloc[0]
    future = make_future(panel.iloc[[5, 1]], origin, 5)
    assert future.horizon_day.tolist() == [5, 1]
    for rows in ([0], [6], [1, 1]):
        with pytest.raises(ValueError):
            make_future(panel.iloc[rows], origin, 5)
    future.loc[0, "horizon_day"] = 3
    with pytest.raises(ValueError, match="forecast_origin"):
        design(future, panel, 5)


@pytest.mark.parametrize("strategy", ["direct", "fixed"])
def test_history_is_origin_safe_even_in_a_matrix_with_later_origins(dataset, strategy):
    panel = dataset.train
    origin = panel.Date.min() + pd.Timedelta(days=280)
    day = pd.Timedelta(days=1)
    block = panel.loc[(panel.Date > origin) & (panel.Date <= origin + 10 * day)]
    later = panel.loc[panel.Date == origin + 12 * day]
    examples = pd.concat(
        [make_future(block, origin, 10), make_future(later, origin + 11 * day, 10)],
        ignore_index=True,
    )
    before = design(examples, panel, 10, strategy)
    # Protect the first issue date only. The later issue can legitimately use new history.
    poisoned = panel.copy()
    poisoned.loc[panel.Date > origin, "Sales"] = 1e12
    after = design(examples.assign(Sales=5, Customers=0, Id=-1), poisoned, 10, strategy)
    pd.testing.assert_frame_equal(before.iloc[: len(block)], after.iloc[: len(block)])
    assert not set(before) & (FORBIDDEN | {"target_date", "forecast_origin"})
    if strategy == "fixed":
        legacy = make_features(block, panel, 10)
        np.testing.assert_allclose(
            before[HISTORY_COLUMNS].iloc[: len(block)], legacy[HISTORY_COLUMNS]
        )
    else:
        assert not before.iloc[len(block) :].equals(after.iloc[len(block) :])


def test_exact_history_gaps_zero_sales_and_unknown_open(dataset):
    panel = dataset.train.query("Store == 1").iloc[:30].copy()
    panel["Sales"] = np.arange(1, 31, dtype=float)
    origin = panel.Date.iloc[27]
    future = make_future(panel.iloc[28:].assign(Open=np.nan), origin, 2)
    history = panel.iloc[:28].copy()
    history.loc[history.Date == origin, "Sales"] = 0.0
    x = design(future, history, 2)
    assert x.sales_lag.eq(0).all() and x.sales_age.eq(0).all()
    assert x.sales_count_28.eq(28).all() and x.sales_missing.eq(0).all()
    assert x.sales_lag_plus_7.eq(21).all() and x.sales_lag_plus_14.eq(14).all()
    assert x.Open.eq(1).all() and x.OpenMissing.eq(1).all()
    x = design(future, history.iloc[:-2], 2)
    assert x.sales_lag.isna().all() and x.sales_missing.eq(1).all()
    assert x.sales_age.eq(2).all() and x.sales_count_14.eq(12).all()
    assert x.sales_mean_7.eq(24).all() and x.sales_count_7.eq(5).all()
    np.testing.assert_allclose(x.sales_std_7, np.std([22, 23, 24, 25, 26], ddof=1))
    cold = design(future, history.iloc[:0], 2)
    assert cold.sales_count_28.eq(0).all() and cold.sales_age.isna().all()
    assert cold.sales_mean_28.isna().all() and cold.sales_std_28.isna().all()


def test_ablations_drop_dependent_terms_and_keep_rows(dataset):
    rows = make_future(dataset.test, dataset.train.Date.max(), 14)
    x = design(rows, dataset.train, 14)
    dependent = {
        "calendar": {"horizon_day", "horizon_promo", "horizon_weekend", "horizon_level"},
        "plans": {"Open", "Promo", "OpenMissing", "horizon_promo", "promo_level"},
        "store": {"Store", "Assortment", "StoreType"},
        "history": {"sales_lag", "sales_count_7", "horizon_level", "promo_level"},
        "interactions": {"horizon_level", "horizon_weekend", "horizon_promo", "promo_level"},
    }
    for name, forbidden in dependent.items():
        reduced = select_groups(x, [g for g in GROUPS if g != name])
        pd.testing.assert_index_equal(reduced.index, rows.index)
        assert forbidden.issubset(x) and forbidden.isdisjoint(reduced)
    for bad in [(), ("plans", "plans"), ("invalid",), ("interactions",)]:
        with pytest.raises(ValueError):
            select_groups(x, bad)


def test_relative_weights_and_three_objectives_hand_calculation():
    y = np.array([1, 2, 4])
    np.testing.assert_allclose(relative_weights(y), np.array([16, 4, 1]) / 7)
    np.testing.assert_allclose(relative_weights(y * 1000), relative_weights(y))
    with pytest.raises(ValueError, match="positive"):
        relative_weights([0, 1])
    x = pd.DataFrame({"constant": np.ones(3)})
    for objective, expected in [("relative", 4 / 3), ("sales", 7 / 3), ("log", np.cbrt(30) - 1)]:
        model = fit_model(x, y, objective=objective)
        np.testing.assert_allclose(model.predict(x, [1, 0, np.nan]), [expected, 0, expected])
    with pytest.raises(ValueError, match="forbidden"):
        fit_model(x.assign(Sales=y), y)
    with pytest.raises(ValueError, match="Quantiles"):
        fit_model(x, y, quantile=0.1)


@pytest.mark.parametrize("family,quantile", [("ridge", None), ("hist_boosting", 0.2)])
def test_frozen_model_unseen_categories_missing_history_and_reload(
    dataset, family, quantile, tmp_path
):
    panel = dataset.train
    train, _ = make_training(
        panel,
        panel.Date.max(),
        horizon_days=14,
        stride=14,
        max_origins=5,
        max_training_rows=150,
        seed=8,
    )
    model = fit_model(
        design(train, panel, 14),
        train.Sales,
        family=family,
        params={"max_iter": 3} if quantile else {},
        objective="sales",
        quantile=quantile,
    )
    if quantile:
        tree = model.pipeline.named_steps["model"]
        assert tree.loss == "quantile" and tree.quantile == quantile and not tree.early_stopping
    future = make_future(
        dataset.test.assign(Store=lambda r: r.Store + 1000, StoreType="new"), panel.Date.max(), 14
    )
    x = design(future, panel, 14)
    assert x.sales_count_28.eq(0).all()
    prediction = model.predict(x, future.Open)
    assert np.isfinite(prediction).all() and (prediction >= 0).all()
    assert (prediction[future.Open == 0] == 0).all()
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_array_equal(prediction, joblib.load(path).predict(x, future.Open))
