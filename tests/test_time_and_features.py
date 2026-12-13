import numpy as np
import pandas as pd
import pytest

from data_science_lab.features import FORBIDDEN, make_features
from data_science_lab.splits import reserve_holdout, rolling_origin_splits


def test_calendar_splits_and_final_holdout(dataset, fast_config):
    development, holdout = reserve_holdout(dataset.train, 14)
    folds = list(rolling_origin_splits(development, 14, 2, 90))
    assert development.Date.max() < holdout.Date.min()
    assert holdout.Date.nunique() == 14
    for fold in folds:
        assert fold.train.Date.max() == fold.cutoff
        assert fold.validation.Date.min() > fold.cutoff
        assert fold.validation.Date.nunique() == 14
        assert fold.validation.Date.max() < holdout.Date.min()
    assert set(folds[0].validation.Date).isdisjoint(set(folds[1].validation.Date))


def test_insufficient_history_rejected(dataset):
    with pytest.raises(ValueError, match="Insufficient"):
        list(rolling_origin_splits(dataset.train, 42, 20, 180))


def test_rows_targets_and_customers_cannot_change_features(dataset):
    history, future = reserve_holdout(dataset.train, 42)
    expected = make_features(future, history, 42)
    poisoned = future.copy()
    poisoned["Sales"], poisoned["Customers"] = 1e12, -1e12
    actual = make_features(poisoned, history, 42)
    pd.testing.assert_frame_equal(expected, actual)
    assert not FORBIDDEN.intersection(expected.columns)


def test_training_features_cannot_see_labels_after_safe_date(dataset):
    row = dataset.train[(dataset.train.Store == 1)].iloc[[300]]
    expected = make_features(row, dataset.train, 42)
    changed = dataset.train.copy()
    changed.loc[changed.Date > row.Date.iloc[0] - pd.Timedelta(days=42), "Sales"] = 1e12
    pd.testing.assert_frame_equal(expected, make_features(row, changed, 42))


def test_calendar_lag_is_not_previous_observed_row(dataset):
    history = dataset.train[dataset.train.Store == 1].copy()
    history["Sales"] = np.arange(len(history), dtype=float) + 1
    row = history.iloc[[200]]
    target_source_date = row.Date.iloc[0] - pd.Timedelta(days=42)
    expected = history.loc[history.Date == target_source_date, "Sales"].iloc[0]
    assert make_features(row, history, 42).sales_lag.iloc[0] == expected
    history = history[history.Date != target_source_date]
    assert np.isnan(make_features(row, history, 42).sales_lag.iloc[0])


def test_last_horizon_day_uses_latest_available_label(dataset):
    history, future = reserve_holdout(dataset.train, 42)
    row = future[(future.Store == 1) & (future.Date == future.Date.max())]
    latest = history[(history.Store == 1) & (history.Date == history.Date.max())].Sales.iloc[0]
    assert make_features(row, history, 42).sales_lag.iloc[0] == latest
