import numpy as np
import pandas as pd
import pytest

from data_science_lab.config import ExperimentConfig
from data_science_lab.data import load_dataset
from data_science_lab.metrics import rmspe, score_predictions


def test_rmspe_excludes_zero_rows_entirely():
    assert rmspe([100, 200, 0], [110, 180, 1e9]) == pytest.approx(0.1)
    assert np.isnan(rmspe([0, 0], [0, 5]))
    assert score_predictions([0, 0], [0, 5])["mae"] == 2.5


@pytest.mark.parametrize(
    "truth,pred", [([], []), ([1], [1, 2]), ([1], [np.inf]), ([-1], [1]), ([1], [-1])]
)
def test_metric_rejects_invalid_inputs(truth, pred):
    with pytest.raises(ValueError):
        rmspe(truth, pred)


def test_loader_labels_source_and_preserves_test_order(dataset):
    original = pd.read_csv(dataset.directory / "test.csv")
    assert dataset.test.Id.tolist() == original.Id.tolist()
    assert "SYNTHETIC" in dataset.source
    assert dataset.audit["missing_open_test"] == 3
    assert dataset.audit["stores_with_missing_dates"] == [
        {"Store": 3, "missing_dates_within_observed_span": 15}
    ]


@pytest.mark.parametrize(
    "corruption", ["duplicate", "negative", "closed_positive", "wrong_weekday", "missing_sales"]
)
def test_bad_training_data_fail_loudly(dataset, corruption):
    path = dataset.directory / "train.csv"
    rows = pd.read_csv(path)
    if corruption == "duplicate":
        rows = pd.concat([rows, rows.head(1)])
    elif corruption == "negative":
        rows.loc[0, "Sales"] = -1
    elif corruption == "closed_positive":
        rows.loc[0, ["Open", "Sales"]] = [0, 100]
    elif corruption == "wrong_weekday":
        rows.loc[0, "DayOfWeek"] = 99
    else:
        rows.loc[0, "Sales"] = np.nan
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_dataset(dataset.directory)


def test_future_targets_rejected(dataset):
    path = dataset.directory / "test.csv"
    rows = pd.read_csv(path)
    rows["Sales"] = 123
    rows.to_csv(path, index=False)
    with pytest.raises(ValueError, match="must not contain Sales"):
        load_dataset(dataset.directory)


def test_duplicate_store_metadata_rejected(dataset):
    path = dataset.directory / "store.csv"
    stores = pd.read_csv(path)
    pd.concat([stores, stores.head(1)]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate Store"):
        load_dataset(dataset.directory)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_splits": 0},
        {"horizon_days": True},
        {"n_jobs": 0},
        {"models": ["unknown"]},
        {"models": []},
        {"model_params": {"hist_boosting": {"early_stopping": True}}},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ExperimentConfig(**kwargs)
