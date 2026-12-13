import json
from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest

from data_science_lab.config import MODEL_NAMES
from data_science_lab.experiments import make_submission, run_experiment, sha256
from data_science_lab.models import ForecastModel
from data_science_lab.splits import reserve_holdout
from data_science_lab.uncertainty import ResidualBands


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_all_models_are_finite_closed_zero_and_target_invariant(dataset, fast_config, name):
    train, valid = reserve_holdout(dataset.train, 14)
    model = ForecastModel(name, fast_config).fit(train)
    pred = model.predict(valid)
    assert len(pred) == len(valid)
    assert np.isfinite(pred).all() and (pred >= 0).all()
    assert (pred[valid.Open.eq(0)] == 0).all()
    poisoned = valid.assign(Sales=1e15, Customers=-1e15)
    np.testing.assert_allclose(pred, model.predict(poisoned), rtol=0, atol=0)
    unseen = valid.copy()
    unseen["Store"] = 99999
    unseen["StoreType"] = "new-type"
    assert np.isfinite(model.predict(unseen)).all()
    with pytest.raises(ValueError, match="strictly after"):
        model.predict(train.tail(1))
    with pytest.raises(ValueError, match="exceeds"):
        model.predict(valid.assign(Date=valid.Date + pd.Timedelta(days=14)))


def test_submission_alignment_and_validation(dataset):
    pred = np.where(dataset.test.Open.eq(0), 0, 100.0)
    out = make_submission(dataset.test, pred)
    assert out.Id.tolist() == dataset.test.Id.tolist()
    assert list(out) == ["Id", "Sales"]
    with pytest.raises(ValueError):
        make_submission(dataset.test, [1])


def test_full_run_and_serialized_artifact(dataset, fast_config, tmp_path):
    output = tmp_path / "run"
    result = run_experiment(dataset.directory, output, fast_config)
    assert result["selected_model"] in MODEL_NAMES
    bundle = joblib.load(output / "model.joblib")
    expected = bundle["model"].predict(dataset.test)
    saved = pd.read_csv(output / "submission.csv")
    np.testing.assert_allclose(expected, saved.Sales)
    assert saved.Id.tolist() == dataset.test.Id.tolist()
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["input_sha256"]["train.csv"] == sha256(dataset.directory / "train.csv")
    for name, digest in manifest["output_sha256"].items():
        assert sha256(output / name) == digest
    assert "SYNTHETIC" in (output / "report.html").read_text()
    assert pd.Timestamp(manifest["development_end"]) < pd.Timestamp(manifest["holdout_start"])


def test_holdout_mutation_cannot_change_model_ranking(dataset, fast_config, tmp_path):
    config = replace(fast_config, models=("store_mean", "seasonal_naive"))
    first = run_experiment(dataset.directory, tmp_path / "first", config)
    path = dataset.directory / "train.csv"
    rows = pd.read_csv(path, parse_dates=["Date"])
    cutoff = rows.Date.max() - pd.Timedelta(days=14)
    rows.loc[rows.Date > cutoff, "Sales"] *= 3
    rows.to_csv(path, index=False)
    second = run_experiment(dataset.directory, tmp_path / "second", config)
    columns = ["model", "rmspe", "mae", "fold_rmspe_mean"]
    pd.testing.assert_frame_equal(first["ranking"][columns], second["ranking"][columns])
    assert first["holdout_metrics"]["rmspe"] != second["holdout_metrics"]["rmspe"]


def test_empirical_bands_are_ordered_and_close_with_store():
    bands = ResidualBands().fit([100, 200, 300], [110, 180, 320])
    lo, hi = bands.predict([100, 0], closed=[False, True])
    assert 0 <= lo[0] <= 100 <= hi[0]
    assert lo[1] == hi[1] == 0
    with pytest.raises(ValueError):
        ResidualBands().fit([0], [0])
