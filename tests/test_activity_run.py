"""Synthetic regression tests for the multi-origin v0.4 comparison and its offline record."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from data_science_lab import activity_run
from data_science_lab.activity_metrics import activity_scores
from data_science_lab.activity_study import RECIPES, ActivityConfig, ActivityStudy, label_weights
from data_science_lab.cli import main
from data_science_lab.experiments import sha256, write_json
from data_science_lab.retail_run import rescore

CFG = ActivityConfig(
    horizon_days=10,
    outer_folds=1,
    inner_folds=1,
    min_train_days=35,
    stride=5,
    max_origins=7,
    boosting_iterations=3,
    trial_budget=3,
    min_group_size=4,
    min_calibration_dates=10,
)


def panel():
    grid = pd.MultiIndex.from_product(
        [pd.date_range("2020-01-01", periods=100), ["001", "NA"]], names=["Date", "Country"]
    ).to_frame(index=False)
    rng = np.random.default_rng(100)
    active = rng.random(len(grid)) < np.where(grid.Country == "001", 0.85, 0.2)
    return grid.assign(
        Store=grid.Country, Open=np.nan, Sales=active * rng.uniform(1, 50, len(grid))
    )


@pytest.fixture(scope="module")
def recorded():
    study = ActivityStudy(panel(), CFG)
    return study, study.forecast()


def test_mutating_evaluation_does_not_change_fits_selection_or_any_issue(recorded):
    study, original = recorded
    frame = panel()
    frame.loc[frame.Date > study.splits.forecast_origin.iloc[-1], "Sales"] = 5e7
    changed = ActivityStudy(frame, CFG)
    result = changed.forecast()
    assert study.selections == changed.selections
    for name, rows in original.items():
        pd.testing.assert_frame_equal(
            rows.drop(columns="Sales"), result[name].drop(columns="Sales")
        )
    assert all(x["last_label"] <= x["fit_cutoff"] for x in study.training)
    assert all(
        not {"Open", "Sales", "Quantity", "raw_lines"} & set(x["predictors"])
        for x in study.training
    )
    for name in ("activity", "positive_value"):
        assert [r["model_id"] for r in study.fits if r["recipe"] == name] == [
            r["model_id"] for r in changed.fits if r["recipe"] == name
        ]


def test_calibration_does_not_refit_either_component_or_change_preprocessing(recorded):
    study, frames = recorded
    frame = panel()
    fit, issue = study.splits.forecast_origin.iloc[-2:]
    frame.loc[frame.Date.between(fit, issue, inclusive="right"), "Sales"] = 150.0
    changed = ActivityStudy(frame, CFG)
    result = changed.forecast()
    assert study.selections == changed.selections
    before, after = frames["distributions"], result["distributions"]
    # History can legitimately advance for the last issue. Calibration forecasts are fixed.
    pd.testing.assert_frame_equal(
        before[before.phase == "calibration"].drop(columns="Sales"),
        after[after.phase == "calibration"].drop(columns="Sales"),
    )
    assert before.model_id.equals(after.model_id)
    assert before.log_scale.equals(after.log_scale)
    a, b = [activity_scores(t, CFG, 10)["corrections"] for t in (before, after)]
    assert b.adjustment.min() > a.adjustment.max()
    assert set(a.calibration_id).isdisjoint(b.calibration_id)


def test_design_identity_and_inverse_label_multiplicity():
    frame = panel()
    cutoff = frame.Date.max() - pd.Timedelta(days=20)
    configs = [
        CFG,
        replace(CFG, min_positive_keys=4),
        replace(CFG, component_leaves=11),
        replace(CFG, min_calibration_dates=12),
        replace(CFG, seed=8),
    ]
    ids = [ActivityStudy(frame, c).training_data(cutoff, "nonnegative")[0] for c in configs]
    assert len(set(ids)) == len(ids)
    assert (
        ids[0] != ActivityStudy(frame, CFG, external=True).training_data(cutoff, "nonnegative")[0]
    )
    weights = label_weights([1, 2, 2, 3, 3, 3])
    assert weights.mean() == pytest.approx(1)
    np.testing.assert_allclose([weights[0], sum(weights[1:3]), sum(weights[3:])], 2)
    with pytest.raises(ValueError):
        label_weights([1, 0])


def test_replay_checks_common_keys_and_component_identities(recorded):
    _, frames = recorded
    score = activity_run.score_activity_run
    tables = score(frames, CFG, "exposed")
    assert set(tables["pooled"].recipe) == set(RECIPES)
    assert tables["pooled"].n_rows.eq(20).all()
    assert tables["slices"].query("group == 'zero'").wape.isna().all()
    assert set(tables["rolling_bounds"].phase) == {"development"}
    for name, field, bad, reason in [
        ("point_components", "p_active", 1.02, "probability"),
        ("point_components", "model_id", "wrong", "reconstruct"),
        ("predictions", "Sales", 7e4, "outcomes"),
        ("rolling_distributions", "assessment_origin", "2019-10-10", "origins"),
    ]:
        frame = frames[name].copy()
        frame.loc[0, field] = bad
        with pytest.raises(ValueError, match=reason):
            score({**frames, name: frame}, CFG, "exposed")
    with pytest.raises(ValueError, match="complete"):
        score({**frames, "predictions": frames["predictions"].iloc[1:]}, CFG, "exposed")


@pytest.mark.parametrize("external", [True, False])
def test_cli_replay_attribution_and_manifest(tmp_path, monkeypatch, external):
    source, report = tmp_path / "input", tmp_path / "study"
    source.mkdir()
    frame = panel()
    frame.to_csv(source / "daily.csv", index=False)
    audit = dict(
        cohort=["001", "NA"],
        cohort_cutoff="2020-01-31",
        source="synthetic",
        target="synthetic daily observations",
        retrieval={"archive_sha256": "abc"},
    )
    write_json(source / "data_audit.json", audit)
    write_json(tmp_path / "cfg.json", CFG.to_dict())
    monkeypatch.setattr(
        activity_run, "load_external" if external else "load_retail", lambda path: (frame, audit)
    )
    main(
        [
            "study",
            "--source",
            "external" if external else "activity",
            "--data",
            str(source),
            "--config",
            str(tmp_path / "cfg.json"),
            "--output",
            str(report),
        ]
    )
    manifest = json.loads((report / "run_manifest.json").read_text())
    assert manifest["failed_records"] == 0
    assert manifest["input_sha256"]["daily.csv"] == sha256(source / "daily.csv")
    assert manifest["contract"]["evidence"] == ("external" if external else "exposed")
    ids = {r["model_id"] for r in manifest["component_fits"]}
    assert len(ids) == 6
    assert len(manifest["calibration"]) == 9
    assert ("Product" if external else "Country") in (
        report / "predictions.csv"
    ).read_text().splitlines()[0]
    assert ("External assessment" if external else "Exposed assessment") in (
        report / "report.html"
    ).read_text()
    replay = rescore(report, tmp_path / "replay")
    assert len(replay["identical"]) == 14 and all(replay["identical"].values())
    with (report / "point_components.csv").open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        rescore(report, tmp_path / "bad")
