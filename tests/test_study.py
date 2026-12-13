"""Check information flow at the protected decision, not at unrelated later refits."""

import json
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from data_science_lab import __version__
from data_science_lab.assessment import (
    Comparisons,
    Designs,
    SearchFailure,
    cache_key,
    fit_predict,
    grid,
    search,
)
from data_science_lab.cli import main
from data_science_lab.data import load_dataset
from data_science_lab.demo import generate_demo
from data_science_lab.experiments import load_bundle, sha256
from data_science_lab.metrics import score_predictions
from data_science_lab.origins import KEY
from data_science_lab.protocol import DAY, TASKS, schedule
from data_science_lab.study import StudyConfig, analyze, run_study

SMALL = StudyConfig(
    horizon_days=14,
    inner_folds=2,
    outer_folds=1,
    stride=7,
    max_origins=10,
    max_training_rows=205,
    boosting_iterations=4,
    trial_budget=3,
)


def test_nonoverlapping_schedule_and_gaps(dataset):
    frame = dataset.train
    plan = schedule(frame, SMALL)
    assert list(plan.role) == ["inner", "inner", "outer", "calibration", "final"]
    assert plan.end.iloc[-1] == frame.Date.max()
    assert plan.start.eq(plan.forecast_origin + DAY).all()
    assert plan.end.eq(plan.forecast_origin + 14 * DAY).all()
    assert plan.forecast_origin.iloc[1:].tolist() == plan.end.iloc[:-1].tolist()
    with pytest.raises(ValueError, match="missing whole calendar"):
        schedule(frame[frame.Date != plan.end.iloc[0]], SMALL)
    with pytest.raises(ValueError, match="Insufficient"):
        schedule(frame, replace(SMALL, inner_folds=50))
    for option in [
        dict(stride=0),
        dict(seed=-1),
        dict(trial_budget=8),
        dict(n_jobs=True),
        dict(alpha=0),
        dict(max_training_rows=0),
        dict(max_origins=1),
    ]:
        with pytest.raises(ValueError):
            replace(SMALL, **option)


def test_inner_labels_cannot_change_prior_design_preprocessing_or_fit(dataset):
    frame = dataset.train
    first = schedule(frame, SMALL).iloc[0]
    edited = frame.copy()
    edited.loc[edited.Date.between(first.start, first.end), "Sales"] *= 5
    # Use separate caches, so equality cannot be a consequence of reuse.
    before, after = [Designs(SMALL).block(x, first.forecast_origin) for x in (frame, edited)]
    pd.testing.assert_frame_equal(before.train, after.train)
    pd.testing.assert_frame_equal(before.x, after.x)
    pd.testing.assert_series_equal(before.y, after.y)
    for _, recipe, _ in grid(SMALL):
        model, pred = fit_predict(before, SMALL, recipe, {})
        other, changed = fit_predict(after, SMALL, recipe, {})
        np.testing.assert_array_equal(pred, changed)
        assert not np.isclose(
            score_predictions(before.future.Sales, pred)["rmspe"],
            score_predictions(after.future.Sales, changed)["rmspe"],
        )
        p, q = [m.pipeline.named_steps["preprocess"] for m in (model, other)]
        if recipe["family"] == "ridge":
            for step, attr in [("impute", "statistics_"), ("scale", "mean_"), ("scale", "scale_")]:
                np.testing.assert_array_equal(
                    *[getattr(pp.named_transformers_["numeric"][step], attr) for pp in (p, q)]
                )
            np.testing.assert_array_equal(
                model.pipeline["model"].coef_, other.pipeline["model"].coef_
            )
        for left, right in zip(
            p.named_transformers_["categorical"].categories_,
            q.named_transformers_["categorical"].categories_,
        ):
            np.testing.assert_array_equal(left, right)


def test_outer_labels_do_not_drive_that_windows_search(dataset):
    frame = dataset.train
    block = schedule(frame, SMALL).query("role == 'outer'").iloc[0]
    edited = frame.copy()
    edited.loc[edited.Date.between(block.start, block.end), "Sales"] *= 2
    before, after = [analyze(data, SMALL, tasks=("tuning",)) for data in (frame, edited)]
    for key in ("trials", "selections"):
        cols = ["candidate", "params", "family", "rmspe"]
        a, b = [results[key].query("search == 'outer_1'")[cols] for results in (before, after)]
        pd.testing.assert_frame_equal(a, b)
    np.testing.assert_array_equal(before["predictions"].prediction, after["predictions"].prediction)
    assert before["pooled"].rmspe.item() != after["pooled"].rmspe.item()
    # A later final search may use this now-observed block.
    assert before["selections"].last_validation.iloc[-1] == str(block.end.date())


def test_training_cache_separates_cutoffs_settings_and_mutations(dataset):
    frame = dataset.train
    cutoff = frame.Date.max() - 30 * DAY
    key = cache_key(frame, cutoff, SMALL, "direct")
    assert cache_key(frame, cutoff, SMALL, "fixed") != key
    for changed in (
        dict(stride=6),
        dict(seed=3),
        dict(max_training_rows=105),
        dict(boosting_iterations=3),
    ):
        assert cache_key(frame, cutoff, replace(SMALL, **changed), "direct") != key
    later = frame.copy()
    later.loc[later.Date > cutoff, "Sales"] *= 3
    assert key == cache_key(later, cutoff, SMALL, "direct")
    assert key != cache_key(later, cutoff + DAY, SMALL, "direct")
    designs = Designs(SMALL)
    future = designs.block(later, cutoff + 14 * DAY)
    earlier = designs.block(later, cutoff)
    fresh = Designs(SMALL).block(frame, cutoff)
    assert future.key != earlier.key
    pd.testing.assert_frame_equal(fresh.train, earlier.train)
    pd.testing.assert_series_equal(fresh.y, earlier.y)
    earlier_data = frame.copy()
    earlier_data.loc[earlier_data.Date <= cutoff, "Sales"] *= 3
    revised = designs.block(earlier_data, cutoff)
    assert revised.key != key and not revised.y.equals(earlier.y)


def test_ablation_and_objectives_share_examples_and_use_pooled_metric(dataset):
    cfg = replace(SMALL, outer_folds=2)
    result = analyze(dataset.train, cfg, tasks=("ablation", "strategy", "objective"))
    raw = result["predictions"]
    scores = result["scores"]
    assert raw[raw.Open.eq(0)].prediction.eq(0).all()
    assert not raw.duplicated(["experiment", "recipe", *KEY]).any()
    for _, block in scores.groupby("forecast_origin"):
        assert block.train_rows.eq(cfg.max_training_rows).all()
        assert block[block.strategy == "direct"].design_id.nunique() == 1
        assert block[["params", "n_positive", "n_rows"]].nunique().eq(1).all()
    reference = raw[raw.recipe == "full"].reset_index(drop=True)
    for (exp, recipe), rows in raw.groupby(["experiment", "recipe"]):
        cols = [*KEY, "target_date", "Sales"]
        pd.testing.assert_frame_equal(rows[cols].reset_index(drop=True), reference[cols])
        score = result["pooled"].query("experiment==@exp and recipe==@recipe").iloc[0]
        expected = score_predictions(rows.Sales, rows.prediction)
        assert score.rmspe == pytest.approx(expected["rmspe"])
        assert score.delta_rmspe == pytest.approx(
            score.rmspe - score_predictions(reference.Sales, reference.prediction)["rmspe"]
        )
    assert len(scores[scores.experiment == "ablation"]) == 16
    pairs = Comparisons()
    pairs.add("ablation", "full", reference.head(3), {})
    with pytest.raises(ValueError, match="identical forecast keys"):
        pairs.add("ablation", "calendar", reference.iloc[1:4], {})


def test_invalid_incomplete_and_tied_trials_are_auditable(dataset, tmp_path):
    good = SMALL.candidates[0]
    bad = {"family": "hist_boosting", "params": {"early_stopping": True}}
    cfg = replace(SMALL, candidates=(bad, good, good, good))
    records = []
    cutoffs = schedule(dataset.train, cfg).forecast_origin.iloc[:2].tolist()
    selected = search(dataset.train, cutoffs, "inner", Designs(cfg), records)
    assert selected["candidate"] == "c001"  # tie resolved by stable candidate ID
    assert len(records) == cfg.trial_budget * 2
    failed = [record for record in records if record["status"] == "failed"]
    assert len(failed) == 2
    assert all("early_stopping" in r["reason"] and np.isnan(r["rmspe"]) for r in failed)
    assert all(r["train_rows"] > 0 and r["seed"] == cfg.seed for r in records)
    out = tmp_path / "failed"
    with pytest.raises(SearchFailure, match="All candidates failed"):
        run_study(dataset.directory, out, replace(cfg, trial_budget=1), tasks=("tuning",))
    assert pd.read_csv(out / "trials.csv").status.eq("failed").all()
    assert json.loads((out / "run_manifest.json").read_text())["status"] == "failed"
    zeros = dataset.train.copy()
    zeros.loc[zeros.Date > cutoffs[-1], "Sales"] = 0
    with pytest.raises(SearchFailure) as exc:
        search(zeros, cutoffs, "undefined", Designs(cfg), [])
    assert exc.value.trials.reason.str.contains("Undefined").sum() == 2


def test_study_cli_and_manifest_preserve_source(dataset, tmp_path):
    config = tmp_path / "study.json"
    config.write_text(json.dumps(SMALL.to_dict()))
    output = tmp_path / "report"
    before = sha256(dataset.directory / "train.csv")
    main(
        [
            "study",
            "--data",
            str(dataset.directory),
            "--config",
            str(config),
            "--output",
            str(output),
        ]
    )
    manifest = json.loads((output / "run_manifest.json").read_text())
    assert manifest["package_version"] == __version__
    assert manifest["tasks"] == list(TASKS)
    assert (
        sha256(dataset.directory / "train.csv") == manifest["input_sha256"]["train.csv"] == before
    )
    for name, digest in manifest["output_sha256"].items():
        assert sha256(output / name) == digest
    assert all(row["last_label"] <= row["fit_cutoff"] for row in manifest["training"])
    assert manifest["seconds"]["fit_seconds"] > 0 and manifest["feature_seconds"] > 0
    report = (output / "report.html").read_text()
    assert "14 days" in report and "SYNTHETIC" in report and "42 days" not in report
    with pytest.raises(ValueError, match="empty directory"):
        run_study(dataset.directory, output, SMALL)
    assert (
        StudyConfig.from_json(Path(__file__).parents[1] / "configs/study_quick.json")
        == StudyConfig()
    )


def test_stress_generator_is_seeded_distinct_and_safe(tmp_path):
    a, b = [generate_demo(tmp_path / name, scenario="stress") for name in ("a", "b")]
    assert sha256(a / "train.csv") == sha256(b / "train.csv")
    data = load_dataset(a)
    assert data.audit["open_with_zero_sales"] > 0
    assert (
        sum(
            row["missing_dates_within_observed_span"]
            for row in data.audit["stores_with_missing_dates"]
        )
        > 15
    )
    assert json.loads((a / "dataset_info.json").read_text())["version"] == __version__
    with pytest.raises(ValueError, match="overwriting"):
        generate_demo(a)
    (b / "dataset_info.json").write_text("{}")
    with pytest.raises(ValueError, match="overwriting"):
        generate_demo(b, scenario="stress")


def test_artifact_version_guard(tmp_path):
    path = tmp_path / "incompatible.joblib"
    joblib.dump({"package_version": "0.1.0"}, path)
    with pytest.raises(ValueError, match="Incompatible artifact"):
        load_bundle(path)
    joblib.dump({"package_version": __version__, "sklearn_version": "0.0"}, path)
    with pytest.raises(ValueError, match="scikit-learn"):
        load_bundle(path)
