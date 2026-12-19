"""Small artificial panels test the protocol independently of the real study's ranking."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from data_science_lab import retail_run, retail_study
from data_science_lab.cli import main
from data_science_lab.experiments import sha256, write_json
from data_science_lab.origins import fit_model, make_future, make_training, retail_design
from data_science_lab.protocol import DAY, StudyConfig
from data_science_lab.retail_metrics import retail_scores
from data_science_lab.retail_study import RetailStudy, historical_predictions

CFG = StudyConfig(
    horizon_days=8,
    inner_folds=2,
    outer_folds=2,
    min_train_days=30,
    stride=4,
    max_origins=8,
    max_training_rows=85,
    boosting_iterations=3,
    trial_budget=3,
    min_group_size=4,
)


def panel():
    dates = pd.date_range("2020-02-15", periods=115)
    f = pd.MultiIndex.from_product([dates, ["A", "B"]], names=["Date", "Country"]).to_frame(
        index=False
    )
    f["Store"] = f.Country
    f["Open"] = np.nan
    f["Sales"] = np.random.default_rng(19).integers(0, 5, size=len(f)).astype(float) ** 2
    return f


def test_eligible_keys_known_closures_and_percentage_weights():
    frame = panel().query("Country=='A'").head(9).reset_index(drop=True)
    frame["Sales"] = [11, 12, 13, 4, 0, 0, 0, 5, 500]
    frame["Open"] = [1, 1, 1, 1, 0, 1, np.nan, np.nan, 1]
    options = dict(horizon_days=5, stride=5, max_origins=1, max_training_rows=500, seed=9)
    fit_at = frame.Date.iloc[7]
    pos, _ = make_training(frame, fit_at, **options)
    all_days, stats = make_training(frame, fit_at, population="nonnegative", **options)
    assert pos.horizon_day.tolist() == [1, 5]
    assert all_days.horizon_day.tolist() == [1, 3, 4, 5]
    assert all_days.Sales.tolist() == [4, 0, 0, 5] and stats["fitted_zeros"] == 2
    assert all_days.target_date.max() == fit_at
    x = retail_design(all_days, frame, 5)
    with pytest.raises(ValueError, match="positive"):
        fit_model(x, all_days.Sales)
    with pytest.raises(ValueError, match="positive"):
        fit_model(x, [1] * 4, population="nonnegative", objective="relative")
    for objective in ("sales", "log"):
        fit = fit_model(x, all_days.Sales, objective=objective, population="nonnegative")
        y = fit.predict(x, [0, 1, 1, np.nan])
        assert y[0] == 0 and np.isfinite(y).all() and (y[1:] > 0).all()
    with pytest.raises(ValueError, match="population"):
        make_training(frame, fit_at, population="closed", **options)


def test_country_design_missing_history_and_absent_operational_inputs():
    f = panel().query("Country=='A'").reset_index(drop=True)
    origin = f.Date.iloc[40]
    future = make_future(f.iloc[41:49], origin, 8)
    x = retail_design(future, f, 8)
    edited = f.copy()
    edited.loc[f.Date > origin, "Sales"] = 10**8
    altered = future.assign(
        Sales=9, Promo=0, Open=0, StateHoliday="a", Customers=3, raw_lines=8, Quantity=200, Price=50
    )
    pd.testing.assert_frame_equal(x, retail_design(altered, edited, 8))
    assert not {
        "Promo",
        "Open",
        "OpenMissing",
        "Store",
        "StateHoliday",
        "Price",
        "raw_lines",
        "Sales",
    } & set(x)
    assert x.sales_lag.eq(f.Sales.iloc[40]).all()
    gap = retail_design(future, f[f.Date != origin], 8)
    assert gap.sales_lag.isna().all() and gap.sales_count_28.eq(27).all()
    assert gap.sales_lag_plus_7.eq(f.Sales.iloc[33]).all()
    h = f[f.Date <= origin].copy()
    h.loc[h.Date == origin - 13 * DAY, "Sales"] = 0
    # L = 14 for a horizon of eight. A zero stays zero and only a missing lag falls back.
    base = historical_predictions(h[h.Date != origin - 12 * DAY], future, 8)
    assert base["seasonal_naive"][0] == 0
    assert base["seasonal_naive"][1] == base["historical_mean"][1] > 0
    with pytest.raises(ValueError, match="unknown opening"):
        RetailStudy(panel().assign(Open=1), CFG)
    with pytest.raises(ValueError, match="cohort|Cohort"):
        RetailStudy(panel(), CFG, cohort_cutoff="2021-01-01")


def test_cache_protects_information_cutoff_and_training_contract():
    f = panel()
    study = RetailStudy(f, CFG)
    cutoff = study.splits.forecast_origin.iloc[0]
    key, before, label = study.training_data(cutoff, "nonnegative")
    assert len(before) == CFG.max_training_rows and label.eq(0).any()

    def identity(data, config=CFG, population="nonnegative", **kwargs):
        return RetailStudy(data, config, **kwargs).training_data(cutoff, population)[0]

    modified = f.copy()
    modified.loc[f.Date > cutoff, "Sales"] = 999
    assert key == identity(modified)
    assert key != identity(f, population="positive")
    assert key != identity(f, replace(CFG, seed=23))
    assert key != identity(f, cohort_cutoff="2020-02-24")
    assert key != identity(f.assign(Sales=f.Sales + 1))
    assert key != study.training_data(cutoff + DAY, "nonnegative")[0]
    pd.testing.assert_frame_equal(
        before, RetailStudy(modified, CFG).training_data(cutoff, "nonnegative")[1]
    )


def test_mutation_invariance_and_frozen_calibration():
    f = panel()
    original = RetailStudy(f, CFG)
    cal, final = original.splits.forecast_origin.iloc[-2:]
    points, bands = original.forecast()
    assert len(original.trials) == (CFG.outer_folds + 1) * CFG.inner_folds * CFG.trial_budget
    assert all(r["last_label"] <= r["fit_cutoff"] for r in original.training)
    selected = pd.DataFrame(original.selections)
    assert selected.groupby("search").selected_overall.sum().eq(1).all()
    assert pd.to_datetime(selected.last_validation).max() == cal
    assert points.groupby(["phase", "recipe"]).size().nunique() == 2
    scores = retail_scores(points, bands, CFG)
    for cutoff in (final, cal):
        edited = f.copy()
        edited.loc[f.Date > cutoff, "Sales"] += 999
        changed = RetailStudy(edited, CFG)
        p, q = changed.forecast()
        pd.testing.assert_frame_equal(selected, pd.DataFrame(changed.selections))
        assert [r["model_id"] for r in original.trials] == [r["model_id"] for r in changed.trials]
        pd.testing.assert_frame_equal(
            points.query("phase=='development'"), p.query("phase=='development'")
        )
        recalculated = retail_scores(p, q, CFG)
        if cutoff == final:
            for a, b in [(points, p), (bands, q), (scores["bounds"], recalculated["bounds"])]:
                pd.testing.assert_frame_equal(a.drop(columns="Sales"), b.drop(columns="Sales"))
            pd.testing.assert_frame_equal(scores["corrections"], recalculated["corrections"])
        else:
            assert q.model_id.equals(bands.model_id)
            assert not recalculated["corrections"].adjustment.equals(
                scores["corrections"].adjustment
            )
            assert not original.issue(final)[1].equals(changed.issue(final)[1])
            assert not p.prediction.equals(points.prediction)


def test_bounded_search_records_resource_failure_and_rejects_incomplete_family(monkeypatch):
    real_fit = retail_study.fit_model

    def limited(*args, **kwargs):
        if kwargs["params"].get("alpha") == 2:
            raise MemoryError("fixture budget")
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(retail_study, "fit_model", limited)
    s = RetailStudy(panel(), CFG)
    recipes = s.search(CFG.inner_folds)
    assert recipes["ridge_tuned"]["params"]["alpha"] == 80
    assert len(s.trials) == 6
    failures = [r for r in s.trials if r["status"] == "failed"]
    assert len(failures) == 2 and all("MemoryError" in r["reason"] for r in failures)
    assert all(r["fit_attempted"] and not r["fitted"] for r in failures)


def test_study_replay_failure_log_and_overwrite_guards(tmp_path, monkeypatch):
    # Only the source reader is replaced. This exercises the CLI without downloading anything.
    data = tmp_path / "fixture"
    data.mkdir()
    frame = panel()
    audit = dict(
        cohort_cutoff="2020-03-01",
        cohort=["A", "B"],
        countries=[{"Country": "A"}, {"Country": "B"}],
        retrieval={"fixture": True},
        target="fixture",
    )
    frame.to_csv(data / "daily.csv", index=False)
    write_json(data / "data_audit.json", audit)
    monkeypatch.setattr(retail_run, "load_retail", lambda _: (frame, audit))
    old = sha256(data / "daily.csv")
    out = tmp_path / "study"
    cfg = tmp_path / "config.json"
    write_json(cfg, CFG.to_dict())
    main(
        [
            "study",
            "--data",
            str(data),
            "--source",
            "retail",
            "--config",
            str(cfg),
            "--output",
            str(out),
        ]
    )
    assert sha256(data / "daily.csv") == old
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["completed_fits"] == 18 + 15 + 6
    assert manifest["failed_records"] == 0 and manifest["status"] == "complete"
    assert all(sha256(out / name) == digest for name, digest in manifest["output_sha256"].items())
    replay = tmp_path / "replay"
    main(["rescore", "--data", str(out), "--output", str(replay)])
    assert all(json.loads((replay / "replay.json").read_text())["identical"].values())
    with pytest.raises(ValueError, match="empty directory"):
        retail_run.run_retail(data, out, CFG)
    with pytest.raises(ValueError, match="separate"):
        retail_run.rescore(out, out / "another")
    (out / "predictions.csv").write_text("modified")
    with pytest.raises(ValueError, match="hash mismatch"):
        retail_run.rescore(out, tmp_path / "invalid")
    failed = tmp_path / "failed"
    bad = {"family": "hist_boosting", "params": {"early_stopping": True}}
    with pytest.raises(ValueError, match="No complete hist_boosting"):
        retail_run.run_retail(data, failed, replace(CFG, candidates=(*CFG.candidates[:2], bad)))
    info = json.loads((failed / "run_manifest.json").read_text())
    assert (
        info["status"] == "failed" and info["search_failures"] == 2 and info["completed_fits"] == 4
    )
    assert pd.read_csv(failed / "trials.csv").reason.str.contains("early_stopping").sum() == 2
    assert not (failed / "pooled.csv").exists()
