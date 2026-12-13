"""Paired development stresses with a frozen predictor and one cold-start refit."""

import numpy as np
import pandas as pd
import pytest

from data_science_lab import robustness
from data_science_lab.assessment import issue, split_at
from data_science_lab.origins import KEY
from data_science_lab.protocol import DAY, StudyConfig, schedule
from data_science_lab.study import analyze

CFG = StudyConfig(horizon_days=14, outer_folds=1, inner_folds=1, stride=7, max_origins=8)
KEYS = [*KEY, "target_date"]


@pytest.fixture
def run_stress(monkeypatch):
    """Inspect the actual inputs and fitted preprocessing without replacing the estimator."""
    fit = robustness.fit_predict
    fits = []

    def observed_fit(block, *args, **kwargs):
        model, pred = fit(block, *args, **kwargs)
        fits.append((block, model))
        return model, pred

    monkeypatch.setattr(robustness, "fit_predict", observed_fit)

    def run(frame):
        fits.clear()
        result = analyze(frame, CFG, tasks=("robustness",))
        forecasts = {
            name: group.reset_index(drop=True)
            for name, group in result["predictions"].groupby("recipe")
        }
        assert len(fits) == 2  # Full cohort and cold start. Every other case reuses a fit.
        return result, forecasts, fits.copy()

    return run


def test_frozen_stresses_separate_corrupted_inputs_from_changed_outcomes(dataset, run_stress):
    original = dataset.train.copy()
    result, forecasts, fits = run_stress(dataset.train)
    pd.testing.assert_frame_equal(dataset.train, original)
    block, frozen = fits[0]
    scores = result["scores"].set_index("recipe")
    observed = forecasts["observed"]
    cutoff = observed.forecast_origin.iloc[0]
    history, future = split_at(original, cutoff, CFG)
    assert set(forecasts) == set(robustness.SCENARIOS)
    assert scores.loc[scores.experiment == "robustness", "design_id"].eq(block.key).all()
    assert scores.fit_cutoff.eq(cutoff).all()
    for name in scores.index[scores.experiment == "robustness"]:
        candidate = forecasts[name]
        pd.testing.assert_frame_equal(observed[KEYS], candidate[KEYS])
        if name != "level_shift":
            pd.testing.assert_series_equal(observed.Sales, candidate.Sales)

    shifted = forecasts["level_shift"]
    np.testing.assert_array_equal(shifted.prediction, observed.prediction)
    np.testing.assert_allclose(shifted.Sales, 1.5 * observed.Sales)
    assert forecasts["history_gap"].history_missing.all()
    assert not observed.history_missing.any()

    closed = observed.Open.eq(0)
    assert closed.any() and observed.prediction[closed].eq(0).all()
    assert forecasts["unknown_open"].Open.isna().all()
    assert forecasts["unknown_open"].prediction[closed].gt(0).any()
    assert forecasts["wrong_promo"].Promo.eq(1 - observed.Promo).all()
    shuffled = forecasts["promo_permuted"]
    assert shuffled.Promo.ne(observed.Promo).any()
    pd.testing.assert_series_equal(
        shuffled.groupby("target_date").Promo.sum(),
        observed.groupby("target_date").Promo.sum(),
    )

    # Replay with the original frozen fit. Check the predictor actually received each
    # altered plan and all derived interactions, including when a true closure was hidden.
    for name, available, plans in (
        ("history_gap", history[history.Date <= cutoff - 7 * DAY], future),
        ("unknown_open", history, future.assign(Open=np.nan)),
        ("wrong_promo", history, future.assign(Promo=1 - future.Promo)),
        ("promo_permuted", history, future.assign(Promo=shuffled.Promo.to_numpy())),
    ):
        issued, x = issue(available, plans, cutoff, CFG)
        np.testing.assert_allclose(frozen.predict(x, issued.Open), forecasts[name].prediction)

    # Every dimension partitions the same scored cohort, including zero-sales rows.
    slices = result["development_slices"]
    assert set(slices.dimension) == {
        "Store",
        "StoreType",
        "Promo",
        "horizon_week",
        "target_scale",
        "history_missing",
    }
    for (recipe, _), rows in slices.groupby(["recipe", "dimension"]):
        assert rows.n_rows.sum() == scores.loc[recipe, "n_rows"]
        assert rows.n_positive.sum() == scores.loc[recipe, "n_positive"]


def test_cold_fit_and_history_exclude_held_stores_at_every_date(dataset, run_stress):
    result, before, fits = run_stress(dataset.train)
    held = result["excluded_stores"][0]["held_out"]
    cold = before["cold"]
    assert set(cold.Store) == set(held) == {4}
    pd.testing.assert_frame_equal(cold[KEYS], before["with_history"][KEYS])
    train, model = fits[1]
    assert set(train.train.Store.astype(int)).isdisjoint(held)
    assert train.x.sales_count_28.eq(0).all()
    assert train.x[["sales_lag", "sales_mean_28", "sales_age", "promo_level"]].isna().all().all()
    assert cold.history_missing.all() and not before["with_history"].history_missing.any()

    # Even changing every held store's historical AND evaluation labels must leave
    # its no-history training population, learned aggregates and forecasts untouched.
    mutated = dataset.train.copy()
    mutated.loc[mutated.Store.isin(held), "Sales"] *= 2
    _, after, changed = run_stress(mutated)
    other_train, other_model = changed[1]
    pd.testing.assert_frame_equal(train.train, other_train.train)
    pd.testing.assert_series_equal(train.y, other_train.y)
    pd.testing.assert_frame_equal(train.x, other_train.x)
    for fitted in (model, other_model):
        categories = fitted.pipeline["preprocess"].named_transformers_["categorical"].categories_
        assert set(categories[0]).isdisjoint(map(str, held))
    scaler = model.pipeline["preprocess"].named_transformers_["numeric"]["scale"]
    other_scaler = other_model.pipeline["preprocess"].named_transformers_["numeric"]["scale"]
    np.testing.assert_array_equal(scaler.mean_, other_scaler.mean_)
    np.testing.assert_array_equal(
        model.pipeline["model"].coef_, other_model.pipeline["model"].coef_
    )
    np.testing.assert_array_equal(cold.prediction, after["cold"].prediction)
    np.testing.assert_allclose(after["cold"].Sales, 2 * cold.Sales)
    pd.testing.assert_series_equal(before["promo_permuted"].Promo, after["promo_permuted"].Promo)


def test_cold_start_requires_two_active_stores(dataset):
    frame = dataset.train.copy()
    outer = schedule(frame, CFG).query("role == 'outer'").iloc[0]
    one_store = frame.loc[~frame.Date.between(outer.start, outer.end) | frame.Store.eq(1)]
    with pytest.raises(ValueError, match="at least two stores"):
        analyze(one_store, CFG, tasks=("robustness",))
