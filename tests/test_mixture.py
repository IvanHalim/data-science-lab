"""Synthetic checks of a mass at zero and a conditional lognormal law."""

from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from data_science_lab.mixture import fit_two_part, mixture_cdf, mixture_mean, mixture_quantile


def test_atom_at_zero_and_positive_point_mass_are_inclusive():
    params = (0.25, np.log(100), 0)
    assert mixture_mean(*params) == pytest.approx(25)
    np.testing.assert_allclose(
        mixture_cdf([-1, 0, 99, 100, np.inf], *params), [0, 0.75, 0.75, 1, 1]
    )
    np.testing.assert_allclose(
        mixture_quantile([0, 0.5, 0.75, np.nextafter(0.75, 1), 0.95, 1], *params),
        [0, 0, 0, 100, 100, 100],
    )
    # log(exp(mu)) can round *below* mu. A returned point mass still counts as a hit.
    assert mixture_cdf(np.exp(0.01), 0.25, 0.01, 0) == 1


def test_continuous_component_uses_a_shifted_level_not_a_scaled_value():
    p, mu, sigma = 0.8, np.log(100), 0.7
    # P(Y=0) = .2, so the unconditional 40th, 60th and 80th percentiles
    # correspond to the positive law's 25th, 50th and 75th percentiles.
    levels = np.array([0.4, 0.6, 0.8])
    expected = [100 * np.exp(sigma * NormalDist().inv_cdf(t)) for t in [0.25, 0.5, 0.75]]
    actual = mixture_quantile(levels, p, mu, sigma)
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(mixture_cdf(actual, p, mu, sigma), levels)
    assert mixture_quantile(0.2, p, mu, sigma) == 0
    assert mixture_mean(p, mu, sigma) == pytest.approx(80 * np.exp(sigma**2 / 2))
    naive = p * mixture_quantile(levels, 1, mu, sigma)
    assert not np.isclose(naive, actual).any()


def test_broadcasting_monotonicity_and_extreme_probabilities():
    p = np.array([0.0, 0.5, 1.0])
    levels = np.array([0.0, 1e-20, 0.05, 0.5, 0.95, 1.0])[:, None]
    values = mixture_quantile(levels, p, 0, 1)
    assert values.shape == (6, 3) and (values >= 0).all()
    assert (np.diff(values, axis=0) >= 0).all()
    assert (values[:, 0] == 0).all()
    assert values[3, 1] == 0 and values[3, 2] == 1
    assert np.isposinf(values[-1, 1:]).all()
    assert np.isposinf(mixture_quantile(1, 1e-20, 0, 1))
    assert mixture_quantile(1, 1e-20, 0, 0) == 1
    assert values[1, 2] > 0
    np.testing.assert_allclose(mixture_cdf(values[1, 2], 1, 0, 1), 1e-20, atol=0)
    np.testing.assert_allclose(mixture_cdf(0, p, 0, 1), 1 - p)
    np.testing.assert_allclose(mixture_mean(p, 0, 1), p * np.exp(0.5))


def test_invalid_parameters_and_labels_fail_explicitly():
    for params in [(-0.01, 0, 1), (1.01, 0, 1), (np.nan, 0, 1), (1, np.inf, 1), (1, 0, -1)]:
        with pytest.raises(ValueError):
            mixture_mean(*params)
    for level in [np.nan, -0.1, 1.1]:
        with pytest.raises(ValueError):
            mixture_quantile(level, 0.5, 0, 1)
    with pytest.raises(ValueError):
        mixture_cdf(np.nan, 0.5, 0, 1)
    x = pd.DataFrame({"lead": [1, 2]})
    for bad in ([1], [1, -1], [1, np.inf], [0, np.nan]):
        with pytest.raises(ValueError):
            fit_two_part(x, bad, params={})
    with pytest.raises(ValueError):
        fit_two_part(x, [1, 2], params={}, min_positive_keys=0)


def test_contrasting_series_are_learnable_with_separate_frozen_encoders():
    # Country is the only signal. No positive training observation belongs to quiet.
    x = pd.DataFrame({"Country": np.repeat(["quiet", "some", "busy"], 80), "horizon_day": 1.0})
    y = np.r_[np.zeros(80), np.tile([10.0, 0.0], 40), np.full(80, 100.0)]
    future = pd.DataFrame({"Country": ["quiet", "some", "busy", "unseen"], "horizon_day": 1.0})
    records = []
    model = fit_two_part(x, y, params={"max_iter": 30}, seed=19, records=records)
    assert [r["train_rows"] for r in records] == [240, 120]
    assert [r["train_zeros"] for r in records] == [120, 0]
    assert all(r["fitted"] and r["fallback"] == "none" for r in records)
    predicted = model.predict(future)
    assert 0 <= predicted.p_active[0] < predicted.p_active[1] < predicted.p_active[2] <= 1
    assert predicted.q_median[0] == 0 < predicted.q_median[2]
    assert predicted.positive_median[2] > predicted.positive_median[1]
    assert np.isfinite(predicted.to_numpy()).all()
    # The scale uses only positive log residuals, with divisor n.
    active = y > 0
    errors = np.log(y[active]) - model.parameters(x.loc[active]).log_location.to_numpy()
    assert model.scale == pytest.approx(np.sqrt(np.mean(errors**2)))
    again = fit_two_part(x, y, params={"max_iter": 30}, seed=19)
    pd.testing.assert_frame_equal(predicted, again.predict(future))
    for part, categories in [
        ("classifier", ["busy", "quiet", "some"]),
        ("regressor", ["busy", "some"]),
    ]:
        prep = getattr(model, part)["preprocess"]
        fitted = prep.named_transformers_["categorical"].categories_[0]
        assert fitted.tolist() == categories and np.isnan(prep.transform(future)[-1, -1])
        np.testing.assert_array_equal(
            prep.transform(future), getattr(again, part)["preprocess"].transform(future)
        )
    pd.testing.assert_frame_equal(predicted.iloc[:3], model.predict(future.iloc[:3]))


def test_single_activity_class_handles_no_positive_support_and_exact_fit_threshold():
    x = pd.DataFrame({"horizon_day": np.arange(20)})
    records = []
    inactive = fit_two_part(x, np.zeros(20), params={}, records=records)
    assert inactive.classifier is inactive.regressor is None
    assert [r["fallback"] for r in records] == ["one_class", "no_positive_support"]
    assert not any(r["fit_attempted"] for r in records)
    out = inactive.predict(x)
    assert out.positive_median.isna().all()
    assert out[["p_active", "q_low", "q_median", "q_high", "mixture_mean"]].eq(0).all().all()
    records = []
    active = fit_two_part(x, np.arange(1, 21), params={"max_iter": 2}, records=records)
    assert active.classifier is None and active.regressor is not None
    assert [r["fit_attempted"] for r in records] == [False, True]
    out = active.predict(x)
    assert out.p_active.eq(1).all() and out.q_low.gt(0).all()
    np.testing.assert_allclose(out.q_median, out.positive_median)


@pytest.mark.parametrize("positives", [[9.0], [1.0, 9.0], list(range(1, 20))])
def test_few_positive_keys_use_constant_log_location_and_population_scale(positives):
    y = np.r_[np.zeros(40), positives]
    x = pd.DataFrame({"horizon_day": np.arange(len(y))})
    records = []
    model = fit_two_part(x, y, params={"max_iter": 2}, records=records)
    assert model.classifier is not None and model.regressor is None
    assert records[1]["fallback"] == "constant_log" and not records[1]["fit_attempted"]
    assert model.scale == pytest.approx(np.log(positives).std(ddof=0))
    out = model.predict(x)
    np.testing.assert_allclose(out.positive_median, np.exp(np.log(positives).mean()))
    assert out.log_location.nunique() == 1
    assert np.isfinite(out.to_numpy()).all()
