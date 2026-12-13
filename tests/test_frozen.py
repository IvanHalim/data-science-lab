"""Protect each stage separately, allowing history to advance between issuances."""

import pandas as pd

from data_science_lab.origins import KEY
from data_science_lab.protocol import schedule
from data_science_lab.study import StudyConfig, analyze

ISSUED = KEY + [
    "target_date",
    "model_id",
    "fit_cutoff",
    "prediction",
    "q_low",
    "q_median",
    "q_high",
]


def test_frozen_fits_and_separate_calibration_and_evaluation_labels(dataset):
    cfg = StudyConfig(
        horizon_days=14,
        outer_folds=1,
        inner_folds=1,
        trial_budget=3,
        boosting_iterations=5,
        stride=7,
        max_origins=8,
    )
    frame = dataset.train
    plan = schedule(frame, cfg).set_index("role")

    def run(perturb=None):
        data = frame.copy()
        if perturb:
            block = plan.loc[perturb]
            data.loc[data.Date.between(block.start, block.end), "Sales"] *= 2
        return analyze(data, cfg, tasks=("intervals",))

    original = run()
    different_test = run("final")
    different_cal = run("calibration")
    cal, final = original["calibration"], original["bounds"]
    assert cal.target_date.max() == final.forecast_origin.min()
    assert pd.to_datetime(cal.fit_cutoff).eq(plan.loc["calibration", "forecast_origin"]).all()
    assert pd.to_datetime(final.fit_cutoff).eq(plan.loc["calibration", "forecast_origin"]).all()
    assert cal.model_id.notna().all() and set(cal.model_id) == set(final.model_id)

    def frozen_metadata(result):
        # Compare the recorded design, cutoff and recipe for all four fits, excluding timings.
        return [
            {key: value for key, value in spec.items() if not key.endswith("_seconds")}
            for spec in result["frozen_models"]
        ]

    assert len(frozen_metadata(original)) == 4
    for modified in (different_test, different_cal):
        # Neither block participates in development selection or point/quantile fitting.
        pd.testing.assert_frame_equal(original["selections"], modified["selections"])
        assert frozen_metadata(original) == frozen_metadata(modified)
        pd.testing.assert_frame_equal(cal[ISSUED], modified["calibration"][ISSUED])
        pd.testing.assert_frame_equal(
            final[["model_id", "fit_cutoff"]], modified["bounds"][["model_id", "fit_cutoff"]]
        )

    # With the final inputs fixed, changing evaluation labels can only affect diagnostics.
    endpoints = final.filter(regex=r"_(lower|upper)$").columns.tolist()
    assert len(endpoints) == 6
    pd.testing.assert_frame_equal(
        final[ISSUED + endpoints], different_test["bounds"][ISSUED + endpoints]
    )
    assert not original["interval_metrics"].equals(different_test["interval_metrics"])

    # Calibration outcomes determine the correction and are valid new historical inputs.
    assert original["interval_info"]["adjustment"] != different_cal["interval_info"]["adjustment"]
    assert not final.prediction.equals(different_cal["bounds"].prediction)
