"""Pre-specified development stresses. No tuning or calibration on the stressed stores."""

from time import perf_counter

import numpy as np
import pandas as pd

from .assessment import BASE, canonical, fit_predict, forecast_rows, issue, split_at
from .experiments import error_slices
from .origins import GROUPS
from .protocol import DAY

SCENARIOS = {
    "observed": "Frozen direct Ridge with observed history and supplied target plans.",
    "history_gap": "Remove the last seven calendar days of observations at issue time only.",
    "unknown_open": "Suppress every Open flag, including closures. Assume possibly open.",
    "wrong_promo": "Invert each target Promo bit, keeping outcomes and other plans fixed.",
    "level_shift": "Multiply sales labels by 1.5 after issuance. Same predictions.",
    "promo_permuted": "Seeded within-target-date permutation of Promo across stores, rebuilding interactions.",
    "with_history": "Evaluate only the highest fifth of active store IDs (at least one), retaining their history.",
    "cold": "Refit without those stores at any date. Supply metadata and future plans alone.",
}


def diagnostics(predictions):
    data = predictions.copy()
    data["target_scale"] = pd.cut(
        data.Sales,
        [-1, 0, 2500, 7500, np.inf],
        labels=["zero", "(0, 2500]", "(2500, 7500]", ">7500"],
    ).astype(str)
    return error_slices(
        data, ("Store", "StoreType", "Promo", "horizon_week", "target_scale", "history_missing")
    )


def stress(frame, cutoff, designs, comparisons):
    cfg = designs.cfg
    history, rows = split_at(frame, cutoff, cfg)
    ids = sorted(set(rows.Store))
    if len(ids) < 2:
        raise ValueError("Cold start requires at least two stores in each assessment block")
    held = ids[-max(1, len(ids) // 5) :]
    mask = rows.Store.isin(held).to_numpy()
    base = designs.prepare(history, rows, cutoff)
    record = dict(
        family="ridge",
        params=canonical(BASE["params"]),
        objective="log",
        strategy="direct",
        groups=",".join(GROUPS),
    )
    model, pred = fit_predict(base, cfg, BASE, record)
    observed = forecast_rows(base.future, base.x, pred)
    comparisons.add("robustness", "observed", observed, record)
    reused = {**record, "fit_seconds": 0.0, "predict_seconds": 0.0}
    comparisons.add(
        "robustness", "level_shift", observed.assign(Sales=observed.Sales * 1.5), reused
    )
    rng = np.random.default_rng(cfg.seed)
    shuffled = rows.groupby("Date").Promo.transform(lambda p: rng.permutation(p.to_numpy()))
    for name, available, plans in [
        ("history_gap", history[history.Date <= cutoff - 7 * DAY], rows),
        ("unknown_open", history, rows.assign(Open=np.nan)),
        ("wrong_promo", history, rows.assign(Promo=1 - rows.Promo)),
        ("promo_permuted", history, rows.assign(Promo=shuffled)),
    ]:
        start = perf_counter()
        future, x = issue(available, plans, cutoff, cfg)
        designs.feature_seconds += perf_counter() - start
        start = perf_counter()
        pred = model.predict(x, future.Open)
        timing = {**reused, "predict_seconds": perf_counter() - start}
        comparisons.add("robustness", name, forecast_rows(future, x, pred), timing)

    comparisons.add("cold_start", "with_history", observed[mask].reset_index(drop=True), reused)
    cold = designs.prepare(history[~history.Store.isin(held)], rows[mask], cutoff)
    if not cold.x.sales_count_28.eq(0).all():
        raise AssertionError("Held stores must have no sales history")
    record = record.copy()
    _, pred = fit_predict(cold, cfg, BASE, record)
    comparisons.add("cold_start", "cold", forecast_rows(cold.future, cold.x, pred), record)
    return {"forecast_origin": str(cutoff.date()), "held_out": [int(store) for store in held]}
