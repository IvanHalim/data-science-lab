"""Nested MAE selection and frozen population controls on one audited country panel."""

import hashlib
from time import perf_counter

import numpy as np
import pandas as pd

from . import __version__
from .assessment import BASE, canonical, fingerprint, grid, split_at
from .features import safe_lag_days
from .metrics import score_predictions
from .origins import fit_model, make_future, make_training, retail_design
from .protocol import DAY, cohort, schedule
from .retail_data import CAPABILITIES, COHORT_CUTOFF, REVISION
from .retail_metrics import KEY, REFERENCE

FAMILIES = {"ridge": "ridge_tuned", "hist_boosting": "boost_tuned"}
POPULATIONS = ("positive", "nonnegative")
FIELDS = [*KEY, "target_date", "Sales"]


def _id(*values):
    return hashlib.sha256(canonical(values).encode()).hexdigest()


def historical_predictions(history, future, horizon_days):
    """Two calendar baselines. A historical zero is a valid seasonal prediction."""
    means = future.Country.map(history.groupby("Country").Sales.mean())
    past = future.target_date - safe_lag_days(horizon_days) * DAY
    keys = pd.MultiIndex.from_arrays([future.Country, past])
    lag = history.set_index(["Country", "Date"]).Sales.reindex(keys).to_numpy()
    return {"historical_mean": means.to_numpy(), REFERENCE: np.where(np.isnan(lag), means, lag)}


class RetailStudy:
    """Per-run training cache. Future information and fitted objects are never cached."""

    def __init__(self, frame, cfg, *, cohort_cutoff=COHORT_CUTOFF):
        if cfg.store_limit is not None:
            raise ValueError("The country cohort is frozen in preparation. Leave store_limit null.")
        self.cfg = cfg
        self.frame = cohort(frame[["Date", "Country", "Store", "Sales", "Open"]], cfg)
        self.splits = schedule(self.frame, cfg)
        if pd.Timestamp(cohort_cutoff) > self.splits.forecast_origin.min():
            raise ValueError("Cohort selection must precede all assessment targets")
        if (
            not self.frame.Country.eq(self.frame.Store).all()
            or self.frame.Country.isna().any()
            or self.frame.Open.notna().any()
            or not np.isfinite(self.frame.Sales).all()
            or self.frame.Sales.lt(0).any()
        ):
            raise ValueError("Expected country series, nonnegative values and unknown opening")
        days = (self.frame.Date.max() - self.frame.Date.min()).days + 1
        if len(self.frame) != self.frame.Country.nunique() * days:
            raise ValueError("Expected a complete daily country grid")
        self.contract = dict(
            version=__version__,
            revision=REVISION,
            capabilities=CAPABILITIES,
            cohort_cutoff=str(cohort_cutoff),
            config=cfg.to_dict(),
            key=KEY,
            features="calendar + country + lead + direct history v1",
            calibration="all country-days",
            primary_metric="mae",
        )
        self.cache = {}
        self.training, self.trials, self.selections, self.fits = [], [], [], []
        self.feature_seconds = 0.0

    def training_matrix(self, examples, history, key):
        return retail_design(examples, history, self.cfg.horizon_days)

    def training_data(self, cutoff, population):
        start = perf_counter()
        cfg = self.cfg
        history = self.frame[self.frame.Date <= cutoff]
        key = _id(self.contract, str(cutoff), population, fingerprint(history))
        if key not in self.cache:
            examples, stats = make_training(
                history,
                cutoff,
                horizon_days=cfg.horizon_days,
                stride=cfg.stride,
                max_origins=cfg.max_origins,
                max_training_rows=cfg.max_training_rows,
                seed=cfg.seed,
                population=population,
            )
            x = self.training_matrix(examples, history, key)
            stats["country_count"] = stats.pop("store_count")
            self.training.append(
                dict(
                    design_id=key,
                    fit_cutoff=cutoff,
                    last_label=examples.target_date.max(),
                    predictors=list(x),
                    **stats,
                )
            )
            self.cache[key] = x, examples.Sales
            if len(self.cache) > 4:
                self.cache.pop(next(iter(self.cache)))
        self.feature_seconds += perf_counter() - start
        return key, *self.cache[key]

    def issue(self, origin):
        start = perf_counter()
        history, rows = split_at(self.frame, origin, self.cfg)
        future = make_future(rows, origin, self.cfg.horizon_days)
        known = future.drop(columns="Sales")
        x = retail_design(known, history, self.cfg.horizon_days)
        self.feature_seconds += perf_counter() - start
        return future, x

    def _predict(self, record, spec, cutoff, population, issues, *, quantile=None, history=True):
        """Use a single fitted pipeline on all requested origins. Preserve failed attempts."""
        cfg = self.cfg
        objective = "log" if quantile is None else "sales"
        record.update(
            family=spec["family"],
            params=canonical(spec["params"]),
            population=population,
            objective=objective,
            quantile=quantile,
            history=history,
            fit_cutoff=cutoff,
            seed=cfg.seed,
            status="failed",
            reason="",
            fit_attempted=False,
            fitted=False,
            fit_seconds=0.0,
            predict_seconds=0.0,
        )
        try:
            key, x, y = self.training_data(cutoff, population)
            if not history:
                x = x.loc[:, ~x.columns.str.startswith("sales_")]
            record.update(
                model_id=_id(key, spec, objective, quantile, list(x))[:24],
                design_id=key,
                train_rows=len(y),
                train_zeros=int(y.eq(0).sum()),
                predictors=",".join(x),
            )
            if not isinstance(spec["params"], dict):
                raise ValueError("Expected a parameter object")
            if (
                spec["family"] == "hist_boosting"
                and spec["params"]["max_iter"] != cfg.boosting_iterations
            ):
                raise ValueError("Use boosting_iterations for the common tree count")
            record["fit_attempted"] = True
            start = perf_counter()
            try:
                model = fit_model(
                    x,
                    y,
                    **spec,
                    objective=objective,
                    quantile=quantile,
                    seed=cfg.seed,
                    n_jobs=cfg.n_jobs,
                    population=population,
                )
                record["fitted"] = True
            finally:
                record["fit_seconds"] = perf_counter() - start
            start = perf_counter()
            try:
                predictions = [
                    model.predict(valid[x.columns], future.Open) for future, valid in issues
                ]
            finally:
                record["predict_seconds"] = perf_counter() - start
        except Exception as error:
            record["reason"] = f"{type(error).__name__}: {error}"
            raise
        record["status"] = "ok"
        return predictions

    def search(self, index):
        cfg = self.cfg
        origins = self.splits.forecast_origin.iloc[index - cfg.inner_folds : index]
        name = (
            f"outer_{index - cfg.inner_folds + 1}" if index < len(self.splits) - 2 else "selection"
        )
        totals = {}
        for origin in origins:
            issue = self.issue(origin)
            for candidate, spec, raw in grid(cfg):
                record = dict(search=name, candidate=candidate, forecast_origin=origin)
                self.trials.append(record)
                try:
                    if set(raw) != {"family", "params"}:
                        raise ValueError("Each candidate requires family and params")
                    (pred,) = self._predict(record, spec, origin, "nonnegative", [issue])
                    metrics = score_predictions(issue[0].Sales, pred)
                    if not np.isfinite(metrics["mae"]):
                        raise ValueError("Undefined validation MAE")
                except (ArithmeticError, ValueError, TypeError, MemoryError, RuntimeError) as error:
                    record.update(status="failed", reason=f"{type(error).__name__}: {error}")
                    continue
                record.update(metrics)
                totals.setdefault(candidate, []).append(record)
        choices = []
        for candidate, spec, _ in grid(cfg):
            rows = totals.get(candidate, [])
            if len(rows) == cfg.inner_folds:
                mae = np.average([r["mae"] for r in rows], weights=[r["n_rows"] for r in rows])
                choices.append((mae, candidate, spec))
        selected = {}
        for family, recipe in FAMILIES.items():
            valid = [c for c in choices if c[2]["family"] == family]
            if not valid:
                raise ValueError(f"No complete {family} candidate for {name}. Inspect trials.csv")
            mae, candidate, spec = min(valid)
            self.selections.append(
                dict(
                    search=name,
                    candidate=candidate,
                    recipe=recipe,
                    family=family,
                    mae=mae,
                    params=canonical(spec["params"]),
                    selected_overall=candidate == min(choices)[1],
                    last_validation=origins.iloc[-1] + cfg.horizon_days * DAY,
                )
            )
            selected[recipe] = spec
        return selected

    def _points(self, phase, cutoff, issue, selected):
        future, _ = issue
        origin = future.forecast_origin.iloc[0]
        history = self.frame[self.frame.Date <= origin]
        start = perf_counter()
        baselines = historical_predictions(history, future, self.cfg.horizon_days)
        elapsed = perf_counter() - start
        for name, pred in baselines.items():
            model_id = _id(name, self.contract, fingerprint(history))[:24]
            self.fits.append(
                dict(
                    phase=phase,
                    recipe=name,
                    model_id=model_id,
                    family="baseline",
                    population="nonnegative",
                    forecast_origin=origin,
                    fit_cutoff=origin,
                    train_rows=len(history),
                    train_zeros=int(history.Sales.eq(0).sum()),
                    fit_seconds=0.0,
                    predict_seconds=elapsed if name == REFERENCE else 0.0,
                    fit_attempted=False,
                    fitted=False,
                    status="ok",
                )
            )
            yield future[FIELDS].assign(
                phase=phase,
                recipe=name,
                fit_cutoff=origin,
                model_id=model_id,
                prediction=pred,
            )
        recipes = {
            "ridge_positive": BASE,
            "ridge_nonnegative": BASE,
            "ridge_calendar": BASE,
            **selected,
        }
        for name, spec in recipes.items():
            record = dict(phase=phase, recipe=name, forecast_origin=origin)
            self.fits.append(record)
            population = "positive" if name == "ridge_positive" else "nonnegative"
            (pred,) = self._predict(
                record, spec, cutoff, population, [issue], history=name != "ridge_calendar"
            )
            yield future[FIELDS].assign(
                phase=phase,
                recipe=name,
                fit_cutoff=cutoff,
                model_id=record["model_id"],
                prediction=pred,
            )

    def _quantiles(self, cutoff, calibration, final):
        cfg = self.cfg
        spec = dict(family="hist_boosting", params={"max_iter": cfg.boosting_iterations})
        levels = {"q_low": cfg.alpha / 2, "q_median": 0.5, "q_high": 1 - cfg.alpha / 2}
        for population in POPULATIONS:
            earlier = calibration[0][FIELDS].assign(phase="calibration")
            later = final[0][FIELDS].assign(phase="final")
            ids = []
            for name, level in levels.items():
                record = dict(
                    phase="frozen",
                    recipe=name,
                    forecast_origin=cutoff,
                    final_origin=final[0].forecast_origin.iloc[0],
                )
                self.fits.append(record)
                earlier[name], later[name] = self._predict(
                    record, spec, cutoff, population, [calibration, final], quantile=level
                )
                ids.append(record["model_id"])
            yield pd.concat([earlier, later]).assign(
                population=population, model_id="+".join(ids), fit_cutoff=cutoff
            )

    def forecast(self):
        points = []
        for row in self.splits.query("role == 'outer'").itertuples():
            selected = self.search(row.block)
            issue = self.issue(row.forecast_origin)
            points.extend(self._points("development", row.forecast_origin, issue, selected))
        selected = self.search(len(self.splits) - 2)
        cutoff, origin = self.splits.forecast_origin.iloc[-2:]
        calibration, final = self.issue(cutoff), self.issue(origin)
        points.extend(self._points("final", cutoff, final, selected))
        quantiles = list(self._quantiles(cutoff, calibration, final))
        return pd.concat(points, ignore_index=True), pd.concat(quantiles, ignore_index=True)
