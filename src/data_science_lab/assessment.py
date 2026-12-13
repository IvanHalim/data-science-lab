"""Fold-local designs, bounded grid search and paired forecast comparisons."""

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from . import __version__
from .metrics import score_predictions
from .origins import GROUPS, KEY, design, fit_model, make_future, make_training, select_groups
from .protocol import DAY

BASE = {"family": "ridge", "params": {"alpha": 20.0}}
REFERENCES = {
    "ablation": "full",
    "strategy": "direct",
    "objective": "log",
    "tuning": "nested",
    "robustness": "observed",
    "cold_start": "with_history",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def fingerprint(frame):
    h = hashlib.sha256(str(list(frame.dtypes.items())).encode())
    h.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
    return h.hexdigest()


def cache_key(history, cutoff, cfg, strategy):
    """Only training designs are memoized. No fitted pipeline or future is cached."""
    observed = history if history.Date.max() <= cutoff else history.loc[history.Date <= cutoff]
    identity = [__version__, cfg.to_dict(), str(cutoff), strategy, GROUPS, fingerprint(observed)]
    return hashlib.sha256(canonical(identity).encode()).hexdigest()


@dataclass
class Design:
    train: pd.DataFrame
    y: pd.Series
    future: pd.DataFrame
    x: pd.DataFrame
    key: str


class Designs:
    """A small per-analysis LRU. Shared matrices precede all learned transformations."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.cache = OrderedDict()
        self.records = []
        self.feature_seconds = 0.0

    def prepare(self, history, rows, cutoff, strategy="direct"):
        start = perf_counter()
        cfg = self.cfg
        if history.Date.max() > cutoff:
            history = history.loc[history.Date <= cutoff]
        key = cache_key(history, cutoff, cfg, strategy)
        if key not in self.cache:
            examples, stats = make_training(
                history,
                cutoff,
                horizon_days=cfg.horizon_days,
                stride=cfg.stride,
                max_origins=cfg.max_origins,
                max_training_rows=cfg.max_training_rows,
                seed=cfg.seed,
            )
            train = design(examples, history, cfg.horizon_days, strategy)
            self.cache[key] = train, examples.Sales
            if len(self.cache) > 3:
                self.cache.popitem(last=False)
            self.records.append(
                dict(
                    design_id=key,
                    fit_cutoff=str(cutoff.date()),
                    strategy=strategy,
                    last_label=str(examples.target_date.max().date()),
                    **stats,
                )
            )
        self.cache.move_to_end(key)
        train, y = self.cache[key]
        future, x = issue(history, rows, cutoff, cfg, strategy)
        self.feature_seconds += perf_counter() - start
        return Design(train, y, future, x, key)

    def block(self, frame, cutoff, strategy="direct"):
        history, rows = split_at(frame, cutoff, self.cfg)
        return self.prepare(history, rows, cutoff, strategy)


def split_at(frame, cutoff, cfg):
    history = frame[frame.Date <= cutoff]
    future = frame[(frame.Date > cutoff) & (frame.Date <= cutoff + DAY * cfg.horizon_days)]
    return history, future


def issue(history, rows, origin, cfg, strategy="direct"):
    future = make_future(rows, origin, cfg.horizon_days)
    # Never pass evaluation labels to a feature builder, even though it also uses an allowlist.
    known = future.drop(columns=["Sales", "Customers", "Id"], errors="ignore")
    available = history if history.Date.max() <= origin else history[history.Date <= origin]
    x = design(known, available, cfg.horizon_days, strategy)
    return future, x


def fit_predict(block, cfg, recipe, record, *, groups=GROUPS, objective="log", quantile=None):
    """Update a mutable timing record even when a trial raises an exception."""
    train = select_groups(block.train, groups)
    valid = select_groups(block.x, groups)
    record.update(train_rows=len(train), design_id=block.key, fit_seconds=0.0, predict_seconds=0.0)
    start = perf_counter()
    try:
        model = fit_model(
            train,
            block.y,
            **recipe,
            objective=objective,
            seed=cfg.seed,
            n_jobs=cfg.n_jobs,
            quantile=quantile,
        )
    finally:
        record["fit_seconds"] = perf_counter() - start
    start = perf_counter()
    try:
        pred = model.predict(valid, block.future.Open)
    finally:
        record["predict_seconds"] = perf_counter() - start
    return model, pred


class SearchFailure(ValueError):
    def __init__(self, search, trials):
        self.trials = pd.DataFrame(trials)
        super().__init__(f"All candidates failed in {search}. Last reason: {trials[-1]['reason']}")


def grid(cfg):
    for i, spec in enumerate(cfg.candidates[: cfg.trial_budget]):
        family, params = spec.get("family"), spec.get("params")
        if family == "hist_boosting" and isinstance(params, dict):
            params = {"max_iter": cfg.boosting_iterations, **params}
        yield f"c{i:03d}", {"family": family, "params": params}, spec


def search(frame, cutoffs, name, designs, trials):
    """Each candidate must have a defined score on every earlier block to qualify."""
    cfg = designs.cfg
    totals = {}
    for cutoff in cutoffs:
        block = designs.block(frame, cutoff)
        for candidate, recipe, spec in grid(cfg):
            family, params = recipe["family"], recipe["params"]
            record = dict(
                search=name,
                candidate=candidate,
                family=family,
                params=canonical(params),
                forecast_origin=cutoff,
                fit_cutoff=cutoff,
                seed=cfg.seed,
                train_rows=len(block.y),
                fit_seconds=0.0,
                predict_seconds=0.0,
                status="failed",
                reason="",
                design_id=block.key,
                rmspe=np.nan,
                n_rows=len(block.future),
            )
            trials.append(record)
            try:
                if set(spec) != {"family", "params"} or not isinstance(params, dict):
                    raise ValueError("Each candidate requires family and a params object")
                if family == "hist_boosting" and params["max_iter"] != cfg.boosting_iterations:
                    raise ValueError("Use boosting_iterations for the common tree count")
                _, pred = fit_predict(block, cfg, recipe, record)
                record.update(score_predictions(block.future.Sales, pred))
                if not np.isfinite(record["rmspe"]):
                    raise ValueError("Undefined validation RMSPE")
            except (ValueError, TypeError, ArithmeticError) as error:
                record["reason"] = f"{type(error).__name__}: {error}"
                continue
            record["status"] = "ok"
            totals.setdefault(candidate, []).append(record)
    choices = []
    for candidate, records in totals.items():
        if len(records) != len(cutoffs):
            continue
        # Weight squared RMSPE by positive counts; matches pooling the underlying predictions.
        score = np.sqrt(
            np.average(
                [r["rmspe"] ** 2 for r in records], weights=[r["n_positive"] for r in records]
            )
        )
        choices.append((score, candidate, records[0]))
    if not choices:
        raise SearchFailure(name, trials)
    score, candidate, record = min(choices)
    return dict(
        search=name,
        candidate=candidate,
        rmspe=float(score),
        family=record["family"],
        params=record["params"],
        last_validation=str((cutoffs[-1] + cfg.horizon_days * DAY).date()),
    )


def selected_spec(selection):
    return {"family": selection["family"], "params": json.loads(selection["params"])}


def forecast_rows(future, x, pred):
    out = future[KEY + ["target_date", "Sales", "StoreType", "Promo", "Open"]].copy()
    out["prediction"] = pred
    out["history_missing"] = x.sales_count_28.lt(28)
    return out


class Comparisons:
    def __init__(self):
        self.scores = []
        self.predictions = []
        self.references = {}

    def add(self, experiment, name, rows, record):
        origin = rows.forecast_origin.iloc[0]
        if rows.duplicated(KEY).any() or not rows.forecast_origin.eq(origin).all():
            raise ValueError("Expected unique forecast keys from one origin")
        fields = KEY + ["target_date"]
        if experiment != "robustness":
            fields.append("Sales")
        signature = rows[fields]
        reference = self.references.setdefault((experiment, origin), signature)
        if not signature.equals(reference):
            raise ValueError("Paired comparison requires identical forecast keys in order")
        self.predictions.append(rows.assign(experiment=experiment, recipe=name))
        self.scores.append(
            dict(
                experiment=experiment,
                recipe=name,
                forecast_origin=origin,
                fit_cutoff=origin,
                **record,
                **score_predictions(rows.Sales, rows.prediction),
            )
        )

    def results(self):
        if not self.scores:
            return {}
        scores = pd.DataFrame(self.scores)
        predictions = pd.concat(self.predictions, ignore_index=True)
        pooled = []
        for (experiment, recipe), rows in predictions.groupby(["experiment", "recipe"], sort=False):
            subset = scores[(scores.experiment == experiment) & (scores.recipe == recipe)]
            pooled.append(
                dict(
                    experiment=experiment,
                    recipe=recipe,
                    origins=len(subset),
                    origin_std=subset.rmspe.std(ddof=0),
                    fit_seconds=subset.fit_seconds.sum(),
                    predict_seconds=subset.predict_seconds.sum(),
                    **score_predictions(rows.Sales, rows.prediction),
                )
            )
        pooled = pd.DataFrame(pooled)
        for table, index in [(scores, ["experiment", "forecast_origin"]), (pooled, ["experiment"])]:
            table["reference"] = table.experiment.map(REFERENCES)
            baseline = table[table.recipe == table.reference].set_index(index).rmspe
            table["delta_rmspe"] = table.rmspe - table.join(baseline.rename("ref"), on=index).ref
        return {"pooled": pooled, "scores": scores, "predictions": predictions}
