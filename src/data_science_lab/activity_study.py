"""Retrospective and external comparisons using the v0.3 rolling point design."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .assessment import canonical, fingerprint
from .experiments import software_provenance
from .mixture import fit_two_part
from .models import make_pipeline
from .protocol import StudyConfig
from .retail_data import COHORT_CUTOFF
from .retail_study import FIELDS, POPULATIONS, RetailStudy, _id

PROTOCOL = "activity-0.4.0"
PROTOCOL_SHA256 = "fbe35127455c9e3772759441f81d43c0e6316da9599ba0ffbfc347094e13b821"
EXTRA = (
    "median_pooled",
    "median_series",
    "median_reweighted",
    "median_onehot",
    "boost_fixed",
    "mixture_median",
    "mixture_mean",
)
RECIPES = (
    *EXTRA,
    "seasonal_naive",
    "historical_mean",
    "ridge_positive",
    "ridge_nonnegative",
    "ridge_calendar",
    "ridge_tuned",
    "boost_tuned",
)


@dataclass(frozen=True)
class ActivityConfig(StudyConfig):
    min_calibration_dates: int = 30
    min_positive_keys: int = 20
    component_leaves: int = 23

    def __post_init__(self):
        super().__post_init__()
        if self.component_leaves < 2:
            raise ValueError("Need two or more leaves")


def label_weights(counts):
    """Diagnostic only. Normalize reciprocal representation counts to unit mean."""
    counts = np.asarray(counts, float)
    if counts.ndim != 1 or not counts.size or (counts < 1).any() or not np.isfinite(counts).all():
        raise ValueError("Expected positive label multiplicities")
    weights = 1 / counts
    return weights / weights.mean()


def _tree_summary(model):
    """Optional sklearn internals are diagnostics only, never prediction inputs."""
    trees = getattr(model, "_predictors", None)
    initial = getattr(model, "_baseline_prediction", None)
    if not trees or initial is None or not all(hasattr(t[0], "nodes") for t in trees):
        return dict(inspection="unavailable")
    nodes = [t[0].nodes for t in trees]
    if not {"is_leaf", "value", "feature_idx"}.issubset(nodes[0].dtype.names or ()):
        return dict(inspection="unavailable")
    leaves = [a[a["is_leaf"] == 1] for a in nodes]
    return dict(
        inspection="observed",
        initial_prediction=float(np.ravel(initial)[0]),
        trees=len(trees),
        max_leaves=max(map(len, leaves)),
        nonzero_leaf_updates=sum(np.count_nonzero(a["value"]) for a in leaves),
        split_indices="|".join(
            map(str, sorted({i for a in nodes for i in a["feature_idx"][a["is_leaf"] == 0]}))
        ),
    )


class ActivityStudy(RetailStudy):
    def __init__(self, frame, cfg, *, audit=None, external=False):
        audit = audit or {}
        super().__init__(frame, cfg, cohort_cutoff=audit.get("cohort_cutoff", COHORT_CUTOFF))
        self.phase = "external" if external else "exposed"
        self.splits.loc[self.splits.role == "final", "role"] = self.phase
        self.contract.update(
            protocol=PROTOCOL,
            software_id=_id(software_provenance()),
            protocol_sha256=PROTOCOL_SHA256,
            revision=audit.get("revision", self.contract["revision"]),
            capabilities=audit.get("capabilities", self.contract["capabilities"]),
            source_hash=audit.get("retrieval", {}).get("archive_sha256"),
            target=audit.get("target", "fixture"),
            evidence=self.phase,
            series_key="Product" if external else "Country",
            cohort=sorted(self.frame.Country.unique()),
            features="calendar + series category + lead + origin history",
            direct_history="each example ends at its origin, including historical zeros",
            model_key="Country aliases Product for external evidence" if external else "Country",
            early_stopping=False,
            mixture=dict(
                activity="histogram log loss",
                positive="histogram log value",
                scale="training log residual RMS",
                min_positive_keys=cfg.min_positive_keys,
                params=self.params,
            ),
            calibration=dict(
                policy="raw, pooled, series with pooled fallback",
                min_dates=cfg.min_calibration_dates,
                alpha=cfg.alpha,
            ),
            weights="unit per key except median_reweighted",
        )
        self.diagnosis = []
        self.multiplicities = {}

    @property
    def params(self):
        return dict(
            max_iter=self.cfg.boosting_iterations,
            learning_rate=0.07,
            max_leaf_nodes=self.cfg.component_leaves,
            min_samples_leaf=20,
            l2_regularization=1.0,
        )

    def training_matrix(self, examples, history, key):
        counts = examples.groupby(["Country", "target_date"]).Sales.transform("size")
        self.multiplicities[key] = counts.to_numpy()
        return super().training_matrix(examples, history, key)

    def _median(self, cutoff, issues, recipe, *, series=None):
        """An original-scale median. Each intervention changes just one element."""
        key, x, y = self.training_data(cutoff, "nonnegative")
        counts = self.multiplicities[key]
        matrices = [v for _, v in issues]
        if series is not None:
            keep = x.Country.eq(series)
            x, y, counts = x[keep], y[keep], counts[keep]
            matrices = [v[v.Country == series] for v in matrices]
        onehot = recipe == "median_onehot"
        levels = sorted(x.Country.unique())
        if onehot:
            # Learn the vocabulary on the fit keys only. Unseen series get all zeros.
            def encode(frame):
                return pd.get_dummies(frame, columns=["Country"], dtype=float)

            x = encode(x)
            matrices = [encode(v).reindex(columns=x.columns, fill_value=0) for v in matrices]
        weighted = recipe == "median_reweighted"
        kwargs = {"model__sample_weight": label_weights(counts)} if weighted else {}
        uid = _id(key, recipe, series, list(x), self.params)[:24]
        record = dict(
            recipe=recipe,
            series=series or "all",
            model_id=uid,
            design_id=key,
            fit_cutoff=cutoff,
            forecast_origin=issues[-1][0].forecast_origin.iloc[0],
            population="nonnegative",
            train_rows=len(x),
            train_zeros=int(y.eq(0).sum()),
            objective="pinball_0.5",
            params=canonical(self.params),
            family="hist_boosting",
            weights="inverse multiplicity" if weighted else "unit",
            status="failed",
            fit_attempted=True,
            fitted=False,
            fit_seconds=0.0,
            predict_seconds=0.0,
        )
        self.fits.append(record)
        try:
            model = make_pipeline(x, "hist_boosting", self.params, self.cfg.seed, quantile=0.5)
            with threadpool_limits(limits=self.cfg.n_jobs):
                start = perf_counter()
                try:
                    model.fit(x, y, **kwargs)
                    record["fitted"] = True
                finally:
                    record["fit_seconds"] = perf_counter() - start
                start = perf_counter()
                try:
                    raw = [model.predict(v) for v in matrices]
                finally:
                    record["predict_seconds"] = perf_counter() - start
            if not all(np.isfinite(a).all() for a in raw):
                raise ValueError("Nonfinite median")
            record["status"] = "ok"
        except Exception as exc:
            record["reason"] = str(exc)
            raise
        prep = model["preprocess"]
        codes = levels if onehot else prep.named_transformers_["categorical"].categories_[0]
        summary = _tree_summary(model["model"])
        for (future, _), pred in zip(issues, raw, strict=True):
            self.diagnosis.append(
                dict(
                    **record,
                    **summary,
                    n_rows=len(pred),
                    unique_codes=len(codes),
                    encoded_series="|".join(map(str, codes)),
                    train_matrix_sha256=fingerprint(x),
                    distinct_labels=round((1 / counts).sum()),
                    max_repeats=int(counts.max()),
                    raw_zero_count=int((pred == 0).sum()),
                    negative_before_clip=int((pred < 0).sum()),
                    clipped_zero_count=int((pred <= 0).sum()),
                )
            )
            self.diagnosis[-1]["forecast_origin"] = future.forecast_origin.iloc[0]
        return uid, [np.maximum(0, v) for v in raw]

    def _mix(self, cutoff, issues):
        key, x, y = self.training_data(cutoff, "nonnegative")
        records = []
        try:
            model = fit_two_part(
                x,
                y,
                params=self.params,
                seed=self.cfg.seed,
                n_jobs=self.cfg.n_jobs,
                min_positive_keys=self.cfg.min_positive_keys,
                records=records,
            )
        finally:
            for row in records:
                row.update(
                    design_id=key,
                    model_id=_id(key, self.contract["mixture"], row["recipe"])[:24],
                    fit_cutoff=cutoff,
                    forecast_origin=issues[-1][0].forecast_origin.iloc[0],
                    params=canonical(self.params),
                    family="hist_boosting",
                    predict_seconds=0.0,
                )
                self.fits.append(row)
        uid = "+".join(r["model_id"] for r in records)
        start = perf_counter()
        out = [model.predict(v, self.cfg.alpha) for _, v in issues]
        records[0]["predict_seconds"] = perf_counter() - start
        records[1]["log_scale"] = model.scale
        return uid, out

    def _interval_pair(self, cutoff, issues):
        """Two issuances per immutable fit. Return also the original, unsorted point median."""
        phases = ("calibration", self.phase)
        parts = []
        spec = dict(family="hist_boosting", params=self.params)
        for population in POPULATIONS:
            ids = []
            rows = [
                f[FIELDS].assign(phase=phase, fit_cutoff=cutoff, distribution=population)
                for (f, _), phase in zip(issues, phases, strict=True)
            ]
            for col, level in (
                ("q_low", self.cfg.alpha / 2),
                ("q_median", 0.5),
                ("q_high", 1 - self.cfg.alpha / 2),
            ):
                if col == "q_median" and population == "nonnegative":
                    uid, pred = self._median(cutoff, issues, "median_pooled")
                    median_id = uid
                else:
                    record = dict(
                        recipe=col,
                        forecast_origin=cutoff,
                        final_origin=issues[-1][0].forecast_origin.iloc[0],
                    )
                    self.fits.append(record)
                    pred = self._predict(record, spec, cutoff, population, issues, quantile=level)
                    uid = record["model_id"]
                ids.append(uid)
                rows[0][col], rows[1][col] = pred
            parts.extend(r.assign(model_id="+".join(ids)) for r in rows)
        mix_id, params = self._mix(cutoff, issues)
        for (f, _), phase, values in zip(issues, phases, params, strict=True):
            rows = f[FIELDS].assign(
                phase=phase, fit_cutoff=cutoff, distribution="mixture", model_id=mix_id
            )
            parts.append(pd.concat([rows, values], axis=1))
        return pd.concat(parts, ignore_index=True), median_id

    def _extra_points(self, phase, cutoff, issue, median_id, med, mix_id, mix):
        future, x = issue

        def point(name, uid, pred):
            return future[FIELDS].assign(
                phase=phase,
                fit_cutoff=cutoff,
                recipe=name,
                model_id=uid,
                prediction=np.asarray(pred),
            )

        yield point("median_pooled", median_id, med)
        yield point("mixture_median", mix_id, mix.q_median)
        yield point("mixture_mean", mix_id, mix.mixture_mean)
        for recipe in ("median_onehot", "median_reweighted"):
            uid, (pred,) = self._median(cutoff, [issue], recipe)
            yield point(recipe, uid, pred)
        _, train, _ = self.training_data(cutoff, "nonnegative")
        per_series = np.array(med, copy=True)
        known = set(train.Country)
        for series in sorted(x.Country.unique()):
            mask = x.Country.eq(series).to_numpy()
            if series in known:
                uid, (pred,) = self._median(cutoff, [issue], "median_series", series=series)
                per_series[mask] = pred
            else:
                uid = median_id
            # The joint forecast identity below references the complete series-to-fit map.
            self.series_models.append(
                dict(
                    forecast_origin=future.forecast_origin.iloc[0],
                    series=series,
                    model_id=uid,
                    fallback=series not in known,
                )
            )
        mapping = self.series_models[-x.Country.nunique() :]
        joint = _id([(r["series"], r["model_id"]) for r in mapping])[:24]
        for row in mapping:
            row["joint_id"] = joint
        yield point("median_series", joint, per_series)
        record = dict(
            recipe="boost_fixed", phase=phase, forecast_origin=future.forecast_origin.iloc[0]
        )
        self.fits.append(record)
        (pred,) = self._predict(
            record, dict(family="hist_boosting", params=self.params), cutoff, "nonnegative", [issue]
        )
        yield point("boost_fixed", record["model_id"], pred)

    def forecast(self):
        points, rolling, point_params = [], [], []
        self.series_models = []
        origins = self.splits.forecast_origin
        last = len(origins) - 2
        for i in range(self.cfg.inner_folds - 1, last + 1):
            cutoff = origins.iloc[i]
            issue = self.issue(cutoff)
            # A rolling pair's first issuance is also that origin's out-of-sample
            # point forecast. Never apply its correction to that first issuance.
            if i != last - 1:
                later = self.issue(origins.iloc[i + 1])
                pair, median_id = self._interval_pair(cutoff, [issue, later])
                if i < last:
                    rolling.append(
                        pair.assign(
                            phase=pair.phase.replace({self.phase: "development"}),
                            assessment_origin=origins.iloc[i + 1],
                        )
                    )
                if i < self.cfg.inner_folds:
                    continue
                if i == last:
                    issue = later
                current = pair[pair.forecast_origin == issue[0].forecast_origin.iloc[0]]
                med = current[current.distribution == "nonnegative"].q_median.to_numpy()
                mix = current[current.distribution == "mixture"].reset_index(drop=True)
                mix_id = mix.model_id.iloc[0]
            else:
                median_id, (med,) = self._median(cutoff, [issue], "median_pooled")
                mix_id, (mix,) = self._mix(cutoff, [issue])
            phase = self.phase if i == last else "development"
            fields = [
                "p_active",
                "log_location",
                "log_scale",
                "positive_median",
                "mixture_mean",
                "q_median",
            ]
            point_params.append(
                pd.concat([issue[0][FIELDS], mix[fields]], axis=1).assign(
                    phase=phase, model_id=mix_id, fit_cutoff=cutoff
                )
            )
            selected = self.search(i)
            points.extend(self._points(phase, cutoff, issue, selected))
            points.extend(self._extra_points(phase, cutoff, issue, median_id, med, mix_id, mix))
        return dict(
            predictions=pd.concat(points, ignore_index=True),
            distributions=pair,
            rolling_distributions=pd.concat(rolling, ignore_index=True),
            point_components=pd.concat(point_params, ignore_index=True),
        )
