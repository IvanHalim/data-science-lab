"""Persist issued forecasts and reconstruct every v0.4 score from them offline."""

import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .activity_metrics import PARAMETERS, activity_scores
from .activity_study import RECIPES, ActivityConfig, ActivityStudy
from .experiments import sha256, software_provenance, write_json
from .external_data import load_external
from .mixture import mixture_mean, mixture_quantile
from .protocol import DAY
from .retail_data import load_retail, peak_rss_mib
from .retail_metrics import KEY, _paired, _panel, _point_tables
from .retail_run import _checkout, _hashes, _output, _save_tables

ISSUED = ("predictions", "point_components", "distributions", "rolling_distributions")


def _published(tables, external):
    """Use product terminology outside the shared series design and scoring API."""
    if not external:
        return tables
    result = {}
    for name, table in tables.items():
        view = table.rename(
            columns=lambda v: v.replace("Country", "Product").replace("country", "product")
        )
        for col in ("dimension", "method", "reason"):
            if col in view:
                view[col] = view[col].replace(
                    {
                        "Country": "Product",
                        "country": "product",
                        "missing_country": "missing_product",
                    }
                )
        result[name] = view
    return result


def _check_points(points, params, cfg, phase):
    h = cfg.horizon_days
    last = points.forecast_origin.max()
    dev = {last - (i + 2) * h * DAY for i in range(cfg.outer_folds)}
    if set(points.recipe) != set(RECIPES) or set(points.phase) != {phase, "development"}:
        raise ValueError("Unexpected point recipes or phases")
    for role, origins in (("development", dev), (phase, {last})):
        rows = points[points.phase == role]
        size = len(RECIPES) * points.Country.nunique() * len(origins) * h
        trained_at = rows.forecast_origin.copy()
        if role == phase:
            trained_at.loc[~rows.recipe.isin(["seasonal_naive", "historical_mean"])] = (
                last - h * DAY
            )
        if (
            len(rows) != size
            or set(rows.forecast_origin) != origins
            or not rows.fit_cutoff.eq(trained_at).all()
        ):
            raise ValueError("Expected complete paired point forecasts and planned fit cutoffs")

    params = params.copy()
    for field in ("forecast_origin", "target_date", "fit_cutoff"):
        params[field] = pd.to_datetime(params[field])
    params = params.set_index(KEY, verify_integrity=True).sort_index()
    p, mu, sigma, median = params[PARAMETERS].to_numpy(float).T
    available = ~np.isnan(median)
    if (
        not np.allclose(median[available], np.exp(mu[available]), atol=0, rtol=1e-10)
        or (~available & ((p != 0) | (mu != 0) | (sigma != 0))).any()
    ):
        raise ValueError("Inconsistent positive point component")
    for recipe, col, pred in (
        ("mixture_median", "q_median", mixture_quantile(0.5, p, mu, sigma)),
        ("mixture_mean", "mixture_mean", mixture_mean(p, mu, sigma)),
    ):
        rows = points[points.recipe == recipe].set_index(KEY).sort_index()
        ids = ["phase", "fit_cutoff", "target_date", "Sales", "model_id"]
        if (
            not params.index.equals(rows.index)
            or not params[ids].eq(rows[ids]).all().all()
            or not np.allclose(pred, params[col], rtol=1e-10, atol=0)
            or not np.allclose(pred, rows.prediction, rtol=1e-10, atol=0)
        ):
            raise ValueError(f"Cannot reconstruct {recipe} on matched keys")
    return last, dev


def score_activity_run(frames, cfg, phase):
    """Recompute point errors, paired summaries and every interval comparison."""
    points = _panel(frames["predictions"], "recipe", ["prediction"], cfg.horizon_days)
    last, dev = _check_points(points, frames["point_components"], cfg, phase)
    rolling = frames["rolling_distributions"].copy()
    rolling["assessment_origin"] = pd.to_datetime(rolling.assessment_origin)
    if set(rolling.assessment_origin) != dev:
        raise ValueError("Rolling assessment origins differ from the point schedule")
    actuals = [points[[*KEY, "Sales"]]]

    def score_pair(pair, origin, role):
        if set(pair.phase) != {"calibration", role}:
            raise ValueError("Unexpected evidence status for interval pair")
        result = activity_scores(pair, cfg, cfg.min_calibration_dates)
        bounds = result["bounds"]
        if (
            set(bounds.Country) != set(points.Country)
            or not bounds.forecast_origin.eq(origin).all()
            or len(pair) != 6 * points.Country.nunique() * cfg.horizon_days
        ):
            raise ValueError("Expected matched complete calibration and assessment grids")
        observed = pair[[*KEY, "Sales"]].copy()
        observed["forecast_origin"] = pd.to_datetime(observed.forecast_origin)
        actuals.append(observed)
        return result

    tables = score_pair(frames["distributions"], last, phase)
    # The last issuance shares a frozen fit for each point/interval comparison.
    # In rolling development the point model fits one block later.
    for recipe, distribution, index in (
        ("mixture_median", "mixture", None),
        ("median_pooled", "nonnegative", 1),
    ):
        rows = (
            points[(points.recipe == recipe) & (points.phase == phase)].set_index(KEY).sort_index()
        )
        bounds = tables["bounds"]
        shared = bounds[bounds.distribution == distribution].set_index(KEY).sort_index()
        ids = (
            shared.model_id
            if index is None
            else shared.model_id.str.split("+", regex=False).str[index]
        )
        if not ids.equals(rows.model_id) or not shared.q_median.equals(rows.prediction):
            raise ValueError(f"Frozen point and interval models disagree for {recipe}")
    earlier = []
    for origin, pair in rolling.groupby("assessment_origin"):
        scores = score_pair(pair, origin, "development")
        earlier.append({k: t.assign(assessment_origin=origin) for k, t in scores.items()})
    if pd.concat(actuals).groupby(KEY).Sales.nunique().ne(1).any():
        raise ValueError("Mismatched outcomes across assessments")
    tables.update(
        {
            "rolling_" + k: pd.concat([block[k] for block in earlier], ignore_index=True)
            for k in earlier[0]
        }
    )
    points["absolute_error"] = (points.prediction - points.Sales).abs()
    tables.update(_point_tables(points, cfg.min_group_size))
    tables["paired"] = _paired(
        points[points.phase == "development"],
        cfg.seed,
        extra=[("mixture_median", "median_pooled"), ("median_series", "median_pooled")],
    )
    return tables


def run_activity(data_directory, output_directory, cfg, *, external=False):
    from .activity_report import write_activity_report

    start = perf_counter()
    source = Path(data_directory)
    frame, audit = (load_external if external else load_retail)(source)
    study = ActivityStudy(frame, cfg, audit=audit, external=external)
    output = _output(source, output_directory)
    write_json(output / "config.json", cfg.to_dict())
    write_json(output / "data_audit.json", audit)
    manifest = dict(
        **software_provenance(),
        experiment="activity",
        source=audit["source"],
        checkout_base=_checkout(),
        platform=platform.platform(),
        revision_note="code_sha256 identifies working sources including uncommitted edits",
        input_sha256={f: sha256(source / f) for f in ("daily.csv", "data_audit.json")},
        contract=study.contract,
        retrieval=audit["retrieval"],
        cohort=audit["cohort"],
        target=audit["target"],
        training=study.training,
        evidence="Separate external product panel"
        if external
        else "Retrospective UCI including an exposed period",
        selection="Lowest inner all-day MAE then candidate ID per tuned family. Other recipes fixed.",
        postprocessing="Nonnegative forecasts. Sort triples then widen with finite ranks. See corrections.csv and rolling_corrections.csv for support, identities and fallbacks.",
        timing_policy="Fit includes preprocessing. Both baselines charged to seasonal_naive. Both mixture predictions charged to activity. Process lifetime RSS. Elapsed excludes manifest write.",
        splits=study.splits.to_dict(orient="records"),
    )
    error = None
    loaded = perf_counter()
    try:
        frames = study.forecast()
        forecasted = perf_counter()
        _save_tables(output, _published(frames, external))
        tables = score_activity_run(frames, cfg, study.phase)
        _save_tables(output, _published(tables, external))
        components = [r for r in study.fits if r["recipe"] in ("activity", "positive_value")]
        manifest["component_fits"] = components
        manifest["calibration"] = (
            _published({"corrections": tables["corrections"]}, external)["corrections"]
            .drop(columns="dates")
            .to_dict(orient="records")
        )
        write_activity_report(output, study, audit, tables)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        trace = dict(
            splits=study.splits,
            fits=pd.DataFrame(study.fits),
            trials=pd.DataFrame(study.trials),
            selections=pd.DataFrame(study.selections),
            diagnosis=pd.DataFrame(study.diagnosis),
            series_models=pd.DataFrame(study.series_models),
        )
        _save_tables(output, _published(trace, external))
        records = study.trials + study.fits
        manifest.update(
            status="failed" if error else "complete",
            reason=error,
            search_folds=len(study.trials),
            search_failures=sum(r["status"] != "ok" for r in study.trials),
            fit_attempts=sum(r.get("fit_attempted", False) for r in records),
            completed_fits=sum(r.get("fitted", False) for r in records),
            failed_records=sum(r.get("status") != "ok" for r in records),
            seconds=dict(
                loading_and_audit=loaded - start,
                features=study.feature_seconds,
                fit=sum(r.get("fit_seconds", 0) for r in records),
                prediction=sum(r.get("predict_seconds", 0) for r in records),
                scoring_csv_report=None if error else perf_counter() - forecasted,
            ),
            process_peak_rss_mib=peak_rss_mib(),
            output_sha256=_hashes(output),
            elapsed_seconds=perf_counter() - start,
        )
        write_json(output / "run_manifest.json", manifest)
    return manifest


def replay_activity(source, destination, manifest):
    if manifest.get("status") != "complete":
        raise ValueError("Need a completed activity study")
    phase = manifest["contract"]["evidence"]
    if phase not in ("external", "exposed"):
        raise ValueError("Unknown evidence status")
    for name in ("config.json", *(f"{key}.csv" for key in ISSUED)):
        if sha256(source / name) != manifest["output_sha256"][name]:
            raise ValueError(f"Saved file hash mismatch for {name}")
    cfg = ActivityConfig.from_json(source / "config.json")
    frames = {}
    key = "Product" if phase == "external" else "Country"
    for name in ISSUED:
        frame = pd.read_csv(
            source / f"{name}.csv",
            dtype={key: str},
            float_precision="round_trip",
            keep_default_na=False,
            na_values=[""],
        )
        if set(frame[key]) != set(manifest["cohort"]):
            raise ValueError("Forecast cohort differs from study manifest")
        frames[name] = frame.rename(columns={key: "Country"})
    tables = score_activity_run(frames, cfg, phase)
    output = _output(source, destination)
    _save_tables(output, _published(tables, phase == "external"))
    hashes = _hashes(output)
    return write_json(
        output / "replay.json",
        dict(
            **software_provenance(),
            source=manifest["source"],
            attribution=manifest["retrieval"],
            run_sha256=sha256(source / "run_manifest.json"),
            output_sha256=hashes,
            identical={
                k: hashes[k + ".csv"] == manifest["output_sha256"][k + ".csv"] for k in tables
            },
        ),
    )
