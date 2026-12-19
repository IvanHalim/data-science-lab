"""Development-only selection, one final holdout, then full-history deployment fit."""

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from . import __version__
from .config import ExperimentConfig
from .data import load_dataset
from .features import make_features
from .metrics import score_predictions
from .models import ForecastModel
from .splits import reserve_holdout, rolling_origin_splits
from .uncertainty import ResidualBands


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(item) for k, item in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(item) for item in v]
        if isinstance(v, pd.Timestamp):
            return str(v.date())
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            return None
        if isinstance(v, np.generic):
            return v.item()
        return v

    cleaned = clean(value)
    Path(path).write_text(json.dumps(cleaned, indent=2, allow_nan=False) + "\n")
    return cleaned


def compare_models(development, config=None, progress=None):
    """Return pooled OOF ranking, per-fold scores and row-level predictions.

    Pass DEVELOPMENT data only. This function cannot infer which labels the caller
    intends as final holdout; run_experiment enforces that separation for you.
    """
    config = config or ExperimentConfig()
    records, predictions = [], []
    # Materialize folds first so an infeasible configuration fails before training.
    folds = list(
        rolling_origin_splits(
            development, config.horizon_days, config.n_splits, config.min_train_days
        )
    )
    for fold in folds:
        learned = any(name not in ("store_mean", "seasonal_naive") for name in config.models)
        history_features = (
            make_features(fold.train, fold.train, config.horizon_days) if learned else None
        )
        needs_features = any(name != "store_mean" for name in config.models)
        valid_features = (
            make_features(fold.validation, fold.train, config.horizon_days)
            if needs_features
            else None
        )
        for name in config.models:
            if progress:
                progress(f"Fold {fold.fold}/{config.n_splits}: {name}")
            start = perf_counter()
            model = ForecastModel(name, config).fit(fold.train, history_features)
            pred = model.predict(fold.validation, valid_features)
            seconds = perf_counter() - start
            metrics = score_predictions(fold.validation.Sales, pred)
            records.append(
                {
                    "model": name,
                    "fold": fold.fold,
                    "cutoff": str(fold.cutoff.date()),
                    "validation_end": str(fold.end.date()),
                    "train_rows": model.trained_rows_,
                    "seconds": seconds,
                    **metrics,
                }
            )
            out = fold.validation[
                ["Store", "Date", "Sales", "Open", "Promo", "StoreType", "SchoolHoliday"]
            ].copy()
            out["prediction"], out["model"], out["fold"] = pred, name, fold.fold
            out["forecast_origin"] = fold.cutoff
            out["horizon_day"] = (out.Date - fold.cutoff).dt.days
            predictions.append(out)
    scores = pd.DataFrame(records)
    oof = pd.concat(predictions, ignore_index=True)
    ranking = []
    for name, rows in oof.groupby("model", sort=False):
        metrics = score_predictions(rows.Sales, rows.prediction)
        folds_for_model = scores[scores.model == name]
        ranking.append(
            {
                "model": name,
                **metrics,
                "fold_rmspe_mean": float(folds_for_model.rmspe.mean()),
                "fold_rmspe_std": float(folds_for_model.rmspe.std(ddof=0)),
                "total_fit_predict_seconds": float(folds_for_model.seconds.sum()),
            }
        )
    ranking = (
        pd.DataFrame(ranking)
        .sort_values(["rmspe", "model"], na_position="last")
        .reset_index(drop=True)
    )
    if not np.isfinite(ranking.rmspe).any():
        raise ValueError("All development RMSPE scores are undefined")
    return ranking, scores, oof


def error_slices(predictions, dimensions=("StoreType", "Promo", "Store", "horizon_week")):
    frame = predictions.copy()
    if "horizon_day" in frame:
        frame["horizon_week"] = ((frame.horizon_day - 1) // 7 + 1).astype(int)
    results = []
    for dimension in dimensions:
        if dimension not in frame:
            continue
        for group, rows in frame.groupby(dimension, dropna=False):
            results.append(
                {
                    "dimension": dimension,
                    "group": str(group),
                    **score_predictions(rows.Sales, rows.prediction),
                }
            )
    return pd.DataFrame(results)


def make_submission(test_rows, predictions):
    pred = np.asarray(predictions, dtype=float)
    if "Id" not in test_rows or test_rows.Id.isna().any() or test_rows.Id.duplicated().any():
        raise ValueError("Submission requires unique, nonmissing Ids")
    if pred.shape != (len(test_rows),) or not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError("Submission predictions must align and be finite/nonnegative")
    if np.any(pred[np.asarray(test_rows.Open == 0)] != 0):
        raise ValueError("Known-closed stores must have zero predictions")
    return pd.DataFrame({"Id": test_rows.Id.to_numpy(), "Sales": pred})


def run_experiment(data_directory, output_directory, config=None, progress=None):
    config = config or ExperimentConfig()
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(data_directory)
    if dataset.test.Date.max() > dataset.train.Date.max() + pd.Timedelta(days=config.horizon_days):
        raise ValueError("Test dates extend beyond the configured forecast horizon")
    development, holdout = reserve_holdout(dataset.train, config.horizon_days)
    ranking, fold_scores, oof = compare_models(development, config, progress)
    winner = str(ranking.iloc[0].model)
    selected_oof = oof[oof.model == winner].copy()
    bands = ResidualBands(config.interval_alpha).fit(selected_oof.Sales, selected_oof.prediction)
    if progress:
        progress(f"Selected {winner} using development folds. Evaluating the final holdout once.")
    evaluation_model = ForecastModel(winner, config).fit(development)
    holdout_pred = evaluation_model.predict(holdout)
    holdout_predictions = holdout[
        ["Store", "Date", "Sales", "Open", "Promo", "StoreType", "SchoolHoliday"]
    ].copy()
    holdout_predictions["prediction"] = holdout_pred
    holdout_predictions["forecast_origin"] = evaluation_model.cutoff_
    holdout_predictions["horizon_day"] = (holdout.Date - evaluation_model.cutoff_).dt.days
    lower, upper = bands.predict(holdout_pred, holdout.Open.eq(0))
    holdout_predictions["lower"], holdout_predictions["upper"] = lower, upper
    mask = holdout.Sales.to_numpy() > 0
    coverage = (
        float(
            np.mean(
                (holdout.Sales.to_numpy()[mask] >= lower[mask])
                & (holdout.Sales.to_numpy()[mask] <= upper[mask])
            )
        )
        if mask.any()
        else None
    )
    holdout_metrics = {
        "selected_model": winner,
        **score_predictions(holdout.Sales, holdout_pred),
        "empirical_band_positive_sales_coverage": coverage,
        "empirical_band_average_width": float(np.mean(upper - lower)),
        "band_nominal_level": 1 - config.interval_alpha,
        "band_method": "Pooled selected-model OOF relative residuals; exploratory, no coverage guarantee.",
    }
    if progress:
        progress(
            "Refitting the selected recipe on all labeled history and creating submission.csv."
        )
    final_model = ForecastModel(winner, config).fit(dataset.train)
    test_pred = final_model.predict(dataset.test)
    submission = make_submission(dataset.test, test_pred)
    lower, upper = bands.predict(test_pred, dataset.test.Open.eq(0))
    forecast = dataset.test[["Id", "Store", "Date", "Open", "Promo"]].copy()
    forecast["Sales"], forecast["lower"], forecast["upper"] = test_pred, lower, upper
    ranking.to_csv(output / "model_comparison.csv", index=False)
    fold_scores.to_csv(output / "fold_scores.csv", index=False)
    oof.to_csv(output / "oof_predictions.csv", index=False)
    holdout_predictions.to_csv(output / "holdout_predictions.csv", index=False)
    error_slices(selected_oof).to_csv(output / "development_error_slices.csv", index=False)
    error_slices(holdout_predictions).to_csv(output / "holdout_error_slices.csv", index=False)
    submission.to_csv(output / "submission.csv", index=False)
    forecast.to_csv(output / "forecast_with_bands.csv", index=False)
    write_json(output / "data_audit.json", dataset.audit)
    write_json(output / "holdout_metrics.json", holdout_metrics)
    write_json(output / "config.json", config.to_dict())
    joblib.dump(
        {
            "model": final_model,
            "bands": bands,
            "source": dataset.source,
            "package_version": __version__,
            "sklearn_version": importlib.metadata.version("scikit-learn"),
        },
        output / "model.joblib",
        compress=3,
    )
    manifest = {
        **provenance(dataset),
        "experiment": "legacy",
        "strategy": "fixed lag",
        "objective": "log1p squared error for learned models",
        "calibration": "Exploratory development OOF relative residuals transferred after refit",
        "fit_cutoff": str(evaluation_model.cutoff_.date()),
        "forecast_origin": str(evaluation_model.cutoff_.date()),
        "selected_model": winner,
        "selection_metric": "pooled development RMSPE",
        "seed": config.seed,
        "development_end": str(development.Date.max().date()),
        "holdout_start": str(holdout.Date.min().date()),
        "holdout_end": str(holdout.Date.max().date()),
        "deployment_cutoff": str(final_model.cutoff_.date()),
        "deployment_training_rows": final_model.trained_rows_,
        "deployment_available_positive_rows": final_model.available_rows_,
        "config": config.to_dict(),
        "known_limits": [
            "No live Kaggle submission or leaderboard claim.",
            "Promotion associations do not establish causal effects.",
            "Empirical residual bands may under-cover under drift.",
            "Store metadata are assumed known at the forecast origin.",
        ],
    }
    from .reporting import write_report

    write_report(
        output,
        ranking,
        fold_scores,
        selected_oof,
        holdout_predictions,
        holdout_metrics,
        dataset.source,
        config.horizon_days,
    )
    names = [
        "model_comparison.csv",
        "fold_scores.csv",
        "oof_predictions.csv",
        "holdout_predictions.csv",
        "development_error_slices.csv",
        "holdout_error_slices.csv",
        "submission.csv",
        "forecast_with_bands.csv",
        "data_audit.json",
        "holdout_metrics.json",
        "config.json",
        "model.joblib",
        "report.html",
        "findings.md",
        "overview.png",
    ]
    manifest["output_sha256"] = {name: sha256(output / name) for name in names}
    write_json(output / "run_manifest.json", manifest)
    return {
        "output": output,
        "selected_model": winner,
        "ranking": ranking,
        "holdout_metrics": holdout_metrics,
        "source": dataset.source,
    }


def software_provenance():
    return {
        "package_version": __version__,
        "code_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        "python": platform.python_version(),
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "joblib",
                "matplotlib",
                "threadpoolctl",
            )
        },
    }


def provenance(dataset):
    return {
        **software_provenance(),
        "source": dataset.source,
        "input_sha256": {
            name: sha256(dataset.directory / name)
            for name in ("train.csv", "test.csv", "store.csv", "dataset_info.json")
            if (dataset.directory / name).is_file()
        },
    }


def load_bundle(path):
    """Check metadata after deserialization. Only open trusted local joblib files."""
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or bundle.get("package_version") != __version__:
        raise ValueError(f"Incompatible artifact. Refit with data-science-lab {__version__}")
    if bundle.get("sklearn_version") != importlib.metadata.version("scikit-learn"):
        raise ValueError("Incompatible scikit-learn version. Refit in the current environment")
    return bundle
