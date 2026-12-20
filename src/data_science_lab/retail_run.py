"""Retail evidence, audit links and forecast-only replay. No workbook reader needed here."""

import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import pandas as pd

from .experiments import sha256, software_provenance, write_json
from .protocol import StudyConfig
from .retail_data import SOURCE, load_retail, peak_rss_mib
from .retail_metrics import retail_scores
from .retail_report import write_retail_report
from .retail_study import POPULATIONS, RetailStudy


def _output(source, dest):
    source, dest = Path(source).resolve(), Path(dest).resolve()
    if source == dest or source in dest.parents or dest in source.parents:
        raise ValueError("Choose separate, non-nested input and output directories")
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("Use a new or empty directory")
    dest.mkdir(exist_ok=True, parents=True)
    return dest


def _checkout():
    root = Path(__file__).resolve().parents[2]
    if (root / ".git").exists() and (root / "src/data_science_lab").is_dir():
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return None


def _save_tables(output, tables):
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False, mode="x")


def _hashes(output):
    return {path.name: sha256(path) for path in sorted(output.iterdir())}


def run_retail(data_directory, output_directory, cfg):
    start = perf_counter()
    source = Path(data_directory)
    frame, audit = load_retail(source)
    study = RetailStudy(frame, cfg, cohort_cutoff=audit["cohort_cutoff"])
    output = _output(source, output_directory)
    write_json(output / "config.json", cfg.to_dict())
    write_json(output / "data_audit.json", audit)
    manifest = dict(
        **software_provenance(),
        source=SOURCE,
        experiment="retail",
        checkout_base=_checkout(),
        platform=platform.platform(),
        revision_note="code_sha256 identifies the working sources, including uncommitted edits",
        input_sha256={f: sha256(source / f) for f in ("daily.csv", "data_audit.json")},
        contract=study.contract,
        retrieval=audit["retrieval"],
        cohort=audit["cohort"],
        target=audit["target"],
        population=POPULATIONS,
        selection="Lowest pooled inner all-day MAE by family then candidate ID. Fixed controls.",
        postprocessing="Clip to zero. Sort triples before pooled widening-only calibration.",
        not_applicable="No store plans, known closures, promotional stresses or store cold starts.",
        timing_policy="Fit includes preprocessing. Baseline lookup time for both references is charged to seasonal_naive. Peak RSS is process lifetime, including imports. Elapsed excludes writing the manifest.",
        training=study.training,
        splits=study.splits.to_dict(orient="records"),
    )
    error = None
    loaded = perf_counter()
    try:
        predictions, quantiles = study.forecast()
        forecasted = perf_counter()
        _save_tables(output, {"predictions": predictions, "quantiles": quantiles})
        tables = retail_scores(predictions, quantiles, cfg)
        _save_tables(output, tables)
        write_retail_report(output, study, audit, tables)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _save_tables(
            output,
            dict(
                splits=study.splits,
                fits=pd.DataFrame(study.fits),
                trials=pd.DataFrame(study.trials),
                selections=pd.DataFrame(study.selections),
            ),
        )
        records = study.trials + study.fits
        manifest.update(
            status="failed" if error else "complete",
            reason=error,
            search_folds=len(study.trials),
            search_failures=sum(r["status"] != "ok" for r in study.trials),
            fit_attempts=sum(r.get("fit_attempted", False) for r in records),
            completed_fits=sum(r.get("fitted", False) for r in records),
            failed_records=sum(r["status"] != "ok" for r in records),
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


def rescore(directory, destination):
    """Reconstruct all metric tables and interval endpoints, checking the saved evidence."""
    source = Path(directory)
    manifest = json.loads((source / "run_manifest.json").read_text())
    if manifest.get("experiment") == "activity":
        from .activity_run import replay_activity

        return replay_activity(source, destination, manifest)
    if manifest.get("status") != "complete" or manifest.get("experiment") != "retail":
        raise ValueError("Need a completed retail study")
    inputs = ["config.json", "predictions.csv", "quantiles.csv"]
    for name in inputs:
        if sha256(source / name) != manifest["output_sha256"][name]:
            raise ValueError(f"Saved file hash mismatch for {name}")
    cfg = StudyConfig.from_json(source / "config.json")
    frames = [pd.read_csv(source / name, float_precision="round_trip") for name in inputs[1:]]
    if set(frames[0].Country) != set(manifest["cohort"]):
        raise ValueError("Forecast cohort differs from study manifest")
    tables = retail_scores(*frames, cfg)
    output = _output(source, destination)
    _save_tables(output, tables)
    return write_json(
        output / "replay.json",
        dict(
            **software_provenance(),
            source=manifest["source"],
            attribution=manifest["retrieval"],
            run_sha256=sha256(source / "run_manifest.json"),
            output_sha256=_hashes(output),
            identical={
                name: sha256(output / f"{name}.csv") == manifest["output_sha256"][f"{name}.csv"]
                for name in tables
            },
        ),
    )
