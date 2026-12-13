"""Chronological development experiments and frozen-model evaluation."""

import hashlib
from pathlib import Path
from time import perf_counter

import pandas as pd

from .assessment import (
    BASE,
    Comparisons,
    Designs,
    SearchFailure,
    canonical,
    fit_predict,
    forecast_rows,
    issue,
    search,
    selected_spec,
    split_at,
)
from .data import load_dataset
from .experiments import provenance, sha256, write_json
from .intervals import evaluate_intervals
from .metrics import score_predictions
from .origins import GROUPS
from .protocol import TASKS, StudyConfig, cohort, schedule
from .robustness import SCENARIOS, diagnostics, stress
from .study_report import write_study_report


def recipes(tasks, selection):
    if "strategy" in tasks:
        for strategy in ("direct", "fixed"):
            yield "strategy", strategy, BASE, strategy, GROUPS, "log"
    if "ablation" in tasks:
        groups = {"calendar": GROUPS[:1], "calendar_plans_store": GROUPS[:3], "full": GROUPS}
        for group in GROUPS:
            groups[f"without_{group}"] = tuple(g for g in GROUPS if g != group)
        for name, subset in groups.items():
            yield "ablation", name, BASE, "direct", subset, "log"
    if "objective" in tasks:
        for objective in ("sales", "log", "relative"):
            yield "objective", objective, BASE, "direct", GROUPS, objective
    if "tuning" in tasks:
        yield "tuning", "nested", selected_spec(selection), "direct", GROUPS, "log"


def assess(frame, cutoff, tasks, selection, designs, comparisons):
    blocks = {}
    for experiment, name, spec, strategy, groups, objective in recipes(tasks, selection):
        if strategy not in blocks:
            blocks[strategy] = designs.block(frame, cutoff, strategy)
        block = blocks[strategy]
        record = dict(
            strategy=strategy,
            groups=",".join(groups),
            objective=objective,
            family=spec["family"],
            params=canonical(spec["params"]),
        )
        _, pred = fit_predict(block, designs.cfg, spec, record, groups=groups, objective=objective)
        comparisons.add(experiment, name, forecast_rows(block.future, block.x, pred), record)


def frozen_evaluation(frame, splits, selection, designs):
    """One pre-calibration model set. Only the observed history advances at final issue."""
    cfg = designs.cfg
    fit_cutoff, origin = splits.forecast_origin.iloc[-2:]
    cal = designs.block(frame, fit_cutoff)
    final_history, final_rows = split_at(frame, origin, cfg)
    start = perf_counter()
    future, x = issue(final_history, final_rows, origin, cfg)
    designs.feature_seconds += perf_counter() - start
    quantile_spec = dict(family="hist_boosting", params={"max_iter": cfg.boosting_iterations})
    levels = {
        "prediction": None,
        "q_low": cfg.alpha / 2,
        "q_median": 0.5,
        "q_high": 1 - cfg.alpha / 2,
    }
    specs = []
    for column, level in levels.items():
        recipe = selected_spec(selection) if level is None else quantile_spec
        spec = dict(
            column=column,
            **recipe,
            objective="log" if level is None else "sales",
            quantile=level,
            design_id=cal.key,
            fit_cutoff=str(fit_cutoff.date()),
        )
        spec["id"] = hashlib.sha256(canonical(spec).encode()).hexdigest()[:16]
        model, earlier = fit_predict(
            cal, cfg, recipe, spec, objective=spec["objective"], quantile=level
        )
        start = perf_counter()
        later = model.predict(x, future.Open)
        spec["final_predict_seconds"] = perf_counter() - start
        if level is None:
            calibration = forecast_rows(cal.future, cal.x, earlier)
            evaluation = forecast_rows(future, x, later)
        else:
            calibration[column], evaluation[column] = earlier, later
        specs.append(spec)
    for rows in (calibration, evaluation):
        rows["fit_cutoff"] = fit_cutoff
        rows["model_id"] = "+".join(s["id"] for s in specs)
    bounds, metrics, info = evaluate_intervals(
        calibration,
        evaluation,
        alpha=cfg.alpha,
        min_group_size=cfg.min_group_size,
        horizon_days=cfg.horizon_days,
    )
    return dict(
        calibration=calibration,
        bounds=bounds,
        interval_metrics=metrics,
        interval_info=info,
        frozen_models=specs,
        final_metrics=score_predictions(bounds.Sales, bounds.prediction),
        final_slices=diagnostics(bounds),
    )


def analyze(frame, cfg=None, *, tasks=TASKS):
    """Run selected tasks on a validated, labeled daily table. No disk I/O."""
    cfg = cfg or StudyConfig()
    if not tasks or set(tasks) - set(TASKS) or len(set(tasks)) != len(tasks):
        raise ValueError(f"Choose distinct study tasks from {TASKS}")
    frame = cohort(frame, cfg)
    splits = schedule(frame, cfg)
    designs = Designs(cfg)
    comparisons = Comparisons()
    trials, selections, exclusions = [], [], []
    output = dict(
        splits=splits, effective_rows=len(frame), stores=[int(s) for s in frame.Store.unique()]
    )
    search_seconds = 0.0

    def choose(index, name):
        nonlocal search_seconds
        cutoffs = splits.forecast_origin.iloc[index - cfg.inner_folds : index].tolist()
        start = perf_counter()
        selection = search(frame, cutoffs, name, designs, trials)
        search_seconds += perf_counter() - start
        selections.append(selection)
        return selection

    if set(tasks) - {"intervals"}:
        for i, row in enumerate(splits[splits.role == "outer"].itertuples(), start=1):
            selected = choose(row.block, f"outer_{i}") if "tuning" in tasks else None
            assess(frame, row.forecast_origin, tasks, selected, designs, comparisons)
            if "robustness" in tasks:
                exclusions.append(stress(frame, row.forecast_origin, designs, comparisons))
        output.update(comparisons.results())
        predictions = output["predictions"]
        # Preserve diagnostics for all stress cases and for one named development benchmark.
        benchmark = next(
            t for t in ("tuning", "strategy", "objective", "ablation", "robustness") if t in tasks
        )
        slices = []
        for (task, name), rows in predictions.groupby(["experiment", "recipe"]):
            if task in ("robustness", "cold_start") or (
                task == benchmark and name in ("nested", "direct", "full", "log")
            ):
                slices.append(diagnostics(rows).assign(experiment=task, recipe=name))
        output["development_slices"] = pd.concat(slices, ignore_index=True)
    if exclusions:
        output.update(scenarios=SCENARIOS, excluded_stores=exclusions)
    if {"intervals", "tuning"} & set(tasks):
        selected = choose(len(splits) - 2, "selection")
        output.update(trials=pd.DataFrame(trials), selections=pd.DataFrame(selections))
        if "intervals" in tasks:
            output.update(frozen_evaluation(frame, splits, selected, designs))
    output.update(
        training=designs.records,
        feature_seconds=designs.feature_seconds,
        search_seconds=search_seconds,
    )
    return output


def run_study(data_directory, output_directory, cfg=None, *, tasks=TASKS):
    """Write an auditable study to a new or empty directory. Never overwrite an earlier study."""
    start = perf_counter()
    cfg = cfg or StudyConfig()
    output = Path(output_directory)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Study output must be a new or empty directory")
    dataset = load_dataset(data_directory)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", cfg.to_dict())
    write_json(output / "data_audit.json", dataset.audit)
    manifest = {
        **provenance(dataset),
        "experiment": "study",
        "tasks": list(tasks),
        "config": cfg.to_dict(),
        "feature_groups": GROUPS,
        "strategy": "pooled direct with fixed comparator"
        if "strategy" in tasks
        else "pooled direct",
        "objective": "log1p squared error for point models except sales and relative controls, pinball for quantiles",
        "forecast_key": ["Store", "forecast_origin", "horizon_day"],
        "selection": "Minimum pooled inner RMSPE among complete candidates, then candidate ID"
        if {"tuning", "intervals"} & set(tasks)
        else "Fixed Ridge with alpha 20, no search",
        "controls": BASE,
        "timing_policy": "Analysis includes feature and search time. Search includes its features and fits. Reused predictions cost zero additional fit or prediction time.",
        "calibration": "Frozen before one separate calibration block, updated history at final issue"
        if "intervals" in tasks
        else "reserved, unused",
    }
    run_start = perf_counter()
    try:
        results = analyze(dataset.train, cfg, tasks=tasks)
    except SearchFailure as error:
        error.trials.to_csv(output / "trials.csv", index=False)
        write_json(
            output / "run_manifest.json", {**manifest, "status": "failed", "reason": str(error)}
        )
        raise
    end = perf_counter()
    for key, value in results.items():
        if isinstance(value, pd.DataFrame):
            value.to_csv(output / f"{key}.csv", index=False)
        else:
            manifest[key] = value
    for key in ("splits", "selections", "trials"):
        if key in results:
            manifest[key] = results[key].to_dict(orient="records")
    write_study_report(output, dataset.source, cfg, results)
    times = {
        "analysis": end - run_start,
        "load_and_audit": run_start - start,
        "report_and_csv": perf_counter() - end,
    }
    for kind in ("fit_seconds", "predict_seconds"):
        times[kind] = sum(results[k][kind].sum() for k in ("scores", "trials") if k in results)
        times[kind] += sum(m[kind] for m in results.get("frozen_models", []))
    times["predict_seconds"] += sum(
        m["final_predict_seconds"] for m in results.get("frozen_models", [])
    )
    manifest["output_sha256"] = {p.name: sha256(p) for p in sorted(output.iterdir())}
    manifest.update(status="complete", seconds=times, elapsed_seconds=perf_counter() - start)
    return write_json(output / "run_manifest.json", manifest)
