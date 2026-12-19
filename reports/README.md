# Reading the reports

## Online Retail II · v0.3

Start with the [case findings](retail/findings.md) or open the [HTML report](retail/report.html) locally. The [protocol](../docs/RETAIL_PROTOCOL.md) fixes the target, cohort, score and comparison rules. The [data card](../docs/RETAIL_DATA.md) includes credit and transformations of Chen's Online Retail II, UCI, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Files in `retail/` | How to read them |
| --- | --- |
| `config.json`, `data_audit.json`, `run_manifest.json`, `splits.csv` | Source hashes, all dispositions and exclusions, software, capabilities, dates, seeds, training key counts, cutoffs, timings and memory. |
| `trials.csv`, `selections.csv`, `fits.csv` | Each candidate on each earlier block, family choices and overall selection, followed by actual fits. Match model IDs to point forecasts or the three IDs joined by + in quantile forecasts. Baseline row counts denote available history. |
| `predictions.csv`, `quantiles.csv` | Saved point and original quantile forecasts with observed GBP in Sales. Within recipe or population the key is Country, forecast_origin and horizon_day. |
| `pooled.csv`, `scores.csv`, `slices.csv`, `paired.csv` | All-day error, per-origin variation, series and horizon diagnostics, and descriptive development resamples. Negative deltas favor the first recipe. |
| `bounds.csv`, `corrections.csv`, `interval_metrics.csv` | Repaired quantiles and issued bounds, pooled rank and correction, final interval and pinball scores. Sparse estimates and undefined ratios are blank. |

Use `ds-lab rescore --data reports/retail --output reports/replay` from the project root. This rebuilds the seven score and interval files in the last two rows. `findings.md` interprets the recorded run and is separately hashed in the release manifest.

## Historical synthetic reports

Open [study/report.html](study/report.html) locally for v0.2 and [demo/report.html](demo/report.html) for the original protocol. Both work offline. Their calendar and fitting rules differ, so their summary numbers are not a paired model comparison.

* [Study findings](study/findings.md) summarize the quick configuration. Join `predictions.csv` on Store, forecast_origin and horizon_day within an experiment. Match scores to training samples by `design_id` in the manifest. `selections.csv` contains **inner** scores. The nested **outer** score is in `pooled.csv`. `bounds.csv` includes final labels for scoring and retains the unrepaired quantile predictions. `interval_metrics.csv` separates actual outcomes from the synthetic 1.5× shock.
* [Original findings](demo/findings.md) accompany the five-model development ranking, folds, out-of-fold forecasts, holdout predictions and metrics, diagnostic slices, submission and exploratory bands. The generated binary's hash is listed under `excluded_local_artifacts`. Run `ds-lab demo --output reports/my-demo` to create a reloadable model.

A study needs a new or empty directory. A legacy run overwrites its own standard filenames. Keep private data and outputs separate from these reference folders. No predictions have been submitted externally.
