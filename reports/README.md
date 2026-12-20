# Reading the reports

## Activity and positive value · v0.4

[Read the comparison](activity/findings.md) or open the [UCI](activity/report.html) and [external](external/report.html) reports offline. Each directory is a complete run. Compare recipes within a panel. The UCI block was already exposed. The separate product block was reserved in the [protocol](../docs/ACTIVITY_PROTOCOL.md) and has now been used once.

The key inside a recipe is `forecast_origin`, the series identifier and `horizon_day`. In `activity/`, `Country` identifies a customer market and `Sales` is daily gross positive invoiced GBP. In `external/`, `Product` identifies X7 and `Sales` is reported PC-scale quantity. The shared feature design uses Country internally as a series alias. Dates are daily, with no updates inside the 42-day horizon.

| File | Contents |
| --- | --- |
| `data_audit.json`, `run_manifest.json`, `config.json`, `splits.csv` | Source, protocol, cohort, software and code hashes, selection constraints, training populations, fit identities, feature names, resource use and temporal cutoffs. |
| `trials.csv`, `selections.csv`, `fits.csv` | Earlier validation losses, selected parameters, fit attempts and costs. The two components have separate IDs joined by + in mixture rows. Quantile IDs are low, median and high in order. |
| `diagnosis.csv`, `series_models.csv` | Pre-clipping counts, tree and encoding diagnostics, weights, distinct labels and the mapping from a joint forecast ID to each series fit. A fit shared across issues can appear twice in the diagnosis. Sum costs only in fits and trials. |
| `predictions.csv`, `point_components.csv` | Fourteen point recipes and the matching activity probabilities, lognormal locations and scales, medians and means. Rolling points fit at their own origins. |
| `distributions.csv`, `rolling_distributions.csv` | Original triples, mixture parameters and observed outcomes. Group rolling pairs by assessment_origin first. Each pair freezes all model parameters at the earlier issue. |
| `pooled.csv`, `scores.csv`, `slices.csv`, `paired.csv` | All-day, per-issue, subgroup and development resampling scores. Negative MAE differences favor the first recipe. WAPE uses summed absolute error over observed value. A zero denominator leaves a blank. |
| `bounds.csv`, `corrections.csv`, `interval_metrics.csv` | Ordered raw triples, pooled and local endpoints, rank, source dates, support, correction ID, fallback reason, coverage, width, misses, pinball losses and interval score. |
| `components.csv`, `reliability.csv` | Brier loss, predicted and observed activity, positive-support diagnostics and bin counts for the frozen mixture. Small groups retain counts with blank estimates. |

Each of the last five interval and component files also has a `rolling_` version for the earlier pairs. `ds-lab rescore` validates the four issued forecast files, reconstructs mixture summaries, checks matched keys and rebuilds the 14 scoring files. It writes a separate replay manifest and reports any byte differences. The release manifest also hashes the narrative findings. Use the exact [reproduction commands](../README.md#start-offline).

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
