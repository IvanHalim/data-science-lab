# Reading the synthetic reports

Open [study/report.html](study/report.html) locally for v0.2 and [demo/report.html](demo/report.html) for the original protocol. Both work offline. Their calendar and fitting rules differ, so their summary numbers are not a paired model comparison.

* [Study findings](study/findings.md) summarize the quick configuration. Join `predictions.csv` on Store, forecast_origin and horizon_day within an experiment. Match scores to training samples by `design_id` in the manifest. `selections.csv` contains **inner** scores. The nested **outer** score is in `pooled.csv`. `bounds.csv` includes final labels for scoring and retains the unrepaired quantile predictions. `interval_metrics.csv` separates actual outcomes from the synthetic 1.5× shock.
* [Original findings](demo/findings.md) accompany the five-model development ranking, folds, out-of-fold forecasts, holdout predictions and metrics, diagnostic slices, submission and exploratory bands. The generated binary's hash is listed under `excluded_local_artifacts`. Run `ds-lab demo --output reports/my-demo` to create a reloadable model.

A study needs a new or empty directory. A legacy run overwrites its own standard filenames. Keep private data and outputs separate from these reference folders. No predictions have been submitted externally.
