# Retail forecasting walkthrough

Each notebook starts independently. Run the cells from the top with the
project environment selected. The saved results use **synthetic sales**.
Read the source label, store IDs and dates at the start of each analysis.

## Original fixed-lag path

These exercises set aside the last two 42-day blocks of labeled history.
Inside the remaining dates, a separate practice holdout demonstrates the
legacy evaluation procedure. Notebook 07 uses teaching IDs and only the
upcoming calendar and plan inputs to rehearse a submission. Its practice
score is development evidence for the v0.2 study.

| Notebook | Question |
| --- | --- |
| [00 · Orientation](00_orientation.ipynb) | Which observations exist when a forecast is issued? |
| [01 · Data quality](01_data_quality_and_eda.ipynb) | Can a change in observed stores imitate a change in demand? |
| [02 · Validation](02_validation_and_baselines.ipynb) | What do seasonal and store-level baselines achieve on future blocks? |
| [03 · Features](03_feature_engineering.ipynb) | Can a missing date or future label silently change a lag? |
| [04 · Models](04_models_and_tuning.ipynb) | How do target scale, regularization, correlated trees and learning rate change predictions? |
| [05 · Error analysis](05_error_analysis.ipynb) | Which subgroups and within-store perturbations reveal weaknesses? |
| [06 · Decisions](06_uncertainty_and_decisions.ipynb) | How do empirical residual bands behave under a level shift? |
| [07 · End to end](07_end_to_end.ipynb) | Can we reproduce the forecasts, check row identity and communicate the result? |

## Study path

The [quick settings](../configs/study_quick.json) use the entire date span
with a separate calibration block and a later final evaluation. Studies use
two nonoverlapping outer blocks and two earlier inner blocks per search.
Each fit uses at most 3,000 examples from at most 12 historical origins.
The notebooks use the lowest 12 store IDs at most. External data therefore
produce a subset experiment even when the CLI can process every store.

| Notebook | Question |
| --- | --- |
| [08 · Origins and objectives](08_origins_and_objectives.ipynb) | How much do fresher observations, feature groups or alternative losses matter on matching forecast keys? |
| [09 · Nested selection](09_nested_selection.ipynb) | What happens after choosing parameters on earlier windows, including a deliberately failed search? |
| [10 · Quantiles and drift](10_quantiles_and_drift.ipynb) | How sharp are calibrated intervals on a later block, including open zero-sales days? |
| [11 · Robustness](11_robustness.ipynb) | What fails under missing history, plan errors, shifts and unseen stores? |

For an investigation of your own, study the development scenarios in 11
before opening the final outcomes in 10. Fix the recipe, interval policy and
evaluation population first. Any redesign prompted by a final score needs
fresh later data for another independent evaluation.

## Run locally

From the project root, install the notebook dependencies and start Jupyter.

```bash
python -m pip install -e '.[notebooks]'
python -m jupyterlab
```

To opt into [your downloaded CSVs](../docs/DATA.md), launch Jupyter with
`DSLAB_DATA_DIR=data/raw/rossmann python -m jupyterlab`. Relative paths
resolve from the repository root. The notebooks never download competition
files. Keep private data and any derived notebook outputs local.

The executor **writes outputs back into each notebook**. To reproduce the
synthetic walkthrough, unset `DSLAB_DATA_DIR` before running it. Choose one
engine. The default launches a new Jupyter kernel per notebook. The
in-process option uses a new worker for each notebook without kernel sockets.

```bash
python scripts/execute_notebooks.py
python scripts/execute_notebooks.py --engine inprocess
```

Add `--only 09_nested` to execute a single investigation. See
[verification](../VALIDATION.md) for the recorded engine, scope and results.
